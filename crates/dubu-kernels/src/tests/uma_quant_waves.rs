#[allow(unused_imports)]
use super::common::*;
use crate::*;
use dubu_core::{
    DType, dequantize_row, f32_to_f16_bits, quantize_q4_k_row, repack_q4_k, repack_q6_k,
};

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
        let logits_cpu = dubu_core::cpu_matvec_f32(&rw, &rx, n_exp, cols, 1);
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
fn gpu_peak_roofline_track_ab_parity() {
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

    // 2. Q4_K Row-Quad B=1 GEMV and Q4_K B=64 Prefill GEMM parity (Track A & B)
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
        let exp1 = dubu_core::cpu_matvec_f32(&w_deq, &x1, rows, cols, 1);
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
        let expb = dubu_core::cpu_matvec_f32(&w_deq, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        assert!(db < 5e-2, "q4k b64 gemm diff={db}");
    }

    // 3. U_PROG24 B=64 GEMM tiled parity (Track B)
    {
        let rows = 64usize;
        let cols = 256usize;
        let batch = 64usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012)
            .collect();
        let up = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut rec = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_uprog24_row(&up, r, &mut rec[r * cols..(r + 1) * cols], false)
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
        uma_quant_kernels::fwht_rows_block32(&dev, &gxb, &gxb_rot, batch * cols);
        let goutb = dev.empty_f32(batch * rows);
        uma_quant_kernels::gemm_uprog24_full(
            &dev, &ghi, &glo, &gsc, &gxb_rot, &goutb, batch, rows, cols,
        );
        let gotb = dev.read_f32(&goutb).unwrap();
        let expb = dubu_core::cpu_matvec_f32(&rec, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        assert!(db < 1e-2, "uprog24 b64 tiled gemm diff={db}");
    }

    // 4. Q6_K B=64 GEMM 64x64 vec4 parity (Track B)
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
        let soa = dubu_core::repack_q6_k(&raw, rows, cols).unwrap();
        let row_bytes = (cols / 256) * 210;
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_q6_k_row(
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
        let expb = dubu_core::cpu_matvec_f32(&w_deq, &xb, rows, cols, batch);
        let db = max_abs_diff(&gotb, &expb);
        let db_tol = if dev.supports_cmma_f16_f32 || dev.supports_cmma8_f16_f32 {
            1.5e-1
        } else {
            5e-2
        };
        assert!(db < db_tol, "q6k b64 gemm diff={db} (tol={db_tol})");
    }
}

#[test]
fn gpu_peak_roofline_track_d_comm_norm_parity() {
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
    uma_quant_kernels::pack_f32_to_bf16_u32(&dev, &g_peer_f32, &g_peer_bf16, len);

    let g_post_w = dev.create_f32(&post_w);
    let g_pre_w = dev.create_f32(&pre_w);

    // 1. fused_add_comm_bf16_rms_norm_inplace vs unfused add_f32_with_bf16_u32 + rms_norm
    let g_ref1 = dev.create_f32(&delta);
    uma_quant_kernels::add_f32_with_bf16_u32(&dev, &g_ref1, &g_peer_bf16, &g_ref1, len);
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
    uma_quant_kernels::add_f32_with_bf16_u32(&dev, &g_ref_d, &g_peer_bf16, &g_ref_d, len);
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
    uma_quant_kernels::add_f32_with_bf16_u32(&dev, &g_ref_d3, &g_peer_bf16, &g_ref_d3, len);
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

#[test]
fn uprog24_dp4a_prefill_verify_draft_parity() {
    for hh in 0u32..256 {
        for ll in 0u32..256 {
            let ref_lp = (((ll & 0x33) * 0x0000_1001) & 0x0003_0003)
                | (((ll & 0xCC) * 0x0004_0040) & 0x0300_0300);
            let ref_hp = (((hh & 0x33) * 0x0000_4004) & 0x000C_000C)
                | (((hh & 0xCC) * 0x0010_0100) & 0x0C00_0C00);
            let tl = (ll & 0x0F) | ((ll & 0xF0) << 12);
            let new_lp = (tl & 0x0003_0003) | ((tl & 0x000C_000C) << 6);
            let th = (hh & 0x0F) | ((hh & 0xF0) << 12);
            let new_hp = ((th & 0x0003_0003) << 2) | ((th & 0x000C_000C) << 8);
            assert_eq!(new_lp | new_hp, ref_hp | ref_lp, "hh={hh} ll={ll}");
            assert_eq!(new_hp, ref_hp, "draft hh={hh}");
        }
    }
    let dev = test_device();
    if !dev.supports_native_dp4a || dev.plane_size_min < 16 {
        return;
    }
    let rows = 132usize;
    let cols = 128usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 17) % 103) as f32 - 51.0) * 0.015)
        .collect();
    let q = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
    let g_hi = dev.create_u32(&q.plane_hi);
    let g_lo = dev.create_u32(&q.plane_lo);
    let g_sc = dev.create_u32(&q.scales);

    // 1. Draft B=1 DP4A parity vs gemv_uprog24_draft
    {
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(cols);
        let gx_q8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(cols / 32);
        let g_ref = dev.empty_f32(rows);
        let g_dp4a = dev.empty_f32(rows);
        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, cols);
        uma_quant_kernels::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &gx_rot, &g_ref, rows, cols);
        uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, cols);
        uma_quant_kernels::gemv_uprog24_draft_q8_1_dp4a(
            &dev, &g_hi, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, rows, cols,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 draft dp4a diff={diff} rmse={rmse}"
        );
    }

    // 2. Verify B=4 DP4A parity vs gemm_uprog24_full
    {
        let batch = 4usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 17 + 9) % 89) as f32 - 44.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        let gx_q8_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(batch * cols / 32);
        let g_ref = dev.empty_f32(batch * rows);
        let g_dp4a = dev.empty_f32(batch * rows);
        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        uma_quant_kernels::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &gx_rot, &g_ref, batch, rows, cols,
        );
        uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * cols);
        uma_quant_kernels::gemv_uprog24_verify_q8_1_dp4a(
            &dev, &g_hi, &g_lo, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, rows, cols, batch,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 verify B=4 dp4a diff={diff} rmse={rmse}"
        );
    }

    // 3. Prefill B=64 DP4A GEMM parity vs gemm_uprog24_full
    {
        let batch = 64usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 3) % 91) as f32 - 45.0) * 0.02)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        let gx_q8_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_q8_sc = dev.empty_f32(batch * cols / 32);
        let g_ref = dev.empty_f32(batch * rows);
        let g_dp4a = dev.empty_f32(batch * rows);
        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
        uma_quant_kernels::gemm_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &gx_rot, &g_ref, batch, rows, cols,
        );
        uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * cols);
        uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
            &dev, &g_hi, &g_lo, &g_sc, &gx_q8_qs, &gx_q8_sc, &g_dp4a, batch, rows, cols,
        );
        let ref_v = dev.read_f32(&g_ref).unwrap();
        let got_v = dev.read_f32(&g_dp4a).unwrap();
        let diff = max_abs_diff(&got_v, &ref_v);
        let rmse = (got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (ref_v.len() as f32))
            .sqrt();
        assert!(
            diff < 0.08 && rmse < 0.03,
            "uprog24 prefill B=64 dp4a diff={diff} rmse={rmse}"
        );
    }
}

#[test]
fn compute_opt_q4k_q6k_and_batched_attn_parity() {
    let dev = test_device();

    // 1. Q4_K multi-batch GEMV (1, 2, 3, 4, 5, 8), fused Gate+Up+Act (1, 2, 4), dual Q+K (1, 4), GEMM B=64
    {
        let rows = 128usize;
        let b_rows = 64usize;
        let cols = 256usize;
        let mk_q4k = |r_cnt: usize, seed: usize| -> (GpuBuffer, GpuBuffer, Vec<f32>) {
            let mut raw = Vec::new();
            let mut deq = vec![0.0f32; r_cnt * cols];
            for r in 0..r_cnt {
                let row_f: Vec<f32> = (0..cols)
                    .map(|c| ((((r * (13 + seed) + c * (7 + seed)) % 97) as f32) - 48.0) * 0.012)
                    .collect();
                let qr = quantize_q4_k_row(&row_f).unwrap();
                dequantize_row(DType::Q4_K, &qr, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&qr);
            }
            let rep = repack_q4_k(&raw, r_cnt, cols).unwrap();
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales_mins),
                deq,
            )
        };

        let (g_qs, g_sm, g_deq) = mk_q4k(rows, 0);
        let (u_qs, u_sm, u_deq) = mk_q4k(rows, 3);
        let (k_qs, k_sm, k_deq) = mk_q4k(b_rows, 5);

        for batch in [1usize, 2, 3, 4, 5, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.029).sin() * 0.45)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, batch, 1);
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "q4k gemv batch={batch} diff={diff}");
        }

        let c_gelu = 0.797_884_6_f32;
        for batch in [1usize, 2, 4] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let exp_g = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let exp_u = dubu_core::cpu_matvec_f32(&u_deq, &x, rows, cols, batch);

            let exp_swi: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let gout_swi = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa_gate_up_swiglu(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &gx, &gout_swi, rows, cols, batch,
            );
            let got_swi = dev.read_f32(&gout_swi).unwrap();
            let diff_swi = max_abs_diff(&got_swi, &exp_swi);
            assert!(diff_swi < 1e-2, "q4k swiglu batch={batch} diff={diff_swi}");

            let exp_ge: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| {
                    (0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh())) * u
                })
                .collect();
            let gout_ge = dev.empty_f32(batch * rows);
            gemv::gemv_q4k_soa_gate_up_geglu(
                &dev, &g_qs, &g_sm, &u_qs, &u_sm, &gx, &gout_ge, rows, cols, batch,
            );
            let got_ge = dev.read_f32(&gout_ge).unwrap();
            let diff_ge = max_abs_diff(&got_ge, &exp_ge);
            assert!(diff_ge < 1e-2, "q4k geglu batch={batch} diff={diff_ge}");
        }

        for batch in [1usize, 4] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.037).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);
            let qa_out = dev.empty_f32(batch * rows);
            let kb_out = dev.empty_f32(batch * b_rows);
            gemv::gemv_q4k_soa_dual(
                &dev, &g_qs, &g_sm, rows, &k_qs, &k_sm, b_rows, &gx, &qa_out, &kb_out, cols, batch,
            );
            let got_a = dev.read_f32(&qa_out).unwrap();
            let got_b = dev.read_f32(&kb_out).unwrap();
            let exp_a = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, batch);
            let exp_b = dubu_core::cpu_matvec_f32(&k_deq, &x, b_rows, cols, batch);
            let da = max_abs_diff(&got_a, &exp_a);
            let db = max_abs_diff(&got_b, &exp_b);
            assert!(da < 1e-2, "q4k dual a batch={batch} diff={da}");
            assert!(db < 1e-2, "q4k dual b batch={batch} diff={db}");
        }

        let gemm_b = 64usize;
        let xgb: Vec<f32> = (0..gemm_b * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.45)
            .collect();
        let gxgb = dev.create_f32(&xgb);
        let gout_gemm = dev.empty_f32(gemm_b * rows);
        gemm::gemm_q4k_soa(&dev, &g_qs, &g_sm, &gxgb, &gout_gemm, gemm_b, rows, cols);
        let got_gemm = dev.read_f32(&gout_gemm).unwrap();
        let exp_gemm = dubu_core::cpu_matvec_f32(&g_deq, &xgb, rows, cols, gemm_b);
        let d_gemm = max_abs_diff(&got_gemm, &exp_gemm);
        assert!(d_gemm < 5e-2, "q4k gemm b64 diff={d_gemm}");
    }

    // 2. Q6_K GEMV (1, 2, 4, 8) and GEMM (B=64) parity
    {
        let rows = 128usize;
        let cols = 256usize;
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
        let soa = repack_q6_k(&raw, rows, cols).unwrap();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_repacked_q6_k_row(&soa, r, &mut w_deq[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let gql = dev.create_u32(&soa.ql);
        let gqh = dev.create_u32(&soa.qh);
        let gsc = dev.create_u32(&soa.scales);

        for batch in [1usize, 2, 4, 8] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.021).sin() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemv::gemv_q6k_soa(&dev, &gql, &gqh, &gsc, &gx, &gout, rows, cols, batch);
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < 1e-2, "q6k gemv batch={batch} diff={diff}");
        }

        let gemm_b = 64usize;
        let xgb: Vec<f32> = (0..gemm_b * cols)
            .map(|i| ((i as f32) * 0.017).cos() * 0.4)
            .collect();
        let gxgb = dev.create_f32(&xgb);
        let gout_gemm = dev.empty_f32(gemm_b * rows);
        gemm::gemm_q6k_soa(
            &dev, &gql, &gqh, &gsc, &gxgb, &gout_gemm, gemm_b, rows, cols,
        );
        let got_gemm = dev.read_f32(&gout_gemm).unwrap();
        let exp_gemm = dubu_core::cpu_matvec_f32(&w_deq, &xgb, rows, cols, gemm_b);
        let diff = max_abs_diff(&got_gemm, &exp_gemm);
        let tol = if dev.supports_cmma_f16_f32 || dev.supports_cmma8_f16_f32 {
            1.5e-1
        } else {
            5e-2
        };
        assert!(diff < tol, "q6k gemm b64 diff={diff}");
    }

    // 3. flash_attention_decode_batched (batch = 4, n_heads = 8, n_kv_heads = 2, head_dim = 128, F16 & Q8_0)
    {
        let batch = 4usize;
        let n_heads = 8usize;
        let n_kv_heads = 2usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let seq_lens = [37usize, 64usize, 19usize, 81usize];
        let max_blocks = 6usize;
        let total_blocks = batch * max_blocks;

        let q: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.017).sin() * 0.4)
            .collect();
        let k_phys: Vec<f32> = (0..total_blocks * block_size * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.013).cos() * 0.4)
            .collect();
        let v_phys: Vec<f32> = (0..total_blocks * block_size * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.021).sin() * 0.35)
            .collect();
        let mut block_tables = vec![0u32; batch * max_blocks];
        for b in 0..batch {
            for lb in 0..max_blocks {
                // Permuted block indices to verify block-table indirection across block boundaries.
                block_tables[b * max_blocks + lb] =
                    ((lb * batch + (b + 1) % batch) as u32).min((total_blocks - 1) as u32);
            }
        }
        let seq_lens_u32: Vec<u32> = seq_lens.iter().map(|&l| l as u32).collect();

        let gq = dev.create_f32(&q);
        let gbt = dev.create_u32(&block_tables);
        let glens = dev.create_u32(&seq_lens_u32);
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for kv_q8 in [false, true] {
            let row_stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let mut kc = vec![0u32; total_blocks * block_size * n_kv_heads * row_stride_u32];
            let mut vc = vec![0u32; total_blocks * block_size * n_kv_heads * row_stride_u32];
            for t_row in 0..(total_blocks * block_size) {
                for kvh in 0..n_kv_heads {
                    let base = (t_row * n_kv_heads + kvh) * row_stride_u32;
                    let ks = &k_phys[(t_row * n_kv_heads + kvh) * head_dim
                        ..(t_row * n_kv_heads + kvh + 1) * head_dim];
                    let vs = &v_phys[(t_row * n_kv_heads + kvh) * head_dim
                        ..(t_row * n_kv_heads + kvh + 1) * head_dim];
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
            let gout = dev.empty_f32(batch * n_heads * head_dim);
            attention::flash_attention_decode_batched(
                &dev,
                &gq,
                &gbt,
                &glens,
                &gkc,
                &gvc,
                &gout,
                batch,
                max_blocks,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: None,
                },
            );
            let got = dev.read_f32(&gout).unwrap();
            let gqa = n_heads / n_kv_heads;
            let mut exp = vec![0.0f32; batch * n_heads * head_dim];
            for b in 0..batch {
                let kv_len = seq_lens[b];
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..kv_len {
                        let pb = block_tables[b * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let row_off = ((pb * block_size + slot) * n_kv_heads + kvh) * head_dim;
                        let ks = &k_phys[row_off..row_off + head_dim];
                        let sc = qh.iter().zip(ks).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let mut denom = 0.0f32;
                    for (t, &sc) in scores.iter().enumerate() {
                        let p = (sc - mx).exp();
                        denom += p;
                        let pb = block_tables[b * max_blocks + (t / block_size)] as usize;
                        let slot = t % block_size;
                        let row_off = ((pb * block_size + slot) * n_kv_heads + kvh) * head_dim;
                        let vs = &v_phys[row_off..row_off + head_dim];
                        for d in 0..head_dim {
                            exp[(b * n_heads + h) * head_dim + d] += p * vs[d];
                        }
                    }
                    for d in 0..head_dim {
                        exp[(b * n_heads + h) * head_dim + d] /= denom;
                    }
                }
            }
            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let diff = max_abs_diff(&got, &exp);
            assert!(diff < tol, "batched attn kv_q8={kv_q8} diff={diff}");
        }
    }
}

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
    dubu_core::fwht_blocks32(&mut x_rot).unwrap();

    // 1. SWAR zero-mul U_PROG24 GEMV & dp4a parity
    let q = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
    let g_hi = dev.create_u32(&q.plane_hi);
    let g_lo = dev.create_u32(&q.plane_lo);
    let g_sc = dev.create_u32(&q.scales);
    let g_xr = dev.create_f32(&x_rot);
    let g_out_d = dev.empty_f32(rows);
    let g_out_f = dev.empty_f32(rows);
    uma_quant_kernels::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &g_xr, &g_out_d, rows, cols);
    uma_quant_kernels::gemv_uprog24_full(&dev, &g_hi, &g_lo, &g_sc, &g_xr, &g_out_f, rows, cols);
    let gpu_d = dev.read_f32(&g_out_d).unwrap();
    let gpu_f = dev.read_f32(&g_out_f).unwrap();

    let mut cpu_d = vec![0.0f32; rows];
    let mut cpu_f = vec![0.0f32; rows];
    let mut row_buf = vec![0.0f32; cols];
    for r in 0..rows {
        dubu_core::dequantize_uprog24_row(&q, r, &mut row_buf, true).unwrap();
        cpu_d[r] = row_buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        dubu_core::dequantize_uprog24_row(&q, r, &mut row_buf, false).unwrap();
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
    uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
        &dev,
        &dev.create_f32(&x),
        &g_qs,
        &g_xsc,
        &g_xsm,
        cols,
    );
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
    uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
        &dev, &g_hi, &g_lo, &g_sc, &g_qs, &g_xsc, &g_out_q8, rows, cols,
    );
    let gpu_q8 = dev.read_f32(&g_out_q8).unwrap();
    assert!(
        max_abs_diff(&gpu_q8, &cpu_f) < 0.08,
        "uprog24 dp4a diff={}",
        max_abs_diff(&gpu_q8, &cpu_f)
    );
    uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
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
    dubu_core::fwht_blocks32(&mut cpu_rot).unwrap();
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
    let u24 = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
    let p46 = dubu_core::quantize_uprog46(&w, rows, cols).unwrap();
    let u3 = dubu_core::quantize_u3_sliced(&w, rows, cols).unwrap();
    let u8h = dubu_core::quantize_u8_h(&w, rows, cols).unwrap();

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
    let w24 = deq(&mut |r, d| dubu_core::dequantize_uprog24_row(&u24, r, d, false).unwrap());
    let w46 = deq(&mut |r, d| dubu_core::dequantize_uprog46_row(&p46, r, d, 6).unwrap());
    let wu3 = deq(&mut |r, d| dubu_core::dequantize_u3_sliced_row(&u3, r, d, false).unwrap());
    let wu8 = deq(&mut |r, d| dubu_core::dequantize_u8_h_row(&u8h, r, d).unwrap());

    for batch in [1usize, 16, 32, 64] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 19 + 7) % 61) as f32 - 30.0) * 0.021)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut x_rot).unwrap();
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

        uma_quant_kernels::gemm_uprog24_full(
            &dev, &g_24_hi, &g_24_lo, &g_24_sc, &g_xr, &g_out, batch, rows, cols,
        );
        let d24 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&w24));
        assert!(d24 < 6e-2, "uprog24 batch={batch} diff={d24}");

        if batch == 1 {
            uma_quant_kernels::gemv_uprog46(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, 6,
            );
        } else {
            uma_quant_kernels::gemm_uprog46(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, batch, rows, cols,
            );
        }
        let d46 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&w46));
        assert!(d46 < 6e-2, "uprog46 batch={batch} diff={d46}");

        if batch == 1 {
            uma_quant_kernels::gemv_u3_sliced(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, false,
            );
        } else {
            uma_quant_kernels::gemm_u3_sliced(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, batch, rows, cols,
            );
        }
        let du3 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu3));
        assert!(du3 < 6e-2, "u3_sliced batch={batch} diff={du3}");

        if batch == 1 {
            uma_quant_kernels::gemv_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols);
        } else {
            uma_quant_kernels::gemm_u8_h(
                &dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, batch, rows, cols,
            );
        }
        let du8 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu8));
        assert!(du8 < 6e-2, "u8_h batch={batch} diff={du8}");
    }
}

#[test]
fn wave2_prefill_and_decode_fusion_parity() {
    let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }

    // 1. moe_build_tiles16_gpu with n_slots = 12288 (beyond legacy 6144 cap)
    {
        let batch = 1536usize;
        let k_used = 8usize;
        let n_slots = batch * k_used;
        let n_exp = 256usize;
        let top_idx: Vec<u32> = (0..n_slots)
            .map(|i| ((i * 37 + 13) % n_exp) as u32)
            .collect();
        let max_tiles = n_slots / 16 + 512;
        let g_ti = dev.create_u32(&top_idx);
        let g_tm = dev.empty_u32(max_tiles * 34);
        let g_tc = dev.empty_u32(1);
        moe::moe_build_tiles16_gpu(&dev, &g_ti, &g_tm, &g_tc, n_slots, k_used);
        let tc = dev.read_u32(&g_tc).unwrap()[0] as usize;
        let tm = dev.read_u32(&g_tm).unwrap();
        let mut counts = vec![0usize; n_exp];
        for &e in &top_idx {
            counts[e as usize] += 1;
        }
        let exp_tiles: usize = counts.iter().map(|c| c.div_ceil(16)).sum();
        assert_eq!(tc, exp_tiles, "tile count mismatch for n_slots=12288");
        let mut seen_slots = vec![false; n_slots];
        for ti in 0..tc {
            let base = ti * 34;
            let ex = tm[base] as usize;
            let cnt = tm[base + 1] as usize;
            assert!((1..=16).contains(&cnt));
            for j in 0..cnt {
                let tok = tm[base + 2 + j * 2] as usize;
                let s = tm[base + 3 + j * 2] as usize;
                let slot = tok * k_used + s;
                assert_eq!(top_idx[slot] as usize, ex);
                assert!(!seen_slots[slot]);
                seen_slots[slot] = true;
            }
        }
        assert!(seen_slots.iter().all(|&v| v));
    }

    // 2. moe_forward_q8_0_soa_grouped_wmma (gated + ungated + fuse_fwht)
    {
        let batch = 32usize;
        let h = 128usize;
        let d_ff = 128usize;
        let n_exp = 4usize;
        let k_used = 2usize;
        let make_q8 = |seed: usize, rows: usize, cols: usize| {
            let n_blk = rows * (cols / 32);
            let mut raw = vec![0u8; n_blk * 34];
            for b in 0..n_blk {
                let sc = half::f16::from_f32(0.015 + ((b + seed) % 5) as f32 * 0.004);
                raw[b * 34..b * 34 + 2].copy_from_slice(&sc.to_le_bytes());
                for j in 0..32 {
                    raw[b * 34 + 2 + j] =
                        ((((b * 7 + j * 13 + seed) % 31) as i32) - 15) as i8 as u8;
                }
            }
            let rep = dubu_core::repack_q8_0(&raw, rows, cols).unwrap();
            let mut f32w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for cb in 0..(cols / 32) {
                    let b = r * (cols / 32) + cb;
                    let sc = half::f16::from_le_bytes([raw[b * 34], raw[b * 34 + 1]]).to_f32();
                    for j in 0..32 {
                        f32w[r * cols + cb * 32 + j] = sc * (raw[b * 34 + 2 + j] as i8 as f32);
                    }
                }
            }
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales),
                cols / 4,
                rep.scales_per_row_u32,
                f32w,
            )
        };
        let (g_qs, g_sc, gu_qstr, gu_sstr, gw) = make_q8(3, n_exp * d_ff, h);
        let (u_qs, u_sc, _, _, uw) = make_q8(11, n_exp * d_ff, h);
        let (d_qs, d_sc, dn_qstr, dn_sstr, dw) = make_q8(19, n_exp * h, d_ff);
        let x: Vec<f32> = (0..batch * h)
            .map(|i| ((i as f32) * 0.031).sin() * 0.5)
            .collect();
        let top_idx: Vec<u32> = (0..batch * k_used)
            .map(|i| ((i * 3) % n_exp) as u32)
            .collect();
        let top_w: Vec<f32> = (0..batch * k_used)
            .map(|i| if i % 2 == 0 { 0.65 } else { 0.35 })
            .collect();
        let gx = dev.create_f32(&x);
        let gti = dev.create_u32(&top_idx);
        let gtw = dev.create_f32(&top_w);
        let g_act = dev.empty_f32(batch * k_used * d_ff);
        let g_slot = dev.empty_f32(batch * k_used * h);
        let g_out = dev.empty_f32(batch * h);
        let max_tiles = batch * k_used / 16 + 512;
        let g_tm = dev.empty_u32(max_tiles * 34);
        let g_tc = dev.empty_u32(1);

        let ref_out = |ungated: bool| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                for s in 0..k_used {
                    let ex = top_idx[t * k_used + s] as usize;
                    let w = top_w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let mut gd = 0.0f32;
                        let mut ud = 0.0f32;
                        for c in 0..h {
                            gd += gw[(ex * d_ff + r) * h + c] * x[t * h + c];
                            ud += uw[(ex * d_ff + r) * h + c] * x[t * h + c];
                        }
                        act[r] = if ungated {
                            let y = ud.max(0.0);
                            (y * y).tanh() * 10.0 // match limit only check below
                        } else {
                            (gd / (1.0 + (-gd).exp())) * ud
                        };
                    }
                    for r in 0..h {
                        let mut acc = 0.0f32;
                        for c in 0..d_ff {
                            acc += dw[(ex * h + r) * d_ff + c] * act[c];
                        }
                        out[t * h + r] += w * acc;
                    }
                }
            }
            out
        };
        assert!(moe::moe_forward_q8_0_soa_grouped_wmma(
            &dev,
            &g_qs,
            &g_sc,
            &u_qs,
            &u_sc,
            &d_qs,
            &d_sc,
            &gx,
            &gti,
            &gtw,
            &g_act,
            None,
            Some(&g_slot),
            Some((&g_tm, &g_tc)),
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            gu_qstr,
            gu_sstr,
            dn_qstr,
            dn_sstr,
            1.0,
            0.0,
            0,
        ));
        let dq8g = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_out(false));
        assert!(dq8g < 2e-2, "q8_0_soa grouped wmma gated diff={dq8g}");

        // Compare ungated WMMA vs existing q8_0_soa_f32_act
        assert!(moe::moe_stage1_q8_0_soa_grouped_wmma(
            &dev,
            &u_qs,
            &u_sc,
            &u_qs,
            &u_sc,
            &gx,
            &gti,
            Some((&g_tm, &g_tc)),
            true,
            &g_act,
            batch,
            h,
            d_ff,
            k_used,
            gu_qstr,
            gu_sstr,
            0.0,
            10.0,
            4,
            false,
        ));
        let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
        moe::moe_stage1_q8_0_soa_f32_act(
            &dev, &u_qs, &u_sc, &u_qs, &u_sc, &gx, &gti, &g_act_ref, batch, h, d_ff, k_used,
            gu_qstr, gu_sstr, 0.0, 10.0, 4,
        );
        let dq8u = max_abs_diff(
            &dev.read_f32(&g_act).unwrap(),
            &dev.read_f32(&g_act_ref).unwrap(),
        );
        assert!(dq8u < 2e-2, "q8_0_soa grouped wmma ungated s1 diff={dq8u}");
    }

    // 3. gemm_uprog24_full and gemm_uma 64x128x64 WMMA (wgs_64x128 >= 40)
    {
        let rows = 512usize;
        let cols = 256usize;
        let batch = 640usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.2)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.25)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        let gref = dev.empty_f32(batch * rows);

        let p24 = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
        let (phi, plo, sc) = (
            dev.create_u32(&p24.plane_hi),
            dev.create_u32(&p24.plane_lo),
            dev.create_u32(&p24.scales),
        );
        uma_quant_kernels::gemm_uprog24_full(&dev, &phi, &plo, &sc, &gx, &gout, batch, rows, cols);
        uma_quant_kernels::gemm_uprog24_full(&dev, &phi, &plo, &sc, &gx, &gref, 64, rows, cols);
        let got_full = dev.read_f32(&gout).unwrap();
        let got_64 = dev.read_f32(&gref).unwrap();
        let d24 = max_abs_diff(&got_full[..64 * rows], &got_64[..64 * rows]);
        assert!(d24 < 2e-2, "uprog24 64x128 wmma diff={d24}");

        let p46 = dubu_core::quantize_uprog46(&w, rows, cols).unwrap();
        let (pb4, pb2, psc) = (
            dev.create_u32(&p46.plane_b4),
            dev.create_u32(&p46.plane_b2),
            dev.create_u32(&p46.scales),
        );
        uma_quant_kernels::gemm_uprog46(&dev, &pb4, &pb2, &psc, &gx, &gout, batch, rows, cols);
        uma_quant_kernels::gemm_uprog46(&dev, &pb4, &pb2, &psc, &gx, &gref, 64, rows, cols);
        let got_full = dev.read_f32(&gout).unwrap();
        let got_64 = dev.read_f32(&gref).unwrap();
        let d46 = max_abs_diff(&got_full[..64 * rows], &got_64[..64 * rows]);
        assert!(d46 < 2e-2, "uprog46 64x128 wmma diff={d46}");
    }

    // 4. relu_sqr_tanh_clamp_fwht_q8_1_blocksum + wide_res_read_rms_norm_fwht_q8_1_blocksum
    {
        let h = 256usize;
        let hc = 4usize;
        let eps = 1e-5f32;
        let limit = 10.0f32;
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.11).sin() * 2.5).collect();
        let g_buf = dev.create_f32(&x);
        let g_qs0 = dev.empty_u32(h / 4);
        let g_sc0 = dev.empty_f32(h / 32);
        let g_su0 = dev.empty_u32(h / 32);
        activation::relu_sqr_tanh_clamp_fwht_q8_1_blocksum(
            &dev, &g_buf, &g_qs0, &g_sc0, &g_su0, h, limit,
        );
        activation::relu_sqr_tanh_clamp_inplace(&dev, &g_buf, h, limit);
        let g_qs1 = dev.empty_u32(h / 4);
        let g_sc1 = dev.empty_f32(h / 32);
        let g_su1 = dev.empty_u32(h / 32);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(&dev, &g_buf, &g_qs1, &g_sc1, &g_su1, h);
        assert_eq!(
            dev.read_u32(&g_qs0).unwrap(),
            dev.read_u32(&g_qs1).unwrap(),
            "relu_sqr fwht q8_qs mismatch"
        );
        assert!(
            max_abs_diff(
                &dev.read_f32(&g_sc0).unwrap(),
                &dev.read_f32(&g_sc1).unwrap()
            ) < 1e-5
        );

        let streams: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.07).cos()).collect();
        let rw: Vec<f32> = vec![0.2, 0.3, 0.4, 0.1];
        let nw: Vec<f32> = (0..h).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let (gs, grw, gnw) = (
            dev.create_f32(&streams),
            dev.create_f32(&rw),
            dev.create_f32(&nw),
        );
        let (gn0, gn1, gtmp) = (dev.empty_f32(h), dev.empty_f32(h), dev.empty_f32(h));
        hyperconn::wide_res_read_rms_norm_fwht_q8_1_blocksum(
            &dev, &gs, &grw, &gnw, &gn0, &g_qs0, &g_sc0, &g_su0, h, hc, eps, true,
        );
        hyperconn::wide_res_read(&dev, &gs, &grw, &gtmp, 1, h, hc);
        norm::rms_norm(&dev, &gtmp, &gnw, &gn1, 1, h, eps);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(&dev, &gn1, &g_qs1, &g_sc1, &g_su1, h);
        assert!(max_abs_diff(&dev.read_f32(&gn0).unwrap(), &dev.read_f32(&gn1).unwrap()) < 1e-5);
        assert_eq!(
            dev.read_u32(&g_qs0).unwrap(),
            dev.read_u32(&g_qs1).unwrap(),
            "wide_res fwht q8_qs mismatch"
        );
    }

    // 5. gdp_conv1d_split_l2norm_expand_b1 & gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1
    {
        let nh = 4usize;
        let dk = 64usize;
        let dv = 64usize;
        let r = 2usize;
        let ck = 4usize;
        let hist = ck - 1;
        let q_dim = nh * dk;
        let k_dim = r * nh * dk;
        let v_dim = r * nh * dv;
        let ch = q_dim + k_dim + v_dim;
        let qp: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        let kp: Vec<f32> = (0..k_dim).map(|i| ((i as f32) * 0.07).cos()).collect();
        let vp: Vec<f32> = (0..v_dim).map(|i| ((i as f32) * 0.03).sin()).collect();
        let cs0: Vec<f32> = (0..hist * ch)
            .map(|i| ((i as f32) * 0.02).cos() * 0.3)
            .collect();
        let cw: Vec<f32> = (0..ch * ck)
            .map(|i| ((i as f32) * 0.04).sin() * 0.4)
            .collect();
        let alpha: Vec<f32> = vec![0.1, -0.2, 0.3, -0.4];
        let beta_raw: Vec<f32> = (0..r * nh).map(|i| i as f32 * 0.1 - 0.3).collect();
        let dt_b: Vec<f32> = vec![0.5, 0.2, -0.1, 0.3];
        let ssm_a: Vec<f32> = vec![-0.5, -0.6, -0.4, -0.7];
        let (gqp, gkp, gvp, gcw) = (
            dev.create_f32(&qp),
            dev.create_f32(&kp),
            dev.create_f32(&vp),
            dev.create_f32(&cw),
        );
        let (ga, gbr, gdt, gsa) = (
            dev.create_f32(&alpha),
            dev.create_f32(&beta_raw),
            dev.create_f32(&dt_b),
            dev.create_f32(&ssm_a),
        );
        let gcs_f = dev.create_f32(&cs0);
        let gcs_u = dev.create_f32(&cs0);
        let (qe_f, ke_f, ve_f, ge_f, be_f) = (
            dev.empty_f32(r * q_dim),
            dev.empty_f32(k_dim),
            dev.empty_f32(v_dim),
            dev.empty_f32(r * nh),
            dev.empty_f32(r * nh),
        );
        let (qe_u, ke_u, ve_u, ge_u, be_u) = (
            dev.empty_f32(r * q_dim),
            dev.empty_f32(k_dim),
            dev.empty_f32(v_dim),
            dev.empty_f32(r * nh),
            dev.empty_f32(r * nh),
        );
        deltanet::gdp_conv1d_split_l2norm_expand_b1(
            &dev, &gqp, &gkp, &gvp, &gcs_f, &gcw, &ga, &gbr, &gdt, &gsa, &qe_f, &ke_f, &ve_f,
            &ge_f, &be_f, nh, dk, dv, r, ck, 1e-6, -5.0,
        );
        let mut qkv = vec![0.0f32; ch];
        qkv[..q_dim].copy_from_slice(&qp);
        qkv[q_dim..q_dim + k_dim].copy_from_slice(&kp);
        qkv[q_dim + k_dim..].copy_from_slice(&vp);
        let gqkv = dev.create_f32(&qkv);
        let gmix = dev.empty_f32(ch);
        deltanet::ssm_conv1d(&dev, &gqkv, &gcs_u, &gcw, &gmix, 1, ch, ck, 1, true);
        deltanet::gdp_split_l2norm_expand(
            &dev, &gmix, &ga, &gbr, &gdt, &gsa, &qe_u, &ke_u, &ve_u, &ge_u, &be_u, 1, nh, dk, dv,
            r, 1e-6, -5.0,
        );
        assert!(max_abs_diff(&dev.read_f32(&qe_f).unwrap(), &dev.read_f32(&qe_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ke_f).unwrap(), &dev.read_f32(&ke_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ve_f).unwrap(), &dev.read_f32(&ve_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&ge_f).unwrap(), &dev.read_f32(&ge_u).unwrap()) < 1e-5);
        assert!(max_abs_diff(&dev.read_f32(&be_f).unwrap(), &dev.read_f32(&be_u).unwrap()) < 1e-5);
        assert!(
            max_abs_diff(
                &dev.read_f32(&gcs_f).unwrap(),
                &dev.read_f32(&gcs_u).unwrap()
            ) < 1e-5
        );

        let dn_out: Vec<f32> = (0..r * nh * dv)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let gate_p: Vec<f32> = (0..nh * dv).map(|i| ((i as f32) * 0.06).cos()).collect();
        let sn: Vec<f32> = (0..nh * dv).map(|i| 0.9 + (i % 5) as f32 * 0.04).collect();
        let (gdn, ggp, gsn) = (
            dev.create_f32(&dn_out),
            dev.create_f32(&gate_p),
            dev.create_f32(&sn),
        );
        let (gqs0, gsc0, gsu0) = (
            dev.empty_u32(nh * dv / 4),
            dev.empty_f32(nh * dv / 32),
            dev.empty_u32(nh * dv / 32),
        );
        let (gqs1, gsc1, gsu1) = (
            dev.empty_u32(nh * dv / 4),
            dev.empty_f32(nh * dv / 32),
            dev.empty_u32(nh * dv / 32),
        );
        let gtmp = dev.empty_f32(nh * dv);
        deltanet::gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1(
            &dev, &gdn, &ggp, &gsn, &gqs0, &gsc0, &gsu0, nh, dv, r, 1e-5,
        );
        deltanet::gdp_extract_gate_rmsnorm(&dev, &gdn, &ggp, &gsn, &gtmp, 1, nh, dv, r, 1e-5);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            &dev,
            &gtmp,
            &gqs1,
            &gsc1,
            &gsu1,
            nh * dv,
        );
        assert_eq!(
            dev.read_u32(&gqs0).unwrap(),
            dev.read_u32(&gqs1).unwrap(),
            "gdp extract fwht q8_qs mismatch"
        );
    }

    // 6. UProg45/46 fused HC collapse + UProg24/45/46 fused gate_up_swiglu_fwht_q8_1_blocksum_b1
    {
        let h = 128usize;
        let hc = 4usize;
        let hc_lr = 64usize;
        let inter = 64usize;
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.13).sin() * 0.6).collect();
        let x_lo: Vec<f32> = (0..hc_lr)
            .map(|i| ((i as f32) * 0.17).cos() * 0.7)
            .collect();
        let xn: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.05).sin()).collect();
        let gx = dev.create_f32(&x);
        let gxlo = dev.create_f32(&x_lo);
        let gxn = dev.create_f32(&xn);
        let (x_qs, x_sc, x_su) = (
            dev.empty_u32(h / 4),
            dev.empty_f32(h / 32),
            dev.empty_u32(h / 32),
        );
        let (lo_qs, lo_sc, lo_su) = (
            dev.empty_u32(hc_lr / 4),
            dev.empty_f32(hc_lr / 32),
            dev.empty_u32(hc_lr / 32),
        );
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(&dev, &gx, &x_qs, &x_sc, &x_su, h);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            &dev, &gxlo, &lo_qs, &lo_sc, &lo_su, hc_lr,
        );

        let w_hc: Vec<f32> = (0..hc * h * hc_lr)
            .map(|i| ((i as f32) * 0.021).sin() * 0.25)
            .collect();
        let wg: Vec<f32> = (0..inter * h)
            .map(|i| ((i as f32) * 0.031).sin() * 0.25)
            .collect();
        let wu: Vec<f32> = (0..inter * h)
            .map(|i| ((i as f32) * 0.029).cos() * 0.25)
            .collect();

        for pb in [5u8, 6u8] {
            let (hb4, hb2, hsc) = if pb == 5 {
                let p = dubu_core::quantize_uprog45(&w_hc, hc * h, hc_lr).unwrap();
                (
                    dev.create_u32(&p.plane_b4),
                    dev.create_u32(&p.plane_b1),
                    dev.create_u32(&p.scales),
                )
            } else {
                let p = dubu_core::quantize_uprog46(&w_hc, hc * h, hc_lr).unwrap();
                (
                    dev.create_u32(&p.plane_b4),
                    dev.create_u32(&p.plane_b2),
                    dev.create_u32(&p.scales),
                )
            };
            let go_fused = dev.empty_f32(h);
            let g_gate = dev.empty_f32(hc * h);
            let go_ref = dev.empty_f32(h);
            uma_quant_kernels::gemv_uprog46_q8_1_hc_up_collapse_fwht_blocksum_b1(
                &dev,
                &hb4,
                &hb2,
                &hsc,
                &lo_qs,
                &lo_sc,
                &lo_su,
                &gxn,
                Some(&go_fused),
                None,
                None,
                hc,
                h,
                hc_lr,
                pb,
            );
            if pb == 5 {
                uma_quant_kernels::gemv_uprog45_q8_1_dp4a(
                    &dev,
                    &hb4,
                    &hb2,
                    &hsc,
                    &lo_qs,
                    &lo_sc,
                    &lo_su,
                    &g_gate,
                    hc * h,
                    hc_lr,
                    false,
                );
            } else {
                uma_quant_kernels::gemv_uprog46_q8_1_dp4a(
                    &dev,
                    &hb4,
                    &hb2,
                    &hsc,
                    &lo_qs,
                    &lo_sc,
                    &lo_su,
                    &g_gate,
                    hc * h,
                    hc_lr,
                    pb,
                );
            }
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                &dev,
                &gxn,
                &g_gate,
                Some(&go_ref),
                None,
                None,
                1,
                hc,
                h,
                true,
            );
            let dhc = max_abs_diff(
                &dev.read_f32(&go_fused).unwrap(),
                &dev.read_f32(&go_ref).unwrap(),
            );
            assert!(dhc < 1e-4, "uprog46 pb={pb} hc collapse diff={dhc}");

            let (gb4, gb2, gsc, ub4, ub2, usc) = if pb == 5 {
                let pg = dubu_core::quantize_uprog45(&wg, inter, h).unwrap();
                let pu = dubu_core::quantize_uprog45(&wu, inter, h).unwrap();
                (
                    dev.create_u32(&pg.plane_b4),
                    dev.create_u32(&pg.plane_b1),
                    dev.create_u32(&pg.scales),
                    dev.create_u32(&pu.plane_b4),
                    dev.create_u32(&pu.plane_b1),
                    dev.create_u32(&pu.scales),
                )
            } else {
                let pg = dubu_core::quantize_uprog46(&wg, inter, h).unwrap();
                let pu = dubu_core::quantize_uprog46(&wu, inter, h).unwrap();
                (
                    dev.create_u32(&pg.plane_b4),
                    dev.create_u32(&pg.plane_b2),
                    dev.create_u32(&pg.scales),
                    dev.create_u32(&pu.plane_b4),
                    dev.create_u32(&pu.plane_b2),
                    dev.create_u32(&pu.scales),
                )
            };
            let (oqs0, osc0, osu0) = (
                dev.empty_u32(inter / 4),
                dev.empty_f32(inter / 32),
                dev.empty_u32(inter / 32),
            );
            let (oqs1, osc1, osu1) = (
                dev.empty_u32(inter / 4),
                dev.empty_f32(inter / 32),
                dev.empty_u32(inter / 32),
            );
            let (gg, gu) = (dev.empty_f32(inter), dev.empty_f32(inter));
            uma_quant_kernels::gemv_uprog46_gate_up_swiglu_fwht_q8_1_blocksum_b1(
                &dev, &gb4, &gb2, &gsc, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &oqs0, &osc0, &osu0,
                inter, h, pb,
            );
            if pb == 5 {
                uma_quant_kernels::gemv_uprog45_q8_1_dp4a(
                    &dev, &gb4, &gb2, &gsc, &x_qs, &x_sc, &x_su, &gg, inter, h, false,
                );
                uma_quant_kernels::gemv_uprog45_q8_1_dp4a(
                    &dev, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &gu, inter, h, false,
                );
            } else {
                uma_quant_kernels::gemv_uprog46_q8_1_dp4a(
                    &dev, &gb4, &gb2, &gsc, &x_qs, &x_sc, &x_su, &gg, inter, h, pb,
                );
                uma_quant_kernels::gemv_uprog46_q8_1_dp4a(
                    &dev, &ub4, &ub2, &usc, &x_qs, &x_sc, &x_su, &gu, inter, h, pb,
                );
            }
            activation::fused_swiglu(&dev, &gg, &gu, &gg, inter);
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                &dev, &gg, &oqs1, &osc1, &osu1, inter,
            );
            assert_eq!(
                dev.read_u32(&oqs0).unwrap(),
                dev.read_u32(&oqs1).unwrap(),
                "uprog46 pb={pb} gate_up_swiglu mismatch"
            );
        }

        let pg24 = dubu_core::quantize_uprog24(&wg, inter, h).unwrap();
        let pu24 = dubu_core::quantize_uprog24(&wu, inter, h).unwrap();
        let (ghi, glo, gsc) = (
            dev.create_u32(&pg24.plane_hi),
            dev.create_u32(&pg24.plane_lo),
            dev.create_u32(&pg24.scales),
        );
        let (uhi, ulo, usc) = (
            dev.create_u32(&pu24.plane_hi),
            dev.create_u32(&pu24.plane_lo),
            dev.create_u32(&pu24.scales),
        );
        let (oqs0, osc0, osu0) = (
            dev.empty_u32(inter / 4),
            dev.empty_f32(inter / 32),
            dev.empty_u32(inter / 32),
        );
        let (oqs1, osc1, osu1) = (
            dev.empty_u32(inter / 4),
            dev.empty_f32(inter / 32),
            dev.empty_u32(inter / 32),
        );
        let (gg, gu) = (dev.empty_f32(inter), dev.empty_f32(inter));
        uma_quant_kernels::gemv_uprog24_gate_up_swiglu_fwht_q8_1_blocksum_b1(
            &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &x_qs, &x_sc, &x_su, &oqs0, &osc0, &osu0,
            inter, h,
        );
        uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
            &dev, &ghi, &glo, &gsc, &x_qs, &x_sc, &gg, inter, h,
        );
        uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
            &dev, &uhi, &ulo, &usc, &x_qs, &x_sc, &gu, inter, h,
        );
        activation::fused_swiglu(&dev, &gg, &gu, &gg, inter);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(&dev, &gg, &oqs1, &osc1, &osu1, inter);
        assert_eq!(
            dev.read_u32(&oqs0).unwrap(),
            dev.read_u32(&oqs1).unwrap(),
            "uprog24 gate_up_swiglu mismatch"
        );
    }
}

#[test]
fn spread_x4_formulas_bit_exact() {
    for hi in [0u32, 0x1234_5600, 0xFFFF_FF00, 0xA5A5_0F00] {
        for b in 0u32..256 {
            let v = hi | b;
            let got1 = ((v & 0x0F).wrapping_mul(0x0020_4081)) & 0x0101_0101;
            let ref1 = (v & 0x01) | ((v & 0x02) << 7) | ((v & 0x04) << 14) | ((v & 0x08) << 21);
            assert_eq!(got1, ref1, "spread_1bit_x4 mismatch for v={v:#x}");

            let v8 = v & 0xFF;
            let t = v8 | (v8 << 12);
            let got2 = (t | (t << 6)) & 0x0303_0303;
            let ref2 = (v & 0x03) | ((v & 0x0C) << 6) | ((v & 0x30) << 12) | ((v & 0xC0) << 18);
            assert_eq!(got2, ref2, "spread_2bit_x4 mismatch for v={v:#x}");
        }
    }
}

#[test]
fn wave10b_fused_gate_up_swiglu_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }
    for &batch in &[72usize, 192usize] {
        let rows = 128usize;
        let cols = 128usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.037).sin() * 0.5)
            .collect();
        let wg: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.3)
            .collect();
        let wu: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).sin() * 0.3)
            .collect();
        let gx = dev.create_f32(&x);
        let gx_rot = dev.empty_f32(batch * cols);
        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);

        // 1. UProg24
        {
            let pg = dubu_core::quantize_uprog24(&wg, rows, cols).unwrap();
            let pu = dubu_core::quantize_uprog24(&wu, rows, cols).unwrap();
            let (ghi, glo, gsc) = (
                dev.create_u32(&pg.plane_hi),
                dev.create_u32(&pg.plane_lo),
                dev.create_u32(&pg.scales),
            );
            let (uhi, ulo, usc) = (
                dev.create_u32(&pu.plane_hi),
                dev.create_u32(&pu.plane_lo),
                dev.create_u32(&pu.scales),
            );
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            uma_quant_kernels::gemm_uprog24_full(
                &dev, &ghi, &glo, &gsc, &gx_rot, &og, batch, rows, cols,
            );
            uma_quant_kernels::gemm_uprog24_full(
                &dev, &uhi, &ulo, &usc, &gx_rot, &ou, batch, rows, cols,
            );
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            uma_quant_kernels::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(uma_quant_kernels::gemm_uprog24_gate_up_swiglu_wmma(
                    &dev, &ghi, &glo, &gsc, &uhi, &ulo, &usc, &gx_rot, &out, batch, rows, cols,
                    fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 2e-3,
                    "uprog24 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }

        // 2. UProg46 (UMA Row-Quad fmt_id=4)
        {
            let pg = dubu_core::quantize_uprog46(&wg, rows, cols).unwrap();
            let pu = dubu_core::quantize_uprog46(&wu, rows, cols).unwrap();
            let (gb4, gb2, gsc) = (
                dev.create_u32(&pg.plane_b4),
                dev.create_u32(&pg.plane_b2),
                dev.create_u32(&pg.scales),
            );
            let (ub4, ub2, usc) = (
                dev.create_u32(&pu.plane_b4),
                dev.create_u32(&pu.plane_b2),
                dev.create_u32(&pu.scales),
            );
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            uma_quant_kernels::gemm_uprog46(
                &dev, &gb4, &gb2, &gsc, &gx_rot, &og, batch, rows, cols,
            );
            uma_quant_kernels::gemm_uprog46(
                &dev, &ub4, &ub2, &usc, &gx_rot, &ou, batch, rows, cols,
            );
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            uma_quant_kernels::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(uma_quant_kernels::gemm_uma_gate_up_swiglu_wmma(
                    &dev, &gb4, &gb2, &gsc, &gsc, &ub4, &ub2, &usc, &usc, &gx_rot, &out, batch,
                    rows, cols, 4, fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 2e-3,
                    "uprog46 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }

        // 3. Q8_0SoA
        {
            let make_q8 = |seed: usize| {
                let n_blk = rows * (cols / 32);
                let mut raw = vec![0u8; n_blk * 34];
                for b in 0..n_blk {
                    let sc = half::f16::from_f32(0.015 + ((b + seed) % 5) as f32 * 0.004);
                    raw[b * 34..b * 34 + 2].copy_from_slice(&sc.to_le_bytes());
                    for j in 0..32 {
                        raw[b * 34 + 2 + j] =
                            ((((b * 7 + j * 13 + seed) % 31) as i32) - 15) as i8 as u8;
                    }
                }
                let rep = dubu_core::repack_q8_0(&raw, rows, cols).unwrap();
                (
                    dev.create_u32(&rep.qs),
                    dev.create_u32(&rep.scales),
                    cols / 4,
                    rep.scales_per_row_u32,
                )
            };
            let (gqs, gsc, qstr, sstr) = make_q8(5);
            let (uqs, usc, _, _) = make_q8(17);
            let (og, ou) = (dev.empty_f32(batch * rows), dev.empty_f32(batch * rows));
            let ref_act = dev.empty_f32(batch * rows);
            let ref_rot = dev.empty_f32(batch * rows);
            gemm::gemm_q8_0_soa_strided(&dev, &gqs, &gsc, &gx, &og, batch, rows, cols, qstr, sstr);
            gemm::gemm_q8_0_soa_strided(&dev, &uqs, &usc, &gx, &ou, batch, rows, cols, qstr, sstr);
            activation::fused_swiglu(&dev, &og, &ou, &ref_act, batch * rows);
            uma_quant_kernels::fwht_rows_block32(&dev, &ref_act, &ref_rot, batch * rows);
            let r_plain = dev.read_f32(&ref_act).unwrap();
            let r_fwht = dev.read_f32(&ref_rot).unwrap();

            for fuse_fwht in [false, true] {
                let out = dev.empty_f32(batch * rows);
                assert!(gemm::gemm_q8_0_gate_up_swiglu_wmma(
                    &dev, &gqs, &gsc, &uqs, &usc, &gx, &out, batch, rows, cols, qstr, sstr,
                    fuse_fwht,
                ));
                let got = dev.read_f32(&out).unwrap();
                let expected = if fuse_fwht { &r_fwht } else { &r_plain };
                let diff = max_abs_diff(&got, expected);
                assert!(
                    diff < 5e-3,
                    "q8_0 b={batch} fused gate_up_swiglu fuse_fwht={fuse_fwht} diff={diff}"
                );
            }
        }
    }

    // 4. Standalone 128x128x32 (stride=36) parity for UProg24 & UProg46 (wgs_128 >= 40).
    let (batch, rows, cols) = (512usize, 1280usize, 128usize);
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.017).sin() * 0.4)
        .collect();
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.013).cos() * 0.25)
        .collect();
    let gx = dev.create_f32(&x);
    let gx_rot = dev.empty_f32(batch * cols);
    uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * cols);
    let pg24 = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
    let (hi, lo, sc) = (
        dev.create_u32(&pg24.plane_hi),
        dev.create_u32(&pg24.plane_lo),
        dev.create_u32(&pg24.scales),
    );
    let out24 = dev.empty_f32(batch * rows);
    let ref24 = dev.empty_f32(128 * rows);
    uma_quant_kernels::gemm_uprog24_full(&dev, &hi, &lo, &sc, &gx_rot, &out24, batch, rows, cols);
    uma_quant_kernels::gemm_uprog24_full(&dev, &hi, &lo, &sc, &gx_rot, &ref24, 128, rows, cols);
    let g24 = dev.read_f32(&out24).unwrap();
    let r24 = dev.read_f32(&ref24).unwrap();
    let d24 = max_abs_diff(&g24[..128 * rows], &r24);
    assert!(d24 < 1e-3, "uprog24 128x128x32 parity diff={d24}");

    let pg46 = dubu_core::quantize_uprog46(&w, rows, cols).unwrap();
    let (b4, b2, sc46) = (
        dev.create_u32(&pg46.plane_b4),
        dev.create_u32(&pg46.plane_b2),
        dev.create_u32(&pg46.scales),
    );
    let out46 = dev.empty_f32(batch * rows);
    let ref46 = dev.empty_f32(128 * rows);
    uma_quant_kernels::gemm_uprog46(&dev, &b4, &b2, &sc46, &gx_rot, &out46, batch, rows, cols);
    uma_quant_kernels::gemm_uprog46(&dev, &b4, &b2, &sc46, &gx_rot, &ref46, 128, rows, cols);
    let g46 = dev.read_f32(&out46).unwrap();
    let r46 = dev.read_f32(&ref46).unwrap();
    let d46 = max_abs_diff(&g46[..128 * rows], &r46);
    assert!(d46 < 1e-3, "uprog46 128x128x32 parity diff={d46}");
}

#[test]
fn wave10c_qwen4_hc_f32_fwht_and_up_collapse_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        return;
    }
    let hc = 4usize;
    let h = 128usize;
    let hc_lr = 128usize;
    let eps = 1e-5f32;

    for &batch in &[72usize, 128usize] {
        let streams_data: Vec<f32> = (0..batch * hc * h)
            .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let norm_w: Vec<f32> = (0..hc * h)
            .map(|i| 0.7 + ((i * 13 + 5) % 29) as f32 * 0.02)
            .collect();
        let block_out_data: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 11 + 7) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let inj_logits_data: Vec<f32> = (0..batch * hc)
            .map(|i| (((i * 19 + 1) % 53) as f32 - 26.0) * 0.08)
            .collect();

        let gs = dev.create_f32(&streams_data);
        let gw = dev.create_f32(&norm_w);
        let xn_ref = dev.empty_f32(batch * hc * h);
        let xn_rot_ref = dev.empty_f32(batch * hc * h);
        hyperconn::grouped_rms_norm_q8_1(
            &dev,
            &gs,
            &gw,
            Some(&xn_ref),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        uma_quant_kernels::fwht_rows_block32(&dev, &xn_ref, &xn_rot_ref, batch * hc * h);

        let xn_f = dev.empty_f32(batch * hc * h);
        let xn_rot_f = dev.empty_f32(batch * hc * h);
        hyperconn::grouped_rms_norm_f32_fwht(
            &dev,
            &gs,
            &gw,
            Some(&xn_f),
            &xn_rot_f,
            batch,
            hc,
            h,
            eps,
        );
        let d_xn = max_abs_diff(
            &dev.read_f32(&xn_f).unwrap(),
            &dev.read_f32(&xn_ref).unwrap(),
        );
        let d_xnr = max_abs_diff(
            &dev.read_f32(&xn_rot_f).unwrap(),
            &dev.read_f32(&xn_rot_ref).unwrap(),
        );
        assert!(d_xn < 1e-5, "grouped_rms_norm b={batch} xn diff={d_xn}");
        assert!(d_xnr < 1e-4, "grouped_rms_norm b={batch} fwht diff={d_xnr}");

        let gs_r = dev.create_f32(&streams_data);
        let gs_f = dev.create_f32(&streams_data);
        let gb = dev.create_f32(&block_out_data);
        let gi = dev.create_f32(&inj_logits_data);
        let ixn_ref = dev.empty_f32(batch * hc * h);
        let ixn_rot_ref = dev.empty_f32(batch * hc * h);
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
            &dev,
            &gs_r,
            &gb,
            &gi,
            &gw,
            Some(&ixn_ref),
            None,
            None,
            batch,
            hc,
            h,
            eps,
        );
        uma_quant_kernels::fwht_rows_block32(&dev, &ixn_ref, &ixn_rot_ref, batch * hc * h);

        let ixn_f = dev.empty_f32(batch * hc * h);
        let ixn_rot_f = dev.empty_f32(batch * hc * h);
        hyperconn::qwen4_hc_inject_and_grouped_rms_norm_f32_fwht(
            &dev,
            &gs_f,
            &gb,
            &gi,
            &gw,
            Some(&ixn_f),
            &ixn_rot_f,
            batch,
            hc,
            h,
            eps,
        );
        let d_is = max_abs_diff(&dev.read_f32(&gs_f).unwrap(), &dev.read_f32(&gs_r).unwrap());
        let d_ixn = max_abs_diff(
            &dev.read_f32(&ixn_f).unwrap(),
            &dev.read_f32(&ixn_ref).unwrap(),
        );
        let d_ixnr = max_abs_diff(
            &dev.read_f32(&ixn_rot_f).unwrap(),
            &dev.read_f32(&ixn_rot_ref).unwrap(),
        );
        assert!(d_is < 1e-5, "hc_inject b={batch} stream diff={d_is}");
        assert!(d_ixn < 1e-5, "hc_inject b={batch} xn diff={d_ixn}");
        assert!(d_ixnr < 1e-4, "hc_inject b={batch} fwht diff={d_ixnr}");

        let lo_inj_data: Vec<f32> = (0..batch * (hc_lr + hc))
            .map(|i| (((i * 23 + 9) % 101) as f32 - 50.0) * 0.05)
            .collect();
        let glo = dev.create_f32(&lo_inj_data);
        let lo_ref = dev.empty_f32(batch * hc_lr);
        let lo_rot_ref = dev.empty_f32(batch * hc_lr);
        let inj_ref = dev.empty_f32(batch * hc);
        hyperconn::qwen4_hc_silu_scale_q8_1(
            &dev,
            &glo,
            Some(&lo_ref),
            &inj_ref,
            None,
            None,
            batch,
            hc_lr,
            hc,
            hc,
        );
        uma_quant_kernels::fwht_rows_block32(&dev, &lo_ref, &lo_rot_ref, batch * hc_lr);

        let lo_rot_f = dev.empty_f32(batch * hc_lr);
        let inj_f = dev.empty_f32(batch * hc);
        hyperconn::qwen4_hc_silu_scale_fwht_f32(
            &dev, &glo, &lo_rot_f, &inj_f, batch, hc_lr, hc, hc,
        );
        let d_lo = max_abs_diff(
            &dev.read_f32(&lo_rot_f).unwrap(),
            &dev.read_f32(&lo_rot_ref).unwrap(),
        );
        let d_inj = max_abs_diff(
            &dev.read_f32(&inj_f).unwrap(),
            &dev.read_f32(&inj_ref).unwrap(),
        );
        assert!(d_lo < 1e-4, "hc_silu_scale b={batch} lo_rot diff={d_lo}");
        assert!(d_inj < 1e-6, "hc_silu_scale b={batch} inj diff={d_inj}");

        let up_w: Vec<f32> = (0..(hc * h) * hc_lr)
            .map(|i| (((i * 29 + 13) % 127) as f32 - 63.0) * 0.015)
            .collect();
        let pg = dubu_core::quantize_uprog24(&up_w, hc * h, hc_lr).unwrap();
        let u_hi = dev.create_u32(&pg.plane_hi);
        let u_lo = dev.create_u32(&pg.plane_lo);
        let u_sc = dev.create_u32(&pg.scales);
        let gate_ref = dev.empty_f32(batch * hc * h);
        let cur_ref = dev.empty_f32(batch * h);
        let cur_rot_ref = dev.empty_f32(batch * h);
        uma_quant_kernels::gemm_uprog24_full(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &gate_ref,
            batch,
            hc * h,
            hc_lr,
        );
        hyperconn::qwen4_hc_collapse_gated_q8_1(
            &dev,
            &xn_f,
            &gate_ref,
            Some(&cur_ref),
            None,
            None,
            batch,
            hc,
            h,
            true,
        );
        uma_quant_kernels::fwht_rows_block32(&dev, &cur_ref, &cur_rot_ref, batch * h);
        let cur_ref_h = dev.read_f32(&cur_ref).unwrap();
        let cur_rot_ref_h = dev.read_f32(&cur_rot_ref).unwrap();

        let cur_f = dev.empty_f32(batch * h);
        let cur_rot_f = dev.empty_f32(batch * h);
        let ok = uma_quant_kernels::gemm_uprog24_wmma_hc_up_collapse_w32(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &xn_f,
            Some(&cur_f),
            Some(&cur_rot_f),
            batch,
            hc,
            h,
            hc_lr,
        );
        assert!(ok, "hc_up_collapse_w32 launch failed");
        let d_cur = max_abs_diff(&dev.read_f32(&cur_f).unwrap(), &cur_ref_h);
        let d_curr = max_abs_diff(&dev.read_f32(&cur_rot_f).unwrap(), &cur_rot_ref_h);
        assert!(d_cur < 2e-3, "hc_up_collapse b={batch} cur diff={d_cur}");
        assert!(
            d_curr < 3e-3,
            "hc_up_collapse b={batch} cur_rot diff={d_curr}"
        );

        let cur_only = dev.empty_f32(batch * h);
        let ok2 = uma_quant_kernels::gemm_uprog24_wmma_hc_up_collapse_w32(
            &dev,
            &u_hi,
            &u_lo,
            &u_sc,
            &lo_rot_f,
            &xn_f,
            Some(&cur_only),
            None,
            batch,
            hc,
            h,
            hc_lr,
        );
        assert!(ok2);
        let d_cur2 = max_abs_diff(&dev.read_f32(&cur_only).unwrap(), &cur_ref_h);
        assert!(
            d_cur2 < 2e-3,
            "hc_up_collapse cur_only b={batch} diff={d_cur2}"
        );
    }
}

#[test]
fn wave10f_sigmoid_mul_fwht_parity() {
    let dev = test_device();
    for &n in &[32usize, 256usize, 4096usize] {
        let x: Vec<f32> = (0..n)
            .map(|i| (((i * 17 + 5) % 97) as f32 - 48.0) * 0.05)
            .collect();
        let g: Vec<f32> = (0..n)
            .map(|i| (((i * 13 + 9) % 89) as f32 - 44.0) * 0.06)
            .collect();

        let gx = dev.create_f32(&x);
        let gg = dev.create_f32(&g);
        let g_mid = dev.empty_f32(n);
        let g_ref = dev.empty_f32(n);
        crate::activation::sigmoid_mul(&dev, &gx, &gg, &g_mid, n);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_mid, &g_ref, n);
        let ref_h = dev.read_f32(&g_ref).unwrap();

        let g_oop = dev.empty_f32(n);
        crate::activation::sigmoid_mul_fwht(&dev, &gx, &gg, &g_oop, n);
        let d_oop = max_abs_diff(&dev.read_f32(&g_oop).unwrap(), &ref_h);
        assert!(d_oop < 1e-5, "sigmoid_mul_fwht oop n={n} diff={d_oop}");

        let gx_ip = dev.create_f32(&x);
        crate::activation::sigmoid_mul_fwht(&dev, &gx_ip, &gg, &gx_ip, n);
        let d_ip = max_abs_diff(&dev.read_f32(&gx_ip).unwrap(), &ref_h);
        assert!(d_ip < 1e-5, "sigmoid_mul_fwht inplace n={n} diff={d_ip}");
    }
}
