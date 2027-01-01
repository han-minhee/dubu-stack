use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::{metal, quant};

#[test]
#[ignore = "live Apple Silicon Iter-3 DQ3X peak + fused norm/FWHT + 0-shmem RoPE + argmax + Q4K fused MLP A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter3_e2e_micro_ab() {
    use crate::kernels::{activation, norm, rope, sampling};
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..4 {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            dev.sync().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Iter-3 DQ3X Peak + Fused Norm/FWHT + 0-Shmem RoPE + Argmax + Q4K MLP A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Warm DVFS clocks.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0xA0A0_A0A0u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. DQ3X fused MLP: unfused 3-launch vs fused rpp=2 (branchless) vs fused rpp=4 (uint4).
    for &(rows, cols) in &[(14336usize, 4096usize), (12288, 6144)] {
        let rq = rows / 4;
        let bpr = cols / 32;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout_g = dev.empty_f32(rows);
        let gout_u = dev.empty_f32(rows);
        let gout_f = dev.empty_f32(rows);
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let usc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let ub1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let ub2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let uol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let bytes3x = (2 * (rq * bpr * 13 + rows * 16) * 4) as f64;

        let ms_unfused = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &gout_g, rows, cols);
            quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &gout_u, rows, cols);
            activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(2, Ordering::Relaxed);
        let ms_r2 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(4, Ordering::Relaxed);
        let ms_r4 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        metal::gemv::TEST_DQ3X_FUSED_RPP.store(0, Ordering::Relaxed);
        println!(
            "DQ3X Fused MLP [{rows}x{cols}] | unfused: {ms_unfused:.3} ms ({:.1} GB/s) | rpp2: {ms_r2:.3} ms ({:.1} GB/s, {:.2}x) | rpp4 uint4: {ms_r4:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes3x / (ms_unfused * 1e6),
            bytes3x / (ms_r2 * 1e6),
            ms_unfused / ms_r2,
            bytes3x / (ms_r4 * 1e6),
            ms_unfused / ms_r4,
        );
    }

    // 2. Q4_K compact (148 B) single-launch fused MLP vs unfused 3-launch.
    for &(rows, cols) in &[(9728usize, 2560usize), (14336, 4096)] {
        let blocks = rows * (cols / 256);
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let g_qs = dev.create_u32(&vec![0x5A5A_3C3Cu32; blocks * 32]);
        let g_sm = dev.create_u32(&vec![0x3000_3200u32; blocks * 5]);
        let u_qs = dev.create_u32(&vec![0x3C3C_5A5Au32; blocks * 32]);
        let u_sm = dev.create_u32(&vec![0x3100_3300u32; blocks * 5]);
        let out_g = dev.empty_f32(rows);
        let out_u = dev.empty_f32(rows);
        let out_f = dev.empty_f32(rows);
        let bytes = (2 * blocks * 148) as f64;
        let ms_unfused = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &g_qs, &g_sm, &gx, &out_g, rows, cols, true,
            ));
            assert!(metal::try_gemv_q4k_metal_rowpair(
                &dev, &u_qs, &u_sm, &gx, &out_u, rows, cols, true,
            ));
            activation::fused_swiglu(&dev, &out_g, &out_u, &out_f, rows);
        });
        let ms_fused = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_q4k_gate_up_act_metal(
                &dev,
                &g_qs,
                &g_sm,
                &u_qs,
                &u_sm,
                &gx,
                &out_f,
                rows,
                cols,
                true,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Q4K Compact MLP [{rows}x{cols}] | unfused 3-launch: {ms_unfused:.3} ms ({:.1} GB/s) | metal fused 1-launch: {ms_fused:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes / (ms_unfused * 1e6),
            bytes / (ms_fused * 1e6),
            ms_unfused / ms_fused,
        );
    }

    // 3. Fused Residual Add + RMSNorm + FWHT-32 (legacy scalar vs metal float4).
    for &(rows, cols) in &[(1usize, 5376usize), (128, 4096), (128, 5376)] {
        let g_res = dev.create_f32(&vec![0.05f32; rows * cols]);
        let g_delta = dev.create_f32(&vec![0.02f32; rows * cols]);
        let g_w = dev.create_f32(&vec![1.0f32; cols]);
        let g_norm = dev.empty_f32(rows * cols);
        let g_fwht = dev.empty_f32(rows * cols);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 20, || {
            norm::fused_add_rms_norm_fwht(
                &dev, &g_res, &g_delta, &g_w, &g_norm, &g_fwht, rows, cols, 1e-6,
            );
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 20, || {
            norm::fused_add_rms_norm_fwht(
                &dev, &g_res, &g_delta, &g_w, &g_norm, &g_fwht, rows, cols, 1e-6,
            );
        });
        println!(
            "Add+RMSNorm+FWHT [{rows}x{cols}] | legacy scalar: {ms_leg:.4} ms | metal float4: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }

    // 4. QK-RMSNorm + RoPE in-place (legacy shmem vs metal 0-shmem Wave32).
    for &(batch, nh, hd) in &[
        (1usize, 32usize, 256usize),
        (128, 32, 128),
        (128, 32, 256),
        (128, 32, 512),
    ] {
        let g_buf = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
        let g_nw = dev.create_f32(&vec![1.0f32; hd]);
        let rcfg = rope::RopeConfig::standard(hd, 1_000_000.0, true);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 20, || {
            rope::rms_norm_rope_inplace(&dev, &g_buf, &g_nw, 128, batch, nh, hd, 1e-6, rcfg);
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 20, || {
            rope::rms_norm_rope_inplace(&dev, &g_buf, &g_nw, 128, batch, nh, hd, 1e-6, rcfg);
        });
        println!(
            "QK-RMSNorm+RoPE B={batch:<3} nh={nh} hd={hd} | legacy shmem: {ms_leg:.4} ms | metal 0-shmem: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }

    // 5. LM Head Argmax (legacy scalar vs metal float4 Wave32).
    for &vocab in &[151936usize, 262144usize] {
        let g_logits = dev.create_f32(&vec![0.05f32; vocab]);
        let g_s1v = dev.empty_f32(256);
        let g_s1i = dev.empty_u32(256);
        let g_out = dev.empty_u32(1);

        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(true, Ordering::Relaxed);
        let ms_leg = time_ms(&dev, 25, || {
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out, 1, vocab,
            );
        });
        metal::fused_ops::TEST_BYPASS_METAL_FUSED_OPS.store(false, Ordering::Relaxed);
        let ms_new = time_ms(&dev, 25, || {
            sampling::argmax_f32_batch_with_scratch(
                &dev, &g_logits, &g_s1v, &g_s1i, &g_out, 1, vocab,
            );
        });
        println!(
            "LM Head Argmax vocab={vocab} | legacy scalar: {ms_leg:.4} ms | metal float4: {ms_new:.4} ms | speedup: {:.2}x",
            ms_leg / ms_new
        );
    }
}

#[test]
#[ignore = "live Apple Silicon Iter-2 cmma8 hd=128/256/512 KV prefill + fused MLP + RQ 64x64 A/B; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_iter2_prefill_and_fused_mlp_ab() {
    use dubu_core::core::KvDType;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..4 {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            dev.sync().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Iter-2 KV cmma8 Prefill (hd=128/256/512) + Fused MLP + RQ 64x64 A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Ramp GPU DVFS clock out of idle P-state.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0x3C00_3C00u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. cmma8 Rotated KV Prefill (B=128) across hd=128, hd=256 (Gemma 4 SWA), hd=512 (Gemma 4 Global).
    if dev.supports_cmma8_f16_f32 {
        let batch = 128usize;
        let bs = 16usize;
        let g_bt = dev.create_u32(&(0..(batch / bs) as u32).collect::<Vec<_>>());
        for &(label, hd, nh, nkv) in &[
            ("hd128_gqa4", 128usize, 32usize, 8usize),
            ("gemma4_swa_hd256", 256, 32, 16),
            ("gemma4_glb_hd512", 512, 32, 4),
        ] {
            let scale = 1.0f32 / (hd as f32).sqrt();
            let g_q = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
            let g_out = dev.empty_f32(batch * nh * hd);
            let g_po = dev.empty_f32(batch * nh * hd);
            let g_pm = dev.empty_f32(batch * nh * 2);

            for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
                let ks = dtype.min_words_per_head(hd);
                let vs = dtype.v_min_words_per_head(hd);
                let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; batch * nkv * ks]);
                let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; batch * nkv * vs]);

                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
                let ms_leg = time_ms(&dev, 6, || match v_bits {
                    4 => quant::flash_attention_kv_q4h_ex(
                        &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd,
                        bs, ks, scale, 0, None,
                    ),
                    3 => quant::flash_attention_kv_k4v3h_ex(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_out,
                        Some(&g_po),
                        Some(&g_pm),
                        batch,
                        0,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        0,
                    ),
                    _ => quant::flash_attention_kv_k4v2h_ex(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_out,
                        Some(&g_po),
                        Some(&g_pm),
                        batch,
                        0,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        0,
                    ),
                });
                metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
                let ms_cmma = time_ms(&dev, 6, || {
                    assert!(metal::try_flash_attention_kv_rot_metal_prefill(
                        &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, batch, 0, nh, nkv, hd, bs, ks, vs,
                        scale, 0, None, v_bits,
                    ));
                });
                println!(
                    "KV Prefill B={batch} {label:<18} {:<4} | legacy scalar: {ms_leg:.3} ms | metal cmma8: {ms_cmma:.3} ms | speedup: {:.2}x",
                    dtype.name(),
                    ms_leg / ms_cmma
                );
            }
        }
    }

    // 2. Fused single-launch gate + up + SwiGLU/GeGLU vs unfused 3/5-launch decode GEMV.
    for &(rows, cols) in &[(14336usize, 4096usize), (12288, 6144)] {
        let rq = rows.div_ceil(4);
        let bpr = cols / 32;
        let blocks = rows * bpr;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout_g = dev.empty_f32(rows);
        let gout_u = dev.empty_f32(rows);
        let gout_f = dev.empty_f32(rows);

        // DQ4 (U_PROG24)
        let ghi = dev.create_u32(&vec![0x5A5Au32; blocks * 2]);
        let glo = dev.create_u32(&vec![0x3C3Cu32; blocks * 2]);
        let gsc4 = dev.create_u32(&vec![0x3C00_3C00u32; blocks]);
        let uhi = dev.create_u32(&vec![0x5A5Au32; blocks * 2]);
        let ulo = dev.create_u32(&vec![0x3C3Cu32; blocks * 2]);
        let usc4 = dev.create_u32(&vec![0x3C00_3C00u32; blocks]);
        let bytes4 = (2 * blocks * 20) as f64;
        let ms_unfused4 = time_ms(&dev, 10, || {
            quant::gemv_uprog24_full(&dev, &ghi, &glo, &gsc4, &gx, &gout_g, rows, cols);
            quant::gemv_uprog24_full(&dev, &uhi, &ulo, &usc4, &gx, &gout_u, rows, cols);
            crate::kernels::activation::fused_swiglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused4 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog24_gate_up_act_metal(
                &dev,
                &ghi,
                &glo,
                &gsc4,
                &uhi,
                &ulo,
                &usc4,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Fused MLP DQ4  [{rows}x{cols}] | unfused 3-launch: {ms_unfused4:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused4:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes4 / (ms_unfused4 * 1e6),
            bytes4 / (ms_fused4 * 1e6),
            ms_unfused4 / ms_fused4
        );

        // DQ3X (U_SPQ3_LDLQ) — use realistic normal UE5M3 scale 0xA0 (0.0625), not 0x3C (2^-17 subnormal).
        let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let usc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
        let ub1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let ub2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let uol = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);
        let bytes3x = (2 * (rq * bpr * 13 + rows * 16) * 4) as f64;
        let ms_unfused3x = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &gol, &gx, &gout_g, rows, cols);
            quant::gemv_uspq3_ldlq(&dev, &ub2, &ub1, &usc, &uol, &gx, &gout_u, rows, cols);
            crate::kernels::activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused3x = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uspq3_gate_up_act_metal(
                &dev,
                &gb2,
                &gb1,
                &gsc,
                &gol,
                &ub2,
                &ub1,
                &usc,
                &uol,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        println!(
            "Fused MLP DQ3X [{rows}x{cols}] | unfused 3-launch: {ms_unfused3x:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused3x:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes3x / (ms_unfused3x * 1e6),
            bytes3x / (ms_fused3x * 1e6),
            ms_unfused3x / ms_fused3x
        );

        // DQ5 (U_PROG45) & DQ6 (U_PROG46)
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let ub4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let bytes5 = (2 * rq * bpr * 21 * 4) as f64;
        let ms_unfused5 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout_g, rows, cols, false);
            quant::gemv_uprog45(&dev, &ub4, &ub1, &usc, &gx, &gout_u, rows, cols, false);
            crate::kernels::activation::fused_geglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused5 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog45_gate_up_act_metal(
                &dev,
                &gb4,
                &gb1,
                &gsc,
                &ub4,
                &ub1,
                &usc,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::GeGlu,
            ));
        });
        println!(
            "Fused MLP DQ5  [{rows}x{cols}] | unfused 3-launch: {ms_unfused5:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused5:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes5 / (ms_unfused5 * 1e6),
            bytes5 / (ms_fused5 * 1e6),
            ms_unfused5 / ms_fused5
        );

        let bytes6 = (2 * rq * bpr * 25 * 4) as f64;
        let ms_unfused6 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout_g, rows, cols, 6);
            quant::gemv_uprog46(&dev, &ub4, &ub2, &usc, &gx, &gout_u, rows, cols, 6);
            crate::kernels::activation::fused_swiglu(&dev, &gout_g, &gout_u, &gout_f, rows);
        });
        let ms_fused6 = time_ms(&dev, 10, || {
            assert!(metal::try_gemv_uprog46_gate_up_act_metal(
                &dev,
                &gb4,
                &gb2,
                &gsc,
                &ub4,
                &ub2,
                &usc,
                &gx,
                &gout_f,
                rows,
                cols,
                metal::MetalMlpAct::SwiGlu,
            ));
        });
        println!(
            "Fused MLP DQ6  [{rows}x{cols}] | unfused 3-launch: {ms_unfused6:.3} ms ({:.1} GB/s) | fused 1-launch: {ms_fused6:.3} ms ({:.1} GB/s) | speedup: {:.2}x",
            bytes6 / (ms_unfused6 * 1e6),
            bytes6 / (ms_fused6 * 1e6),
            ms_unfused6 / ms_fused6
        );
    }

    // 3. Row-Quad cmma8 64x64x64 BK=64 vs 64x32 4sg BK=64 prefill GEMM at B=128.
    if dev.supports_cmma8_f16_f32 {
        for &(rows, cols) in &[(4096usize, 4096usize), (14336, 4096)] {
            let batch = 128usize;
            let rq = rows / 4;
            let bpr = cols / 32;
            let gxb = dev.create_f32(&vec![0.05f32; batch * cols]);
            let goutb = dev.empty_f32(batch * rows);
            // Realistic normal UE5M3 scale 0xA0 (0.0625) so FP16 cmma8 tiles stay normal (not denormal).
            let gsc = dev.create_u32(&vec![0xA0A0_A0A0u32; rq * bpr]);
            let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
            let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
            let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
            let flops = 2.0 * (batch as f64) * (rows as f64) * (cols as f64);

            for (name, fmt_id) in [("DQ3", 1u32), ("DQ5", 3u32), ("DQ6", 4u32)] {
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(true, Ordering::Relaxed);
                let ms_32 = time_ms(&dev, 6, || match fmt_id {
                    1 => quant::gemm_u3_sliced(
                        &dev, &gb2, &gb1, &gsc, &gxb, &goutb, batch, rows, cols,
                    ),
                    3 => {
                        quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                    _ => {
                        quant::gemm_uprog46(&dev, &gb4, &gb2, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                });
                metal::cmma8_prefill::TEST_BYPASS_RQ_64X64.store(false, Ordering::Relaxed);
                let ms_64 = time_ms(&dev, 6, || match fmt_id {
                    1 => quant::gemm_u3_sliced(
                        &dev, &gb2, &gb1, &gsc, &gxb, &goutb, batch, rows, cols,
                    ),
                    3 => {
                        quant::gemm_uprog45(&dev, &gb4, &gb1, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                    _ => {
                        quant::gemm_uprog46(&dev, &gb4, &gb2, &gsc, &gxb, &goutb, batch, rows, cols)
                    }
                });
                println!(
                    "RQ Prefill {name} [{rows}x{cols}] B={batch} | 64x32_4sg_bk64: {ms_32:.3} ms ({:.2} TFLOPS) | 64x64_8sg_bk64: {ms_64:.3} ms ({:.2} TFLOPS) | speedup: {:.2}x",
                    flops / (ms_32 * 1e9),
                    flops / (ms_64 * 1e9),
                    ms_32 / ms_64,
                );
            }
        }
    }
}

#[test]
#[ignore = "live Apple Silicon Metal DQ + rotated KV A/B microbenchmark; run with --ignored --nocapture --test-threads=1"]
fn bench_metal_dq_and_kv_kernels_ab() {
    use dubu_core::core::KvDType;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    let Ok(dev) = Device::init(BackendPreference::Auto) else {
        return;
    };
    if dev.profile.backend_name != "metal-native" || dev.profile.plane_dim != 32 {
        return;
    }

    fn time_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..4 {
            f();
        }
        dev.sync().unwrap();
        let mut samples = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            for _ in 0..iters {
                f();
            }
            dev.sync().unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64));
        }
        samples.sort_by(|a, b| a.total_cmp(b));
        samples[samples.len() / 2]
    }

    println!(
        "\n=== Apple Silicon Metal DQ3/DQ3X/DQ5/DQ6 + Rotated KV A/B ({}, {:.1} GB/s peak) ===",
        dev.profile.name, dev.profile.estimated_bandwidth_gbs
    );

    // Ramp Apple Silicon GPU DVFS clock out of idle P-state before timing the first shape.
    {
        let w_x = dev.create_f32(&vec![0.05f32; 4096]);
        let w_o = dev.empty_f32(4096);
        let w_hi = dev.create_u32(&vec![0x5A5Au32; 4096 * (4096 / 32) * 2]);
        let w_lo = dev.create_u32(&vec![0x3C3Cu32; 4096 * (4096 / 32) * 2]);
        let w_sc = dev.create_u32(&vec![0x3C00_3C00u32; 4096 * (4096 / 32)]);
        for _ in 0..32 {
            let _ = metal::try_gemv_uprog24_metal_u4_f4(
                &dev, &w_hi, &w_lo, &w_sc, &w_x, &w_o, 4096, 4096,
            );
        }
        dev.sync().unwrap();
    }

    // 1. DQ3, DQ3X (fused vs 2-launch), DQ5, DQ6 GEMV A/B across realistic LLM shapes (legacy vs rpp4 vs rpp2).
    for &(rows, cols) in &[(4096usize, 4096usize), (14336, 4096), (12288, 6144)] {
        let rq = rows.div_ceil(4);
        let bpr = cols / 32;
        let gx = dev.create_f32(&vec![0.05f32; cols]);
        let gout = dev.empty_f32(rows);
        let gsc = dev.create_u32(&vec![0x3C3C_3C3Cu32; rq * bpr]);
        let gb1 = dev.create_u32(&vec![0xAAAA_5555u32; rq * bpr * 4]);
        let gb2 = dev.create_u32(&vec![0x3333_CCCCu32; rq * bpr * 8]);
        let gb4 = dev.create_u32(&vec![0x1234_5678u32; rq * bpr * 16]);
        let goutl = dev.create_u32(&vec![0x3F80_0001u32; rows * 16]);

        // DQ3X: legacy 2-launch vs metal fused rpp4 vs metal fused rpp2
        let bytes_dq3x = ((rq * bpr * (8 + 4 + 1) + rows * 16) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq3x_leg = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq3x_r4 = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq3x_r2 = time_ms(&dev, 10, || {
            quant::gemv_uspq3_ldlq(&dev, &gb2, &gb1, &gsc, &goutl, &gx, &gout, rows, cols);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ3X [{rows}x{cols}] | legacy 2-launch: {ms_dq3x_leg:.3} ms ({:.1} GB/s) | fused rpp4: {ms_dq3x_r4:.3} ms ({:.1} GB/s, {:.2}x) | fused rpp2: {ms_dq3x_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq3x / (ms_dq3x_leg * 1e6),
            bytes_dq3x / (ms_dq3x_r4 * 1e6),
            ms_dq3x_leg / ms_dq3x_r4,
            bytes_dq3x / (ms_dq3x_r2 * 1e6),
            ms_dq3x_leg / ms_dq3x_r2,
        );

        // DQ5 (U_PROG45)
        let bytes_dq5 = (rq * bpr * (16 + 4 + 1) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq5_leg = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq5_r4 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq5_r2 = time_ms(&dev, 10, || {
            quant::gemv_uprog45(&dev, &gb4, &gb1, &gsc, &gx, &gout, rows, cols, false);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ5  [{rows}x{cols}] | legacy rowpair:  {ms_dq5_leg:.3} ms ({:.1} GB/s) | vec4 rpp4:  {ms_dq5_r4:.3} ms ({:.1} GB/s, {:.2}x) | vec4 rpp2:  {ms_dq5_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq5 / (ms_dq5_leg * 1e6),
            bytes_dq5 / (ms_dq5_r4 * 1e6),
            ms_dq5_leg / ms_dq5_r4,
            bytes_dq5 / (ms_dq5_r2 * 1e6),
            ms_dq5_leg / ms_dq5_r2,
        );

        // DQ6 (U_PROG46)
        let bytes_dq6 = (rq * bpr * (16 + 8 + 1) * 4) as f64;
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(true, Ordering::Relaxed);
        let ms_dq6_leg = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_BYPASS_DQ_GEMV.store(false, Ordering::Relaxed);
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(4, Ordering::Relaxed);
        let ms_dq6_r4 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(2, Ordering::Relaxed);
        let ms_dq6_r2 = time_ms(&dev, 10, || {
            quant::gemv_uprog46(&dev, &gb4, &gb2, &gsc, &gx, &gout, rows, cols, 6);
        });
        metal::gemv::TEST_DQ_GEMV_RPP_OVERRIDE.store(0, Ordering::Relaxed);
        println!(
            "DQ6  [{rows}x{cols}] | legacy rowpair:  {ms_dq6_leg:.3} ms ({:.1} GB/s) | vec4 rpp4:  {ms_dq6_r4:.3} ms ({:.1} GB/s, {:.2}x) | vec4 rpp2:  {ms_dq6_r2:.3} ms ({:.1} GB/s, {:.2}x)",
            bytes_dq6 / (ms_dq6_leg * 1e6),
            bytes_dq6 / (ms_dq6_r4 * 1e6),
            ms_dq6_leg / ms_dq6_r4,
            bytes_dq6 / (ms_dq6_r2 * 1e6),
            ms_dq6_leg / ms_dq6_r2,
        );
    }

    // 2. Rotated KV Decode Attention (ctx=2048, n_splits=16) across Llama/Qwen (hd=128) & Gemma 4 31B (hd=256/512).
    let ctx = 2048usize;
    let bs = 16usize;
    let n_blk = ctx / bs;
    let g_bt = dev.create_u32(&(0..n_blk as u32).collect::<Vec<_>>());
    let n_splits = 16usize;

    for &(label, hd, nh, nkv) in &[
        ("hd128_gqa4", 128usize, 32usize, 8usize),
        ("gemma4_swa_hd256_gqa2", 256, 32, 16),
        ("gemma4_glb_hd512_gqa8", 512, 32, 4),
    ] {
        let scale = 1.0f32 / (hd as f32).sqrt();
        let g_q = dev.create_f32(&vec![0.05f32; nh * hd]);
        let g_out = dev.empty_f32(nh * hd);
        let g_po = dev.empty_f32(nh * n_splits * hd);
        let g_pm = dev.empty_f32(nh * n_splits * 2);

        for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
            let ks = dtype.min_words_per_head(hd);
            let vs = dtype.v_min_words_per_head(hd);
            let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; ctx * nkv * ks]);
            let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; ctx * nkv * vs]);
            let kv_bytes = (ctx * nkv * (ks + vs) * 4) as f64;

            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
            let ms_leg = time_ms(&dev, 12, || match v_bits {
                4 => quant::flash_attention_kv_q4h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    scale,
                    n_splits,
                ),
                3 => quant::flash_attention_kv_k4v3h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
                _ => quant::flash_attention_kv_k4v2h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
            });
            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
            let ms_new = time_ms(&dev, 12, || match v_bits {
                4 => quant::flash_attention_kv_q4h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    scale,
                    n_splits,
                ),
                3 => quant::flash_attention_kv_k4v3h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
                _ => quant::flash_attention_kv_k4v2h_split(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_po,
                    &g_pm,
                    &g_out,
                    1,
                    ctx - 1,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    n_splits,
                ),
            });
            let mut extra = String::new();
            if hd == 512 {
                metal::kv_attn::TEST_KV_GQA_OVERRIDE.store(2, Ordering::Relaxed);
                let ms_g2 = time_ms(&dev, 12, || match v_bits {
                    4 => quant::flash_attention_kv_q4h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        scale,
                        n_splits,
                    ),
                    3 => quant::flash_attention_kv_k4v3h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        n_splits,
                    ),
                    _ => quant::flash_attention_kv_k4v2h_split(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_k,
                        &g_v,
                        &g_po,
                        &g_pm,
                        &g_out,
                        1,
                        ctx - 1,
                        nh,
                        nkv,
                        hd,
                        bs,
                        ks,
                        vs,
                        scale,
                        n_splits,
                    ),
                });
                metal::kv_attn::TEST_KV_GQA_OVERRIDE.store(0, Ordering::Relaxed);
                extra = format!(
                    " | gqa2: {ms_g2:.3} ms ({:.1} GB/s, {:.2}x)",
                    kv_bytes / (ms_g2 * 1e6),
                    ms_leg / ms_g2
                );
            }
            println!(
                "KV Decode {label:<22} {:<4} ctx={ctx} | legacy: {ms_leg:.3} ms ({:.1} GB/s) | metal_gqa: {ms_new:.3} ms ({:.1} GB/s) | speedup: {:.2}x{extra}",
                dtype.name(),
                kv_bytes / (ms_leg * 1e6),
                kv_bytes / (ms_new * 1e6),
                ms_leg / ms_new
            );
        }
    }

    // 3. Rotated KV Prefill Attention (batch=128, hd=128, nh=32, nkv=8): cmma8 vs scalar fallback!
    if dev.supports_cmma8_f16_f32 {
        let batch = 128usize;
        let hd = 128usize;
        let nh = 32usize;
        let nkv = 8usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let g_q = dev.create_f32(&vec![0.05f32; batch * nh * hd]);
        let g_out = dev.empty_f32(batch * nh * hd);
        let g_po = dev.empty_f32(batch * nh * hd);
        let g_pm = dev.empty_f32(batch * nh * 2);

        for (dtype, v_bits) in [(KvDType::Q4, 4u32), (KvDType::K4V3, 3), (KvDType::K4V2, 2)] {
            let ks = dtype.min_words_per_head(hd);
            let vs = dtype.v_min_words_per_head(hd);
            let g_k = dev.create_u32(&vec![0x3C3C_3C3Cu32; batch * nkv * ks]);
            let g_v = dev.create_u32(&vec![0x5A5A_5A5Au32; batch * nkv * vs]);

            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(true, Ordering::Relaxed);
            let ms_leg = time_ms(&dev, 8, || match v_bits {
                4 => quant::flash_attention_kv_q4h_ex(
                    &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd, bs,
                    ks, scale, 0, None,
                ),
                3 => quant::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
                _ => quant::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
            });
            metal::kv_attn::TEST_BYPASS_KV_ATTN.store(false, Ordering::Relaxed);
            let ms_cmma = time_ms(&dev, 8, || match v_bits {
                4 => quant::flash_attention_kv_q4h_ex(
                    &dev, &g_q, &g_bt, &g_k, &g_v, &g_out, None, None, batch, 0, nh, nkv, hd, bs,
                    ks, scale, 0, None,
                ),
                3 => quant::flash_attention_kv_k4v3h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
                _ => quant::flash_attention_kv_k4v2h_ex(
                    &dev,
                    &g_q,
                    &g_bt,
                    &g_k,
                    &g_v,
                    &g_out,
                    Some(&g_po),
                    Some(&g_pm),
                    batch,
                    0,
                    nh,
                    nkv,
                    hd,
                    bs,
                    ks,
                    vs,
                    scale,
                    0,
                ),
            });
            println!(
                "KV Prefill B={batch} hd=128 {:<4} | legacy scalar: {ms_leg:.3} ms | metal cmma8: {ms_cmma:.3} ms | speedup: {:.2}x",
                dtype.name(),
                ms_leg / ms_cmma
            );
        }
    }
}
