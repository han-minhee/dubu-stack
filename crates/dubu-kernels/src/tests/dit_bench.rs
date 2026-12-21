use std::time::Instant;

use super::common::*;
use crate::{UmaDevice, attention, gemm, uma_quant_kernels};

fn bench_ms(dev: &UmaDevice, warmup: usize, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..warmup {
        f();
    }
    dev.sync().expect("warmup sync failed");

    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        dev.sync().expect("iter sync failed");
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[samples.len() / 2]
}

fn fill_f32(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i as f32) * 0.013 + seed).sin()) * 0.25)
        .collect()
}

fn fill_q8_scales(len_u32: usize) -> Vec<u32> {
    let h = half::f16::from_f32(0.015).to_bits() as u32;
    let packed = h | (h << 16);
    vec![packed; len_u32]
}

fn fill_bf16_u32(len_u32: usize) -> Vec<u32> {
    let b = half::bf16::from_f32(0.0125).to_bits() as u32;
    let packed = b | (b << 16);
    vec![packed; len_u32]
}

fn fill_f16_u32(len_u32: usize) -> Vec<u32> {
    let h = half::f16::from_f32(0.0125).to_bits() as u32;
    let packed = h | (h << 16);
    vec![packed; len_u32]
}

fn report_gemm(name: &str, m: usize, k: usize, n: usize, ms: f64) {
    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    let tf = flops / (ms * 1e9);
    println!(
        "[DIT_BENCH] {name:<36} M={m:<5} K={k:<5} N={n:<5} median={ms:7.3} ms  {tf:6.2} TFLOPS"
    );
}

fn report_attn(name: &str, m: usize, h: usize, hkv: usize, d: usize, ms: f64) {
    let flops = 4.0 * (m as f64) * (m as f64) * (h as f64) * (d as f64);
    let tf = flops / (ms * 1e9);
    println!(
        "[DIT_BENCH] {name:<36} M={m:<5} H={h}/{hkv:<2} D={d:<3} median={ms:7.3} ms  {tf:6.2} TFLOPS"
    );
}

#[test]
#[ignore = "GPU throughput microbenchmark; run explicitly with --ignored --nocapture"]
fn gpu_dit_kernel_bench() {
    let dev = test_device();
    println!(
        "[DIT_BENCH] device: plane_dim={} max_shared_mem={} wmma_f16_f32={}",
        dev.profile.plane_dim, dev.profile.max_shared_mem_bytes, dev.supports_cmma_f16_f32
    );

    let warmup = 2usize;
    let iters = 5usize;

    // -------------------------------------------------------------------------
    // 1. Flux 3 (M=4352): K=3072, N=9216 and K=9216, N=3072
    // -------------------------------------------------------------------------
    for (label, m, k, n) in [
        ("flux3_mlp_in", 4352usize, 3072usize, 9216usize),
        ("flux3_mlp_out", 4352usize, 9216usize, 3072usize),
    ] {
        let gx = dev.create_f32(&fill_f32(m * k, 0.1));
        let gout = dev.empty_f32(m * n);

        // Q8_0 SoA
        let q8_qs_len = n * (k / 4);
        let q8_sc_len = n * (k / 64);
        let g_q8_qs = dev.create_u32(&vec![0x0102_0304u32; q8_qs_len]);
        let g_q8_sc = dev.create_u32(&fill_q8_scales(q8_sc_len));
        let ms = bench_ms(&dev, warmup, iters, || {
            gemm::gemm_q8_0_soa(&dev, &g_q8_qs, &g_q8_sc, &gx, &gout, m, n, k, k / 64);
        });
        report_gemm(&format!("{label}_q8_0_soa"), m, k, n, ms);

        // Fused Q8_0 gate+up+SwiGLU (only for mlp_in where N=9216)
        if label == "flux3_mlp_in" {
            let ms = bench_ms(&dev, warmup, iters, || {
                let ok = gemm::gemm_q8_0_gate_up_swiglu_wmma(
                    &dev,
                    &g_q8_qs,
                    &g_q8_sc,
                    &g_q8_qs,
                    &g_q8_sc,
                    &gx,
                    &gout,
                    m,
                    n,
                    k,
                    k / 4,
                    k / 64,
                    false,
                );
                assert!(ok, "gemm_q8_0_gate_up_swiglu_wmma returned false");
            });
            // Counts both gate and up GEMMs (2 * 2 * M * K * N)
            report_gemm(&format!("{label}_q8_0_gateup"), m, k, n * 2, ms);
        }

        // U8H (same byte footprint as Q8_0)
        let g_u8_sc = dev.create_u32(&vec![0x5050_5050u32; n * (k / 128)]);
        let ms = bench_ms(&dev, warmup, iters, || {
            uma_quant_kernels::gemm_u8_h(&dev, &g_q8_qs, &g_u8_sc, &gx, &gout, m, n, k);
        });
        report_gemm(&format!("{label}_u8_h"), m, k, n, ms);

        // UProg24 / UProg46
        let b4_len = n * (k / 8);
        let b2_len = n * (k / 16);
        let g_b4 = dev.create_u32(&vec![0x3535_3535u32; b4_len]);
        let g_b2 = dev.create_u32(&vec![0x1111_1111u32; b2_len]);
        let g_sc_up = dev.create_u32(&vec![0x5050_5050u32; n * (k / 128)]);
        let ms = bench_ms(&dev, warmup, iters, || {
            uma_quant_kernels::gemm_uprog24_full(&dev, &g_b2, &g_b2, &g_sc_up, &gx, &gout, m, n, k);
        });
        report_gemm(&format!("{label}_uprog24"), m, k, n, ms);

        let ms = bench_ms(&dev, warmup, iters, || {
            uma_quant_kernels::gemm_uprog46(&dev, &g_b4, &g_b2, &g_sc_up, &gx, &gout, m, n, k);
        });
        report_gemm(&format!("{label}_uprog46"), m, k, n, ms);
    }

    // -------------------------------------------------------------------------
    // 2. Krea 2 (M=4352, K=6144, N=16384): BF16 vs F16 WMMA
    // -------------------------------------------------------------------------
    {
        let (m, k, n) = (4352usize, 6144usize, 16384usize);
        let gx = dev.create_f32(&fill_f32(m * k, 0.2));
        let gout = dev.empty_f32(m * n);
        let g_bf16 = dev.create_u32(&fill_bf16_u32(n * (k / 2)));
        let ms = bench_ms(&dev, 1, 3, || {
            gemm::gemm_bf16_packed(&dev, &g_bf16, &gx, &gout, m, n, k);
        });
        report_gemm("krea2_ff_bf16_packed", m, k, n, ms);
        drop(g_bf16);

        let g_f16 = dev.create_u32(&fill_f16_u32(n * (k / 2)));
        let ms = bench_ms(&dev, warmup, iters, || {
            gemm::gemm_f16_packed(&dev, &g_f16, &gx, &gout, m, n, k);
        });
        report_gemm("krea2_ff_f16_packed", m, k, n, ms);
    }

    // -------------------------------------------------------------------------
    // 3. LTX-2.5 (M=4992, K=4096, N=16384): Q4_K SoA & Q6_K SoA
    // -------------------------------------------------------------------------
    {
        let (m, k, n) = (4992usize, 4096usize, 16384usize);
        let gx = dev.create_f32(&fill_f32(m * k, 0.3));
        let gout = dev.empty_f32(m * n);
        let n_sb = k / 256;

        let g_q4k_qs = dev.create_u32(&vec![0x3333_5555u32; n * n_sb * 32]);
        let g_q4k_sm = dev.create_u32(&fill_q8_scales(n * n_sb * 8));
        let ms = bench_ms(&dev, warmup, iters, || {
            gemm::gemm_q4k_soa(&dev, &g_q4k_qs, &g_q4k_sm, &gx, &gout, m, n, k);
        });
        report_gemm("ltx25_ff_q4k_soa", m, k, n, ms);
        drop(g_q4k_qs);
        drop(g_q4k_sm);

        // Raw GGML Q4_K (144 B = 36 u32 per 256-elem super-block) using 281b9e1 128x128x32 WMMA
        let g_q4k_raw = dev.create_u32(&vec![0x3333_5555u32; n * n_sb * 36]);
        let ms = bench_ms(&dev, warmup, iters, || {
            gemm::gemm_q4k_direct(&dev, &g_q4k_raw, &gx, &gout, m, n, k);
        });
        report_gemm("ltx25_ff_q4k_direct_wmma128", m, k, n, ms);
        drop(g_q4k_raw);

        let g_q6k_ql = dev.create_u32(&vec![0x3333_5555u32; n * n_sb * 32]);
        let g_q6k_qh = dev.create_u32(&vec![0x1111_2222u32; n * n_sb * 16]);
        let g_q6k_sc = dev.create_u32(&fill_q8_scales(n * n_sb * 8));
        let ms = bench_ms(&dev, warmup, iters, || {
            gemm::gemm_q6k_soa(&dev, &g_q6k_ql, &g_q6k_qh, &g_q6k_sc, &gx, &gout, m, n, k);
        });
        report_gemm("ltx25_ff_q6k_soa", m, k, n, ms);
    }

    // -------------------------------------------------------------------------
    // 4. Bidirectional FlashAttention-2 (Flux 3, Krea 2, LTX-2.5)
    // -------------------------------------------------------------------------
    for (label, m, h, hkv, d) in [
        ("flux3_bidir_attn", 4352usize, 24usize, 24usize, 128usize),
        ("krea2_bidir_attn", 4352usize, 48usize, 12usize, 128usize),
        ("ltx25_bidir_attn_4k", 4992usize, 32usize, 32usize, 128usize),
    ] {
        let scale = 1.0f32 / (d as f32).sqrt();
        let gq = dev.create_f32(&fill_f32(m * h * d, 0.4));
        let gk = dev.create_f32(&fill_f32(m * hkv * d, 0.5));
        let gv = dev.create_f32(&fill_f32(m * hkv * d, 0.6));
        let gout = dev.empty_f32(m * h * d);
        let ms = bench_ms(&dev, warmup, iters, || {
            attention::bidirectional_flash_attention(
                &dev, &gq, &gk, &gv, &gout, m, m, h, hkv, d, scale,
            );
        });
        report_attn(label, m, h, hkv, d, ms);
    }
}
