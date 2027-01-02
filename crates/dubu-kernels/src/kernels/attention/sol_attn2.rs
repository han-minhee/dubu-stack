//! Sol-Attn2 bidirectional attention entrypoint (NVlabs/Sana, arXiv:2612.45446v1).
//!
//! Dispatches to the native Wave32 WMMA HIPRTC Sol-Attn2 kernel on supported AMD RDNA
//! (`gfx11*`/`gfx120*`) targets and falls back cleanly to dense
//! [`super::bidirectional_flash_attention`] otherwise.

use crate::kernels::backend::{Device, GpuBuffer};

/// Default key/value block size for Sol-Attn2 pooling and exact-vs-approx routing.
pub const SOL_ATTN2_DEFAULT_BLOCK_K: usize = 64;

/// Runs Sol-Attn2 bidirectional attention over packed `[seq, heads, head_dim]` `f32` buffers.
///
/// Uses a native Wave32 WMMA HIPRTC two-stage kernel (GPU `K_bar`/`V_bar` pooling plus
/// single-pass on-chip Welford cutoff `tau_i = mu_i + beta * sigma_i` online softmax) when
/// available, or falls back to dense [`super::bidirectional_flash_attention`].
///
/// Returns `true` when the native HIPRTC Sol-Attn2 kernel executed.
#[allow(clippy::too_many_arguments)]
pub fn sol_attn2_bidirectional_attention(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    seq: usize,
    heads: usize,
    head_dim: usize,
    beta: f32,
    block_k: usize,
) -> bool {
    let blk = if block_k == 0 {
        SOL_ATTN2_DEFAULT_BLOCK_K
    } else {
        block_k
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if crate::kernels::hiprtc::try_sol_attn2_bidirectional_attention(
        dev, q, k, v, out, seq, heads, head_dim, beta, blk, None,
    ) {
        return true;
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    let _ = (beta, blk);

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    super::bidirectional_flash_attention(
        dev, q, k, v, out, seq, seq, heads, heads, head_dim, scale,
    );
    false
}

/// Validates Sol-Attn2 HIPRTC shape constraints (matching `18_sol_attn2_wmma.hip`).
#[inline]
pub const fn sol_attn2_shape_supported(
    seq: usize,
    heads: usize,
    head_dim: usize,
    block_k: usize,
) -> bool {
    seq >= 16
        && heads > 0
        && (head_dim == 64 || head_dim == 128)
        && block_k > 0
        && block_k.is_multiple_of(16)
        && seq >= block_k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_validation_accepts_wave32_wmma_shapes() {
        assert!(sol_attn2_shape_supported(1280, 24, 128, 64));
        assert!(sol_attn2_shape_supported(4096, 24, 64, 64));
        assert!(sol_attn2_shape_supported(64, 1, 128, 32));
        assert!(!sol_attn2_shape_supported(32, 24, 128, 64));
        assert!(!sol_attn2_shape_supported(128, 24, 96, 64));
        assert!(!sol_attn2_shape_supported(128, 24, 128, 40));
        assert!(!sol_attn2_shape_supported(128, 24, 128, 0));
        assert!(!sol_attn2_shape_supported(128, 0, 128, 64));
    }

    #[test]
    #[cfg(all(feature = "hip", target_os = "linux"))]
    #[ignore = "live gpu01 HIP benchmark; run with --ignored --nocapture --test-threads=1"]
    fn gpu_sol_attn2_vs_dense_benchmark() {
        use crate::kernels::backend::BackendPreference;
        use std::time::Instant;

        let dev = Device::init(BackendPreference::Hip).expect("HIP device init failed");
        let heads = 24usize;
        let head_dim = 128usize;
        let block_k = SOL_ATTN2_DEFAULT_BLOCK_K;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let bench_ms = |warmup: usize, iters: usize, run: &dyn Fn()| -> f64 {
            for _ in 0..warmup {
                run();
            }
            dev.sync().expect("warmup sync failed");
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = Instant::now();
                run();
                dev.sync().expect("iter sync failed");
                samples.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            samples[samples.len() / 2]
        };

        for seq in [1280usize, 4096, 8192, 16384] {
            let n = seq * heads * head_dim;
            let q: Vec<f32> = (0..n)
                .map(|i| (((i * 17 + 3) % 251) as f32 / 251.0 - 0.5) * 1.4)
                .collect();
            let k: Vec<f32> = (0..n)
                .map(|i| (((i * 31 + 7) % 257) as f32 / 257.0 - 0.5) * 1.4)
                .collect();
            let v: Vec<f32> = (0..n)
                .map(|i| (((i * 13 + 11) % 241) as f32 / 241.0 - 0.5) * 1.4)
                .collect();

            let gq = dev.create_f32(&q);
            let gk = dev.create_f32(&k);
            let gv = dev.create_f32(&v);
            let g_dense = dev.empty_f32(n);
            let g_sol = dev.empty_f32(n);

            let dense_ms = bench_ms(2, 5, &|| {
                super::super::bidirectional_flash_attention(
                    &dev, &gq, &gk, &gv, &g_dense, seq, seq, heads, heads, head_dim, scale,
                );
            });
            let dense_ref = dev.read_f32(&g_dense).unwrap();
            let num_qb = seq.div_ceil(16) as u64;
            let num_kb = seq.div_ceil(block_k) as u64;
            let total_pairs = num_qb * num_kb * (heads as u64);

            for beta in [0.0f32, 0.5, 1.0] {
                let g_sel = dev.create_u32(&[0u32]);
                let ok = crate::kernels::hiprtc::try_sol_attn2_bidirectional_attention(
                    &dev,
                    &gq,
                    &gk,
                    &gv,
                    &g_sol,
                    seq,
                    heads,
                    head_dim,
                    beta,
                    block_k,
                    Some(&g_sel),
                );
                assert!(ok, "sol_attn2 rejected seq={seq} beta={beta}");
                dev.sync().unwrap();
                let selected = dev.read_u32(&g_sel).unwrap()[0] as u64;
                let sol_out = dev.read_f32(&g_sol).unwrap();
                assert!(sol_out.iter().all(|x| x.is_finite()));

                let sol_ms = bench_ms(2, 5, &|| {
                    assert!(sol_attn2_bidirectional_attention(
                        &dev, &gq, &gk, &gv, &g_sol, seq, heads, head_dim, beta, block_k,
                    ));
                });

                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                let mut mse = 0.0f64;
                let mut peak = 0.0f64;
                for (&a, &b) in dense_ref.iter().zip(sol_out.iter()) {
                    let af = a as f64;
                    let bf = b as f64;
                    dot += af * bf;
                    na += af * af;
                    nb += bf * bf;
                    let d = af - bf;
                    mse += d * d;
                    peak = peak.max(af.abs());
                }
                mse /= dense_ref.len() as f64;
                let cos = if na > 0.0 && nb > 0.0 {
                    dot / (na.sqrt() * nb.sqrt())
                } else {
                    1.0
                };
                let psnr = if mse > 0.0 {
                    20.0 * peak.max(1e-6).log10() - 10.0 * mse.log10()
                } else {
                    f64::INFINITY
                };
                let sparsity_pct = 100.0 * (1.0 - (selected as f64) / (total_pairs.max(1) as f64));
                println!(
                    "{{\"seq\":{seq},\"heads\":{heads},\"head_dim\":{head_dim},\"beta\":{beta:.1},\"block_k\":{block_k},\"dense_ms\":{dense_ms:.3},\"sol_ms\":{sol_ms:.3},\"speedup\":{:.3},\"sparsity_pct\":{sparsity_pct:.2},\"cosine_sim\":{cos:.6},\"psnr_db\":{psnr:.2}}}",
                    dense_ms / sol_ms
                );
            }
        }
    }
}
