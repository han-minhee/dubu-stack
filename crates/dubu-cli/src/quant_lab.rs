use std::time::Instant;

use anyhow::Result;
use dubu_core::{
    dequantize_q4_k_row, dequantize_q8_0_row, quantize_q4_k_row, quantize_q8_0_row, repack_q4_k,
};
use dubu_kernels::{UmaDevice, attention, gemv, moe, uma_quant_kernels, uma_quant_v3_kernels};

fn gen_normal_vec(len: usize, seed: u64, std_dev: f32) -> Vec<f32> {
    let mut state = seed;
    let mut next_u01 = || -> f32 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (((z >> 40) as f32) + 0.5) / 16_777_216.0f32
    };
    let mut out = Vec::with_capacity(len);
    let mut i = 0;
    while i < len {
        let u1 = next_u01().clamp(1e-6, 1.0 - 1e-6);
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt() * std_dev;
        let theta = std::f32::consts::TAU * u2;
        out.push(r * theta.cos());
        if i + 1 < len {
            out.push(r * theta.sin());
        }
        i += 2;
    }
    out
}

fn bench_gpu_ms(dev: &UmaDevice, iters: usize, mut f: impl FnMut()) -> Result<f64> {
    // Untimed warmup passes trigger CubeCL JIT compilation and bring GPU clocks up
    // so cold P-states or JIT latency do not bias `warm_ms` into clamping `chunk = 1`.
    for _ in 0..4 {
        f();
    }
    dev.sync()?;
    let warm_t = Instant::now();
    f();
    dev.sync()?;
    let warm_ms = warm_t.elapsed().as_secs_f64() * 1000.0;
    // Chunk long-running dispatches under ~400 ms per submit so WDDM TDR does not poison wgpu.
    let chunk = ((400.0 / warm_ms.max(0.01)) as usize).clamp(1, iters.max(1));
    let t = Instant::now();
    for i in 0..iters {
        f();
        if (i + 1) % chunk == 0 || i + 1 == iters {
            dev.sync()?;
        }
    }
    Ok(t.elapsed().as_secs_f64() * 1000.0 / (iters as f64))
}

fn roundtrip_ggml_rows(
    w: &[f32],
    rows: usize,
    cols: usize,
    quant_row: fn(&[f32]) -> dubu_core::Result<Vec<u8>>,
    dequant_row: fn(&[u8], &mut [f32]) -> dubu_core::Result<()>,
) -> Result<Vec<f32>> {
    let mut rec = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let q = quant_row(&w[r * cols..(r + 1) * cols])?;
        dequant_row(&q, &mut rec[r * cols..(r + 1) * cols])?;
    }
    Ok(rec)
}

fn roundtrip_rows<Q>(
    w: &[f32],
    rows: usize,
    cols: usize,
    quantize: fn(&[f32], usize, usize) -> dubu_core::Result<Q>,
    dequant_row: fn(&Q, usize, &mut [f32]) -> dubu_core::Result<()>,
) -> Result<Vec<f32>> {
    let q = quantize(w, rows, cols)?;
    let mut rec = vec![0.0f32; rows * cols];
    for r in 0..rows {
        dequant_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
    }
    Ok(rec)
}

pub(crate) fn run_quant_lab(dev: &UmaDevice, iters: usize) -> Result<()> {
    let peak_bw = dev.profile.estimated_bandwidth_gbs;
    println!("=== UMA Quantization Research Lab (iters={iters}) ===");

    // Explicit GPU clock warmup (14336x4096)
    {
        let rows = 14336usize;
        let cols = 4096usize;
        let w = vec![0.01f32; rows * cols];
        let uq = dubu_core::quantize_uq4_bf(&w, rows, cols)?;
        let g_qs = dev.create_u32(&uq.qs);
        let g_sm = dev.create_u32(&uq.scales_mins);
        let g_x = dev.empty_f32(cols);
        let g_o = dev.empty_f32(rows);
        for _ in 0..20 {
            uma_quant_kernels::gemv_uq4_bf_rowquad(dev, &g_qs, &g_sm, &g_x, &g_o, rows, cols);
        }
        dev.sync()?;
    }

    // Part A: Quality Evaluation on [1024 x 4096] across 3 LLM distributions
    println!("\n--- Part A: Reconstruction & MatVec Quality ([1024 x 4096]) ---");
    {
        let rows = 1024usize;
        let cols = 4096usize;

        let w_gauss = gen_normal_vec(rows * cols, 0xA11CE, 0.02);
        let x_gauss = gen_normal_vec(cols, 0xB0B, 1.0);

        let mut w_llm = w_gauss.clone();
        for (idx, v) in w_llm.iter_mut().enumerate() {
            if idx % 67 == 13 {
                *v *= 12.0;
            }
        }
        let mut x_llm = x_gauss.clone();
        for (c, v) in x_llm.iter_mut().enumerate() {
            if c % 50 == 7 {
                *v *= 15.0;
            }
        }

        let mut w_ffn = w_gauss.clone();
        for r in 0..rows {
            for c in 0..cols {
                let ch_scale = 0.4 + 2.5 * ((c % 17 == 0) as u32 as f32);
                w_ffn[r * cols + c] *= ch_scale;
            }
        }
        let mut x_ffn = x_gauss.clone();
        for (c, v) in x_ffn.iter_mut().enumerate() {
            if c % 20 < 7 {
                *v *= 0.02;
            } else if c % 31 == 3 {
                *v *= 6.0;
            }
        }

        type QuantSuiteFn = fn(&[f32], usize, usize) -> Result<Vec<f32>>;
        let suites: &[(&str, f64, QuantSuiteFn)] = &[
            ("Q4_K (GGML)", 4.50, |w, r, c| {
                roundtrip_ggml_rows(w, r, c, quantize_q4_k_row, dequantize_q4_k_row)
            }),
            ("Q8_0 (GGML)", 8.50, |w, r, c| {
                roundtrip_ggml_rows(w, r, c, quantize_q8_0_row, dequantize_q8_0_row)
            }),
            ("UQ4_BF", 4.50, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_uq4_bf,
                    dubu_core::dequantize_uq4_bf_row,
                )
            }),
            ("UMX4_H (4/6)", 4.25, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_umx4_h,
                    dubu_core::dequantize_umx4_h_row,
                )
            }),
            ("U3_BP (Lloyd)", 3.25, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_u3_bp,
                    dubu_core::dequantize_u3_bp_row,
                )
            }),
            ("U3_TMAC", 3.25, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_u3_tmac,
                    dubu_core::dequantize_u3_tmac_row,
                )
            }),
            ("U4D_LAT (VQ)", 2.25, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_u4d_lat,
                    dubu_core::dequantize_u4d_lat_row,
                )
            }),
            ("U_PROG24_D", 2.25, |w, r, c| {
                roundtrip_rows(w, r, c, dubu_core::quantize_uprog24, |q, row, dst| {
                    dubu_core::dequantize_uprog24_row(q, row, dst, true)
                })
            }),
            ("U_PROG24_F", 4.25, |w, r, c| {
                roundtrip_rows(w, r, c, dubu_core::quantize_uprog24, |q, row, dst| {
                    dubu_core::dequantize_uprog24_row(q, row, dst, false)
                })
            }),
            ("U_TQ16 (Tern)", 1.80, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_utq16,
                    dubu_core::dequantize_utq16_row,
                )
            }),
            ("U_DTQ34 (9lvl)", 3.60, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_udtq34,
                    dubu_core::dequantize_udtq34_row,
                )
            }),
            ("U_SPQ3 (Outl)", 3.75, |w, r, c| {
                roundtrip_rows(
                    w,
                    r,
                    c,
                    dubu_core::quantize_uspq3,
                    dubu_core::dequantize_uspq3_row,
                )
            }),
        ];

        for &(name, bpw, quant_dequant) in suites {
            let rec_g = quant_dequant(&w_gauss, rows, cols)?;
            let mg = dubu_core::evaluate_quant_quality(&w_gauss, &rec_g, &x_gauss, rows, cols);
            let rec_l = quant_dequant(&w_llm, rows, cols)?;
            let ml = dubu_core::evaluate_quant_quality(&w_llm, &rec_l, &x_llm, rows, cols);
            let rec_f = quant_dequant(&w_ffn, rows, cols)?;
            let mf = dubu_core::evaluate_quant_quality(&w_ffn, &rec_f, &x_ffn, rows, cols);
            println!(
                "{name:<14} | {bpw:4.2} bpw | SQNR {sqnr:5.2} dB | Gauss Cos {cos:7.5} RelL2 {gl2:6.4} | LLM-Out RelL2 {ll2:6.4} | Sparse-FFN RelL2 {fl2:6.4}",
                sqnr = mg.weight_sqnr_db,
                cos = mg.output_cosine_sim,
                gl2 = mg.output_rel_l2,
                ll2 = ml.output_rel_l2,
                fl2 = mf.output_rel_l2,
            );
        }
    }

    // Part B: GPU Kernel Speed, Bandwidth & GWeights/s Roofline
    println!("\n--- Part B: GPU Roofline Across Real LLM Matrix Shapes ---");
    let cb_buf = dev.create_f32(&dubu_core::codebook_4d_flat());
    let lut_buf = dev.create_u32(&dubu_core::ternary_lut_256());

    let mut prog_draft_ms_27b = 0.0f64;
    let mut prog_verify_b4_ms_27b = 0.0f64;
    let mut q4k_soa_ms_27b = 0.0f64;
    let mut uq4_vec4_ms_27b = 0.0f64;

    for (rows, cols, label) in [
        (4096usize, 4096usize, "Attn Q/O [4096x4096]"),
        (14336usize, 4096usize, "MLP Gate/Up [14336x4096]"),
        (14336usize, 6144usize, "27B MLP >LLC [14336x6144]"),
    ] {
        println!("\n[{label}] ({:.2} M weights)", (rows * cols) as f64 / 1e6);
        let w = gen_normal_vec(rows * cols, 0xCAFE_0001 + rows as u64, 0.02);
        let x = gen_normal_vec(cols, 0xBEEF, 1.0);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        let gout_rot = dev.empty_f32(cols);

        let fwht_shuf_ms = bench_gpu_ms(dev, iters, || {
            uma_quant_kernels::fwht_block32_shuffle(dev, &gx, &gout_rot, cols);
        })?;

        let row_q4k = quantize_q4_k_row(&w[..cols])?;
        let mut raw_q4k = Vec::with_capacity(rows * row_q4k.len());
        for _ in 0..rows {
            raw_q4k.extend_from_slice(&row_q4k);
        }
        let rep_q4k = repack_q4_k(&raw_q4k, rows, cols)?;
        let g_q4k_qs = dev.create_u32(&rep_q4k.qs);
        let g_q4k_sm = dev.create_u32(&rep_q4k.scales_mins);
        let partial = dev.empty_f32(rows * 2);

        let q4k_k1_ms = bench_gpu_ms(dev, iters, || {
            gemv::gemv_q4k_soa(
                dev, &g_q4k_qs, &g_q4k_sm, &gx, &gout, None, rows, cols, 1, 1,
            );
        })?;
        let q4k_k2_ms = bench_gpu_ms(dev, iters, || {
            gemv::gemv_q4k_soa(
                dev,
                &g_q4k_qs,
                &g_q4k_sm,
                &gx,
                &gout,
                Some(&partial),
                rows,
                cols,
                1,
                2,
            );
        })?;
        let base_ms = q4k_k1_ms.min(q4k_k2_ms);

        let report_row = |name: &str, ms: f64, bytes: usize, bpw: f64| {
            let tot_bytes = (bytes + cols * 4 + rows * 4) as f64;
            let gbs = (tot_bytes / (ms / 1000.0)) / 1e9;
            let gw_s = ((rows * cols) as f64 / (ms / 1000.0)) / 1e9;
            println!(
                "  {name:<20} | {bpw:4.2} bpw | {ms:6.3} ms | {gbs:6.1} GB/s ({:5.1}%) | {gw_s:6.2} GW/s | {:5.2}x vs Q4_K SoA",
                (gbs / peak_bw) * 100.0,
                base_ms / ms
            );
        };

        let q4k_bytes = (rep_q4k.qs.len() + rep_q4k.scales_mins.len()) * 4;
        report_row("Q4_K SoA (k=1)", q4k_k1_ms, q4k_bytes, 5.00);
        report_row("Q4_K SoA (k=2)", q4k_k2_ms, q4k_bytes, 5.00);

        let time_kernel =
            |name: &str, bytes: usize, bpw: f64, f: &mut dyn FnMut()| -> Result<f64> {
                let ms = bench_gpu_ms(dev, iters, f)?;
                report_row(name, ms, bytes, bpw);
                Ok(ms)
            };

        {
            let q = dubu_core::quantize_uq4_bf(&w, rows, cols)?;
            let g_qs = dev.create_u32(&q.qs);
            let g_sm = dev.create_u32(&q.scales_mins);
            time_kernel(
                "UQ4_BF (scalar)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uq4_bf_rowquad(
                        dev, &g_qs, &g_sm, &gx, &gout, rows, cols,
                    );
                },
            )?;
            let v4_ms = time_kernel(
                "UQ4_BF (vec4-128b)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uq4_bf_vec4(dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
                },
            )?;
            if rows == 14336 && cols == 6144 {
                uq4_vec4_ms_27b = v4_ms;
            }
        }

        {
            let q = dubu_core::quantize_umx4_h(&w, rows, cols)?;
            let g_qs = dev.create_u32(&q.qs);
            let g_sc = dev.create_u32(&q.scales);
            for (label, arith) in [("UMX4_H (SMEM-LUT)", false), ("UMX4_H (Arith)", true)] {
                time_kernel(label, q.byte_len(), q.bits_per_weight(), &mut || {
                    uma_quant_kernels::gemv_umx4_h_rowquad(
                        dev, &g_qs, &g_sc, &gout_rot, &gout, rows, cols, arith,
                    );
                })?;
            }
        }

        {
            let q = dubu_core::quantize_u3_bp(&w, rows, cols)?;
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            time_kernel(
                "U3_BP (Lloyd-Max)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u3_bp_rowquad(
                        dev, &g_bp, &g_sc, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;

            let qt = dubu_core::quantize_u3_tmac(&w, rows, cols)?;
            let g_bpt = dev.create_u32(&qt.bitplanes);
            let g_sct = dev.create_u32(&qt.scales);
            time_kernel(
                "U3_TMAC (Reg-LUT)",
                qt.byte_len(),
                qt.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u3_tmac_rowquad(
                        dev, &g_bpt, &g_sct, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
        }

        {
            let q = dubu_core::quantize_u4d_lat(&w, rows, cols)?;
            let g_c = dev.create_u32(&q.codes);
            let g_s = dev.create_u32(&q.scales);
            time_kernel(
                "U4D_LAT (4D-VQ)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_u4d_lat_rowquad(
                        dev, &g_c, &g_s, &cb_buf, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
        }

        {
            let q = dubu_core::quantize_uprog24(&w, rows, cols)?;
            let g_hi = dev.create_u32(&q.plane_hi);
            let g_lo = dev.create_u32(&q.plane_lo);
            let g_sc = dev.create_u32(&q.scales);
            let g_xb = dev.empty_f32(4 * cols);
            let g_ob = dev.empty_f32(4 * rows);
            let d_ms = time_kernel(
                "U_PROG24 Draft B=1",
                q.draft_byte_len(),
                q.draft_bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uprog24_draft(
                        dev, &g_hi, &g_sc, &gout_rot, &gout, rows, cols,
                    );
                },
            )?;
            time_kernel(
                "U_PROG24 Full B=1",
                q.full_byte_len(),
                q.full_bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uprog24_verify(
                        dev, &g_hi, &g_lo, &g_sc, &gout_rot, &gout, rows, cols, 1,
                    );
                },
            )?;
            if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
                let g_xq8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
                let g_xq8_sc = dev.empty_f32(cols / 32);
                let g_xq8_sm = dev.empty_u32(cols / 32);
                uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                    dev, &gx, &g_xq8_qs, &g_xq8_sc, &g_xq8_sm, cols,
                );
                time_kernel(
                    "U_PROG24 Full DP4A B=1",
                    q.full_byte_len(),
                    q.full_bits_per_weight(),
                    &mut || {
                        uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
                            dev, &g_hi, &g_lo, &g_sc, &g_xq8_qs, &g_xq8_sc, &g_xq8_sm, &gout, rows,
                            cols,
                        );
                    },
                )?;
            }

            let v_ms = bench_gpu_ms(dev, iters, || {
                uma_quant_kernels::gemv_uprog24_verify(
                    dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_ob, rows, cols, 4,
                );
            })?;
            let v_gbs =
                ((q.full_byte_len() + 4 * cols * 4 + 4 * rows * 4) as f64 / (v_ms / 1000.0)) / 1e9;
            let v_gws = ((4 * rows * cols) as f64 / (v_ms / 1000.0)) / 1e9;
            println!(
                "  {:<20} | {:4.2} bpw | {:6.3} ms | {:6.1} GB/s ({:5.1}%) | {:6.2} GW/s | {:5.2}x eff/tok",
                "U_PROG24 Verify B=4",
                q.full_bits_per_weight(),
                v_ms,
                v_gbs,
                (v_gbs / peak_bw) * 100.0,
                v_gws,
                (base_ms * 4.0) / v_ms
            );
            if rows == 14336 && cols == 6144 {
                q4k_soa_ms_27b = base_ms;
                prog_draft_ms_27b = d_ms;
                prog_verify_b4_ms_27b = v_ms;
            }
        }

        {
            let q = dubu_core::quantize_utq16(&w, rows, cols)?;
            let g_t = dev.create_u32(&q.trits);
            let g_s = dev.create_u32(&q.scales);
            for (label, mul_shift) in [("U_TQ16 (SMEM-LUT)", false), ("U_TQ16 (MulShift)", true)] {
                time_kernel(label, q.byte_len(), q.bits_per_weight(), &mut || {
                    uma_quant_kernels::gemv_utq16_rowquad(
                        dev,
                        &g_t,
                        &g_s,
                        &lut_buf,
                        &gx,
                        &gout,
                        rows,
                        cols,
                        q.blocks_per_row,
                        mul_shift,
                    );
                })?;
            }

            let q2 = dubu_core::quantize_udtq34(&w, rows, cols)?;
            let g_t1 = dev.create_u32(&q2.trits1);
            let g_t2 = dev.create_u32(&q2.trits2);
            let g_s1 = dev.create_u32(&q2.scales1);
            let g_s2 = dev.create_u32(&q2.scales2);
            time_kernel(
                "U_DTQ34 (9-lvl)",
                q2.byte_len(),
                q2.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_udtq34_rowquad(
                        dev,
                        &g_t1,
                        &g_t2,
                        &g_s1,
                        &g_s2,
                        &lut_buf,
                        &gx,
                        &gout,
                        rows,
                        cols,
                        q2.blocks_per_row,
                    );
                },
            )?;
        }

        {
            let q = dubu_core::quantize_uspq3(&w, rows, cols)?;
            let g_bp = dev.create_u32(&q.dense.bitplanes);
            let g_sc = dev.create_u32(&q.dense.scales);
            let g_ol = dev.create_u32(&q.outliers);
            time_kernel(
                "U_SPQ3 (Outlier)",
                q.byte_len(),
                q.bits_per_weight(),
                &mut || {
                    uma_quant_kernels::gemv_uspq3_rowquad(
                        dev, &g_bp, &g_sc, &g_ol, &gx, &gout, rows, cols,
                    );
                },
            )?;
        }

        println!("  [Note] Online FWHT_32(x) overhead: {fwht_shuf_ms:.4} ms");
    }

    // Part C: Self-Speculative U_PROG24 Speedup Simulation on 27B Shape
    println!("\n--- Part C: Self-Speculative U_PROG24 (K=3 drafts) on [14336x6144] ---");
    let cycle_ms = 3.0 * prog_draft_ms_27b + prog_verify_b4_ms_27b;
    println!(
        "  Measured primitives: Q4_K SoA = {q4k_soa_ms_27b:.3} ms | UQ4_BF vec4 = {uq4_vec4_ms_27b:.3} ms | Draft(2.25b) = {prog_draft_ms_27b:.3} ms | Verify_B4(4.25b) = {prog_verify_b4_ms_27b:.3} ms"
    );
    for alpha in [0.65f64, 0.75, 0.85] {
        let e_tok = 1.0 + alpha + alpha * alpha + alpha * alpha * alpha;
        let ms_per_tok = cycle_ms / e_tok;
        println!(
            "  alpha={alpha:.2} -> E[tok]={e_tok:.2} in {cycle_ms:.3} ms ({ms_per_tok:.3} ms/tok) => {:.2}x vs Q4_K SoA, {:.2}x vs UQ4_BF",
            q4k_soa_ms_27b / ms_per_tok,
            uq4_vec4_ms_27b / ms_per_tok
        );
    }

    // Part D: Barrier-Free KV_Q4_H FlashAttention vs F16 & Q8_0 (ctx = 2048, 8192)
    println!(
        "\n--- Part D: KV Cache FlashAttention Decode (n_heads=32, n_kv_heads=8, head_dim=128) ---"
    );
    for ctx_len in [2048usize, 8192usize] {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.empty_f32(n_heads * head_dim);
        let g_out = dev.empty_f32(n_heads * head_dim);

        let mut f16_ms = 0.0f64;
        for kv_q8 in [false, true] {
            let stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let words = n_blocks * block_size * n_kv_heads * stride_u32;
            let k_c = dev.empty_u32(words);
            let v_c = dev.empty_u32(words);
            let ms = bench_gpu_ms(dev, iters, || {
                attention::flash_attention(
                    dev,
                    &g_q,
                    &g_table,
                    &k_c,
                    &v_c,
                    &g_out,
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    stride_u32,
                    kv_q8,
                );
            })?;
            if !kv_q8 {
                f16_ms = ms;
            }
            let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
            let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
            println!(
                "  ctx={ctx_len:<4} {} (baseline) | {ms:6.3} ms | {:6.2} MiB KV | {gbs:6.1} GB/s",
                if kv_q8 { "Q8_0" } else { "F16 " },
                kv_bytes / (1024.0 * 1024.0)
            );
        }

        let stride_u32 = 17usize;
        let words = n_blocks * block_size * n_kv_heads * stride_u32;
        let k_c = dev.empty_u32(words);
        let v_c = dev.empty_u32(words);
        let g_out_rot = dev.empty_f32(n_heads * head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let ms = bench_gpu_ms(dev, iters, || {
            uma_quant_kernels::flash_attention_kv_q4h(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out_rot,
                1,
                ctx_len - 1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                scale,
            );
        })?;
        let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
        let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
        println!(
            "  ctx={ctx_len:<4} KV_Q4_H (1-plane)| {ms:6.3} ms | {:6.2} MiB KV | {gbs:6.1} GB/s ({:.2}x vs F16)",
            kv_bytes / (1024.0 * 1024.0),
            f16_ms / ms
        );

        let n_splits = 16usize;
        let p_out = dev.empty_f32(n_heads * n_splits * head_dim);
        let p_ml = dev.empty_f32(n_heads * n_splits * 2);
        let ms_sp = bench_gpu_ms(dev, iters, || {
            uma_quant_kernels::flash_attention_kv_q4h_split(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &p_out,
                &p_ml,
                &g_out_rot,
                1,
                ctx_len - 1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                scale,
                n_splits,
            );
        })?;
        let gbs_sp = (kv_bytes / (ms_sp / 1000.0)) / 1e9;
        println!(
            "  ctx={ctx_len:<4} KV_Q4_H (16-spl) | {ms_sp:6.3} ms | {:6.2} MiB KV | {gbs_sp:6.1} GB/s ({:.2}x vs F16)",
            kv_bytes / (1024.0 * 1024.0),
            f16_ms / ms_sp
        );
    }

    // Part E: MiniMax M3.1-Flash TP=2 MoE U3_TMAC_64 Baseline/Opt Roofline
    {
        let h = 6144usize;
        let d_ff = 1536usize;
        let n_exp = 128usize;
        let k_used = 4usize;
        let gu_bp_stride = d_ff * (h / 64) * 6;
        let gu_sc_stride = (d_ff / 4) * (h / 64);
        let dn_bp_stride = h * (d_ff / 64) * 6;
        let dn_sc_stride = (h / 4) * (d_ff / 64);
        let g_bp = dev.empty_u32(n_exp * gu_bp_stride);
        let g_sc = dev.empty_u32(n_exp * gu_sc_stride);
        let u_bp = dev.empty_u32(n_exp * gu_bp_stride);
        let u_sc = dev.empty_u32(n_exp * gu_sc_stride);
        let d_bp = dev.empty_u32(n_exp * dn_bp_stride);
        let d_sc = dev.empty_u32(n_exp * dn_sc_stride);

        let active_bytes_per_tok = (k_used
            * (2 * (gu_bp_stride + gu_sc_stride) + (dn_bp_stride + dn_sc_stride))
            * 4) as f64;
        println!(
            "\n--- Part E: MiniMax M3.1-Flash TP=2 MoE U3_TMAC_64 (h={h}, d_ff={d_ff}, E={n_exp}, k={k_used}) ---"
        );
        for batch in [1usize, 32usize, 128usize, 256usize] {
            let mut tids = Vec::with_capacity(batch * k_used);
            let mut tw = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for s in 0..k_used {
                    tids.push(((t * 17 + s * 31) % n_exp) as u32);
                    tw.push(0.5f32);
                }
            }
            let x_rot = dev.empty_f32(batch * h);
            let top_idx = dev.create_u32(&tids);
            let top_w = dev.create_f32(&tw);
            let act_sc = dev.empty_f32(batch * k_used * d_ff);
            let act_rot = dev.empty_f32(batch * k_used * d_ff);
            let out = dev.empty_f32(batch * h);
            let sh_out = dev.empty_f32(batch * h);

            let ms = bench_gpu_ms(dev, iters, || {
                dubu_kernels::moe::moe_forward_u3_tmac_64(
                    dev,
                    &g_bp,
                    &g_sc,
                    &u_bp,
                    &u_sc,
                    &d_bp,
                    &d_sc,
                    &x_rot,
                    &top_idx,
                    &top_w,
                    &act_sc,
                    &act_rot,
                    Some(&sh_out),
                    &out,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    1.702,
                    7.0,
                );
            })?;
            let eff_bytes = active_bytes_per_tok * (batch as f64);
            let gbs = (eff_bytes / (ms / 1000.0)) / 1e9;
            let est_57l_ms = ms * 57.0;
            let eff_tps = (batch as f64) / (est_57l_ms / 1000.0);
            println!(
                "  moe_u3_tmac_64 B={batch:<3} | {ms:6.3} ms | {gbs:6.1} GB/s ({:5.1}%) | 57L est={est_57l_ms:6.2} ms ({eff_tps:5.1} tok/s)",
                (gbs / peak_bw) * 100.0,
            );
        }

        let gx = dev.empty_f32(32 * h);
        let gout = dev.empty_f32(32 * d_ff);
        for batch in [1usize, 32usize] {
            let ms = bench_gpu_ms(dev, iters, || {
                uma_quant_kernels::gemm_u3_tmac_64(dev, &g_bp, &g_sc, &gx, &gout, batch, d_ff, h);
            })?;
            let bytes = ((gu_bp_stride + gu_sc_stride) * 4 + batch * (h + d_ff) * 4) as f64;
            let gbs = (bytes / (ms / 1000.0)) / 1e9;
            println!("  gemm_u3_tmac_64 [1536x6144] B={batch:<2} | {ms:6.3} ms | {gbs:6.1} GB/s");
        }

        let pr = 12288usize;
        let pc = 6144usize;
        let p_u32 = (pr.div_ceil(2) * 2) * (pc / 32) * 2;
        let p_sc_u32 = pr.div_ceil(2) * (pc / 32);
        let p_hi = dev.empty_u32(p_u32);
        let p_lo = dev.empty_u32(p_u32);
        let p_sc = dev.empty_u32(p_sc_u32);
        let p_gx = dev.empty_f32(128 * pc);
        let p_go = dev.empty_f32(128 * pr);
        let use_dp4a_gemm = dev.supports_native_dp4a && !dev.supports_cmma_f16_f32;
        let p_xq8_qs = dev.empty_u32((128 * pc / 4).max(4));
        let p_xq8_sc = dev.empty_f32((128 * pc / 32).max(1));
        let tp_ms = bench_gpu_ms(dev, iters, || {
            if use_dp4a_gemm {
                uma_quant_kernels::fwht_rows_block32_q8_1(
                    dev,
                    &p_gx,
                    &p_xq8_qs,
                    &p_xq8_sc,
                    128 * pc,
                );
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                    dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
                );
            } else {
                uma_quant_kernels::gemm_uprog24_full(
                    dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc,
                );
            }
        })?;
        let tp_bytes = ((p_u32 * 2 + p_sc_u32) * 4) as f64;
        println!(
            "  uprog24_full [12288x6144] B=128 | {tp_ms:6.3} ms | eff_bw={:6.1} GB/s ({:5.1} tok/s eq)",
            (tp_bytes / (tp_ms / 1000.0)) / 1e9,
            128.0 / (tp_ms / 1000.0)
        );
    }

    run_v3_ladder_quant_lab(dev, iters, peak_bw)?;

    Ok(())
}

fn calc_sqnr_db(orig: &[f32], rec: &[f32]) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&o, &r) in orig.iter().zip(rec.iter()) {
        sig += (o as f64) * (o as f64);
        let d = (o - r) as f64;
        err += d * d;
    }
    if err > 0.0 {
        10.0 * (sig / err).log10()
    } else {
        99.9
    }
}

fn run_v3_ladder_quant_lab(dev: &UmaDevice, iters: usize, peak_bw: f64) -> Result<()> {
    println!("\n=== .dubu-shard v3 Unified Offset-Binary Ladder & Co-Design ===");

    // Part G1: Canonical v3 Ladder Synthetic SQNR (256 x 1024 Gaussian & Heavy-Tail Outlier)
    println!("\n--- Part G1: Canonical v3 Ladder Synthetic SQNR ([256 x 1024]) ---");
    let (s_rows, s_cols) = (256usize, 1024usize);
    let w_gauss = gen_normal_vec(s_rows * s_cols, 0x3A17_BEEF, 0.025);
    let mut w_out = w_gauss.clone();
    for (i, v) in w_out.iter_mut().enumerate() {
        if i % 333 == 17 {
            *v *= 25.0; // 0.3% x 25x heavy-tail outlier
        }
    }

    type V3SqnrFn = fn(&[f32], usize, usize) -> Result<Vec<f32>>;
    let v3_formats: &[(&str, f64, V3SqnrFn)] = &[
        ("U2_I8_64", 2.125, |w, r, c| {
            roundtrip_rows(
                w,
                r,
                c,
                dubu_core::quantize_u2_i8_64,
                dubu_core::dequantize_u2_i8_64_row,
            )
        }),
        ("U2_I8", 2.250, |w, r, c| {
            roundtrip_rows(
                w,
                r,
                c,
                dubu_core::quantize_u2_i8,
                dubu_core::dequantize_u2_i8_row,
            )
        }),
        ("U_XSH_TCQ (Hyp)", 3.250, |w, r, c| {
            roundtrip_rows(
                w,
                r,
                c,
                dubu_core::quantize_uxsh_tcq,
                dubu_core::dequantize_uxsh_tcq_row,
            )
        }),
        ("U3_SLICED (2b pre)", 2.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_u3_sliced, |q, row, dst| {
                dubu_core::dequantize_u3_sliced_row(q, row, dst, true)
            })
        }),
        ("U3_SLICED (full)", 3.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_u3_sliced, |q, row, dst| {
                dubu_core::dequantize_u3_sliced_row(q, row, dst, false)
            })
        }),
        ("U_SPQ3_LDLQ", 3.375, |w, r, c| {
            roundtrip_rows(
                w,
                r,
                c,
                dubu_core::quantize_uspq3_ldlq,
                dubu_core::dequantize_uspq3_ldlq_row,
            )
        }),
        ("U_PROG24 (2b dr)", 2.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog24, |q, row, dst| {
                dubu_core::dequantize_uprog24_row(q, row, dst, true)
            })
        }),
        ("U_PROG24 (full)", 4.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog24, |q, row, dst| {
                dubu_core::dequantize_uprog24_row(q, row, dst, false)
            })
        }),
        ("U_RES24 (2b dr)", 2.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_ures24, |q, row, dst| {
                dubu_core::dequantize_ures24_row(q, row, dst, true)
            })
        }),
        ("U_RES24 (full)", 4.500, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_ures24, |q, row, dst| {
                dubu_core::dequantize_ures24_row(q, row, dst, false)
            })
        }),
        ("U_PROG45 (4b pre)", 4.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog45, |q, row, dst| {
                dubu_core::dequantize_uprog45_row(q, row, dst, true)
            })
        }),
        ("U_PROG45 (full)", 5.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog45, |q, row, dst| {
                dubu_core::dequantize_uprog45_row(q, row, dst, false)
            })
        }),
        ("U_PROG46 (4b pre)", 4.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog46, |q, row, dst| {
                dubu_core::dequantize_uprog46_row(q, row, dst, 4)
            })
        }),
        ("U_PROG46 (5b pre)", 5.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog46, |q, row, dst| {
                dubu_core::dequantize_uprog46_row(q, row, dst, 5)
            })
        }),
        ("U_PROG46 (full)", 6.250, |w, r, c| {
            roundtrip_rows(w, r, c, dubu_core::quantize_uprog46, |q, row, dst| {
                dubu_core::dequantize_uprog46_row(q, row, dst, 6)
            })
        }),
        ("U8_H", 8.250, |w, r, c| {
            roundtrip_rows(
                w,
                r,
                c,
                dubu_core::quantize_u8_h,
                dubu_core::dequantize_u8_h_row,
            )
        }),
    ];
    for &(label, bpw, f) in v3_formats {
        let rg = f(&w_gauss, s_rows, s_cols)?;
        let ro = f(&w_out, s_rows, s_cols)?;
        println!(
            "  {:<18} ({bpw:5.3} bpw) | Gauss SQNR={:5.2} dB | 0.3%x25 Outlier SQNR={:5.2} dB",
            label,
            calc_sqnr_db(&w_gauss, &rg),
            calc_sqnr_db(&w_out, &ro),
        );
    }

    // Part G2: Live GPU B=1 GEMV Bandwidth ([4096 x 4096] & [14336 x 6144]) & B=64 Prefill GEMM ([1024 x 1024])
    println!(
        "\n--- Part G2: Live GPU Decode GEMV ([4096 x 4096] & [14336 x 6144] B=1) & Prefill GEMM ([1024 x 1024] B=64) ---"
    );
    {
        let (max_rows, max_cols) = (14336usize, 6144usize);
        let max_rq = max_rows / 4;
        let max_bpr = max_cols / 32;
        let fill_u32 = |n: usize, seed: u32| -> Vec<u32> {
            (0..n)
                .map(|i| {
                    seed.wrapping_add((i as u32).wrapping_mul(0x9E37_79B9)) ^ ((i as u32) << 13)
                })
                .collect()
        };
        let mut sc_pattern = vec![0x3C3C_3C3Cu32; max_rq * max_bpr];
        for (i, s) in sc_pattern.iter_mut().enumerate() {
            let b = ((i * 7 + 0x48) & 0x3F) | 0x40;
            *s = (b as u32) * 0x0101_0101u32;
        }
        let g_b4 = dev.create_u32(&fill_u32(max_rq * max_bpr * 4 * 4, 0x1122_3344));
        let g_b2 = dev.create_u32(&fill_u32(max_rq * max_bpr * 2 * 4, 0x2233_4455));
        let g_b2_lo = dev.create_u32(&fill_u32(max_rq * max_bpr * 2 * 4, 0x3344_5566));
        let g_b1 = dev.create_u32(&fill_u32(max_rq * max_bpr * 4, 0x4455_6677));
        let g_qs8 = dev.create_u32(&fill_u32(max_rq * max_bpr * 8 * 4, 0x5566_7788));
        let g_sc32 = dev.create_u32(&sc_pattern);
        let g_sc64 = dev.create_u32(&sc_pattern[..max_rq * (max_bpr / 2)]);
        let g_sc32_res = dev.create_u32(&sc_pattern);
        let g_outl = dev.create_u32(&vec![0x3C00_0001u32; max_rows * 16]);
        let g_q8_qs = dev.create_u32(&fill_u32(max_rows * max_bpr * 8, 0x6677_8899));
        let g_q8_sc = dev.create_u32(&vec![0x3C00_3C00u32; max_rows * (max_bpr / 2)]);
        let g_tcq_w = dev.create_u32(&fill_u32(max_rq * (max_cols / 4) * 4, 0x7788_99AA));

        let x_vec = gen_normal_vec(max_cols, 0xBEEF_1234, 0.5);
        let g_x = dev.create_f32(&x_vec);
        let g_y = dev.empty_f32(max_rows);
        let g_xq8_qs = dev.empty_u32((max_cols / 4).next_multiple_of(4));
        let g_xq8_sc = dev.empty_f32(max_bpr);
        let g_xq8_sums = dev.empty_u32(max_bpr);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            dev,
            &g_x,
            &g_xq8_qs,
            &g_xq8_sc,
            &g_xq8_sums,
            max_cols,
        );
        dev.sync()?;

        let has_dp4a = dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16;

        for (rows, cols, shape_tag) in [
            (4096usize, 4096usize, "4096x4096"),
            (14336usize, 6144usize, "14336x6144 >LLC"),
        ] {
            println!("  [{shape_tag}]");
            let rq = rows / 4;
            let bpr = cols / 32;
            let x_in_bytes = (cols * 4) as f64;
            let x_q8_bytes = (cols + bpr * 8) as f64;

            let q8_ref_bytes = rows * bpr * 34;
            let ms_q8_ref = if has_dp4a {
                bench_gpu_ms(dev, iters, || {
                    gemv::gemv_q8_0_q8_1_b1(
                        dev,
                        &g_q8_qs,
                        &g_q8_sc,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_y,
                        rows,
                        cols,
                        bpr * 8,
                        bpr / 2,
                    );
                })?
            } else {
                bench_gpu_ms(dev, iters, || {
                    gemv::gemv_q8_0_soa_strided(
                        dev,
                        &g_q8_qs,
                        &g_q8_sc,
                        &g_x,
                        &g_y,
                        rows,
                        cols,
                        bpr * 8,
                        bpr / 2,
                        1,
                    );
                })?
            };
            let q8_stream_gbs = ((q8_ref_bytes as f64
                + if has_dp4a { x_q8_bytes } else { x_in_bytes })
                / (ms_q8_ref / 1000.0))
                / 1e9;
            println!(
                "  GEMV B=1  {:<22} | {ms_q8_ref:6.3} ms | {q8_stream_gbs:6.1} GB/s ({:5.1}% est peak, 100.0% Q8_0 STREAM)",
                "Q8_0 STREAM Ref",
                (q8_stream_gbs / peak_bw) * 100.0
            );

            let print_v3_gemv = |label: &str, ms: f64, w_bytes: usize, x_bytes: f64| {
                let gbs = ((w_bytes as f64 + x_bytes) / (ms / 1000.0)) / 1e9;
                println!(
                    "  GEMV B=1  {:<22} | {ms:6.3} ms | {gbs:6.1} GB/s ({:5.1}% peak, {:5.1}% Q8_0 STREAM)",
                    label,
                    (gbs / peak_bw) * 100.0,
                    (gbs / q8_stream_gbs.max(1e-9)) * 100.0
                );
            };

            let b_b2 = rq * bpr * 2 * 4;
            let b_b4 = rq * bpr * 4 * 4;
            let b_b1 = rq * bpr * 4;
            let b_qs8 = rq * bpr * 8 * 4;
            let b_sc32 = rq * bpr;
            let b_sc64 = rq * (bpr / 2);
            let b_outl = rows * 16;

            let ms_u2_64 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_u2_i8_64(dev, &g_b2, &g_sc64, &g_x, &g_y, rows, cols);
            })?;
            print_v3_gemv("U2_I8_64", ms_u2_64, (b_b2 + b_sc64) * 4, x_in_bytes);

            let ms_u2 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_u2_i8(dev, &g_b2, &g_sc32, &g_x, &g_y, rows, cols);
            })?;
            print_v3_gemv("U2_I8", ms_u2, (b_b2 + b_sc32) * 4, x_in_bytes);

            let ms_u3 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_u3_sliced(
                    dev, &g_b2, &g_b1, &g_sc32, &g_x, &g_y, rows, cols, false,
                );
            })?;
            print_v3_gemv("U3_SLICED", ms_u3, (b_b2 + b_b1 + b_sc32) * 4, x_in_bytes);

            let ms_spq = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_uspq3_ldlq(
                    dev, &g_b2, &g_b1, &g_sc32, &g_outl, &g_x, &g_y, rows, cols,
                );
            })?;
            print_v3_gemv(
                "U_SPQ3_LDLQ",
                ms_spq,
                (b_b2 + b_b1 + b_sc32 + b_outl) * 4,
                x_in_bytes,
            );

            let ms_p24 = bench_gpu_ms(dev, iters, || {
                uma_quant_kernels::gemv_uprog24_full(
                    dev, &g_b2, &g_b2_lo, &g_sc32, &g_x, &g_y, rows, cols,
                );
            })?;
            print_v3_gemv(
                "U_PROG24 (0-mul)",
                ms_p24,
                (b_b2 * 2 + b_sc32) * 4,
                x_in_bytes,
            );

            let ms_r24 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_ures24(
                    dev,
                    &g_b2,
                    &g_sc32,
                    &g_b2_lo,
                    &g_sc32_res,
                    &g_x,
                    &g_y,
                    rows,
                    cols,
                );
            })?;
            print_v3_gemv("U_RES24", ms_r24, (b_b2 * 2 + b_sc32 * 2) * 4, x_in_bytes);

            let ms_p45 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_uprog45(
                    dev, &g_b4, &g_b1, &g_sc32, &g_x, &g_y, rows, cols, false,
                );
            })?;
            print_v3_gemv("U_PROG45", ms_p45, (b_b4 + b_b1 + b_sc32) * 4, x_in_bytes);

            let ms_p46 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_uprog46(
                    dev, &g_b4, &g_b2, &g_sc32, &g_x, &g_y, rows, cols, 6,
                );
            })?;
            print_v3_gemv("U_PROG46", ms_p46, (b_b4 + b_b2 + b_sc32) * 4, x_in_bytes);

            let ms_u8 = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_u8_h(dev, &g_qs8, &g_sc32, &g_x, &g_y, rows, cols);
            })?;
            print_v3_gemv("U8_H", ms_u8, (b_qs8 + b_sc32) * 4, x_in_bytes);

            let ms_tcq = bench_gpu_ms(dev, iters, || {
                uma_quant_v3_kernels::gemv_uxsh_tcq(dev, &g_tcq_w, &g_sc32, &g_x, &g_y, rows, cols);
            })?;
            print_v3_gemv(
                "U_XSH_TCQ (Hyp)",
                ms_tcq,
                (rq * (cols / 4) * 4 + b_sc32) * 4,
                x_in_bytes,
            );

            if has_dp4a {
                let ms_u2_64_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
                        dev,
                        &g_b2,
                        &g_sc64,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                        true,
                    );
                })?;
                print_v3_gemv(
                    "U2_I8_64 (DP4A)",
                    ms_u2_64_d,
                    (b_b2 + b_sc64) * 4,
                    x_q8_bytes,
                );

                let ms_u2_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
                        dev,
                        &g_b2,
                        &g_sc32,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                        false,
                    );
                })?;
                print_v3_gemv("U2_I8 (DP4A)", ms_u2_d, (b_b2 + b_sc32) * 4, x_q8_bytes);

                let ms_u3_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_u3_sliced_q8_1_dp4a(
                        dev,
                        &g_b2,
                        &g_b1,
                        &g_sc32,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                        false,
                    );
                })?;
                print_v3_gemv(
                    "U3_SLICED (DP4A)",
                    ms_u3_d,
                    (b_b2 + b_b1 + b_sc32) * 4,
                    x_q8_bytes,
                );

                let ms_spq_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_uspq3_ldlq_q8_1_dp4a(
                        dev,
                        &g_b2,
                        &g_b1,
                        &g_sc32,
                        &g_outl,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                    );
                })?;
                print_v3_gemv(
                    "U_SPQ3_LDLQ (DP4A)",
                    ms_spq_d,
                    (b_b2 + b_b1 + b_sc32 + b_outl) * 4,
                    x_q8_bytes,
                );

                let ms_p24_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
                        dev,
                        &g_b2,
                        &g_b2_lo,
                        &g_sc32,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                    );
                })?;
                print_v3_gemv(
                    "U_PROG24 (DP4A)",
                    ms_p24_d,
                    (b_b2 * 2 + b_sc32) * 4,
                    x_q8_bytes,
                );

                let ms_r24_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_ures24_q8_1_dp4a(
                        dev,
                        &g_b2,
                        &g_sc32,
                        &g_b2_lo,
                        &g_sc32_res,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                    );
                })?;
                print_v3_gemv(
                    "U_RES24 (DP4A)",
                    ms_r24_d,
                    (b_b2 * 2 + b_sc32 * 2) * 4,
                    x_q8_bytes,
                );

                let ms_p45_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_uprog45_q8_1_dp4a(
                        dev,
                        &g_b4,
                        &g_b1,
                        &g_sc32,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                        false,
                    );
                })?;
                print_v3_gemv(
                    "U_PROG45 (DP4A)",
                    ms_p45_d,
                    (b_b4 + b_b1 + b_sc32) * 4,
                    x_q8_bytes,
                );

                let ms_p46_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_uprog46_q8_1_dp4a(
                        dev,
                        &g_b4,
                        &g_b2,
                        &g_sc32,
                        &g_xq8_qs,
                        &g_xq8_sc,
                        &g_xq8_sums,
                        &g_y,
                        rows,
                        cols,
                        6,
                    );
                })?;
                print_v3_gemv(
                    "U_PROG46 (DP4A)",
                    ms_p46_d,
                    (b_b4 + b_b2 + b_sc32) * 4,
                    x_q8_bytes,
                );

                let ms_u8_d = bench_gpu_ms(dev, iters, || {
                    uma_quant_v3_kernels::gemv_u8_h_q8_1_dp4a(
                        dev, &g_qs8, &g_sc32, &g_xq8_qs, &g_xq8_sc, &g_y, rows, cols,
                    );
                })?;
                print_v3_gemv("U8_H (DP4A)", ms_u8_d, (b_qs8 + b_sc32) * 4, x_q8_bytes);
            }
        }

        // Prefill GEMM [1024 x 1024] B=64
        let (pr, pc, pb) = (1024usize, 1024usize, 64usize);
        let p_gx = dev.create_f32(&gen_normal_vec(pb * pc, 0xCAFE_5566, 0.5));
        let p_gy = dev.empty_f32(pb * pr);
        let flops = 2.0 * (pb as f64) * (pr as f64) * (pc as f64);
        let ms_q8_gemm = bench_gpu_ms(dev, iters, || {
            dubu_kernels::gemm::gemm_q8_0_soa_strided(
                dev,
                &g_q8_qs,
                &g_q8_sc,
                &p_gx,
                &p_gy,
                pb,
                pr,
                pc,
                (pc / 32) * 8,
                (pc / 32) / 2,
            );
        })?;
        let q8_gemm_gflops = (flops / (ms_q8_gemm / 1000.0)) / 1e9;
        println!(
            "  GEMM B=64 {:<22} | {ms_q8_gemm:6.3} ms | {q8_gemm_gflops:6.1} GFLOP/s (100.0% Q8_0)",
            "Q8_0 (Ref)"
        );
        for (label, dispatch) in [
            ("U2_I8", 0u8),
            ("U3_SLICED", 1u8),
            ("U_RES24", 2u8),
            ("U_PROG45", 3u8),
            ("U_PROG46", 4u8),
            ("U8_H", 5u8),
        ] {
            let ms = bench_gpu_ms(dev, iters, || match dispatch {
                0 => {
                    uma_quant_v3_kernels::gemm_u2_i8(dev, &g_b2, &g_sc32, &p_gx, &p_gy, pb, pr, pc)
                }
                1 => uma_quant_v3_kernels::gemm_u3_sliced(
                    dev, &g_b2, &g_b1, &g_sc32, &p_gx, &p_gy, pb, pr, pc,
                ),
                2 => uma_quant_v3_kernels::gemm_ures24(
                    dev,
                    &g_b2,
                    &g_sc32,
                    &g_b2_lo,
                    &g_sc32_res,
                    &p_gx,
                    &p_gy,
                    pb,
                    pr,
                    pc,
                ),
                3 => uma_quant_v3_kernels::gemm_uprog45(
                    dev, &g_b4, &g_b1, &g_sc32, &p_gx, &p_gy, pb, pr, pc,
                ),
                4 => uma_quant_v3_kernels::gemm_uprog46(
                    dev, &g_b4, &g_b2, &g_sc32, &p_gx, &p_gy, pb, pr, pc,
                ),
                _ => {
                    uma_quant_v3_kernels::gemm_u8_h(dev, &g_qs8, &g_sc32, &p_gx, &p_gy, pb, pr, pc)
                }
            })?;
            let gflops = (flops / (ms / 1000.0)) / 1e9;
            println!(
                "  GEMM B=64 {label:<22} | {ms:6.3} ms | {gflops:6.1} GFLOP/s ({:5.1}% Q8_0)",
                (gflops / q8_gemm_gflops.max(1e-9)) * 100.0
            );
        }
    }

    // Part G3: Correlated-Hessian BlockLDLQ vs Diagonal Imatrix
    println!("\n--- Part G3: Correlated-Hessian BlockLDLQ vs Diagonal Imatrix ([64 x 256]) ---");
    {
        let (rows, cols) = (64usize, 256usize);
        let w = gen_normal_vec(rows * cols, 0x7711_2233, 0.04);
        let n_tok = 64usize;
        let z = gen_normal_vec(n_tok * cols, 0x9988_7766, 0.15);
        let mut x_corr = vec![0.0f32; n_tok * cols];
        for t in 0..n_tok {
            let mut run = 0.0f32;
            for c in 0..cols {
                run = 0.88 * run + z[t * cols + c];
                x_corr[t * cols + c] = run;
            }
        }
        let mut h = dubu_core::HessianMatrix::zeros(cols);
        h.accumulate_activations(&x_corr, n_tok)?;
        let h_rot = h.rotate_fwht32()?;
        let mut diag = vec![0.0f32; cols];
        for c in 0..cols {
            diag[c] = (h.data[c * cols + c] / n_tok as f64) as f32;
        }

        let u3_diag = dubu_core::quantize_u3_sliced_with_imatrix(&w, rows, cols, Some(&diag))?;
        let u3_ldlq = dubu_core::quantize_u3_sliced_block_ldlq(&w, rows, cols, &h_rot, true)?;
        let mut w_diag = vec![0.0f32; rows * cols];
        let mut w_ldlq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_u3_sliced_row(
                &u3_diag,
                r,
                &mut w_diag[r * cols..(r + 1) * cols],
                false,
            )?;
            dubu_core::dequantize_u3_sliced_row(
                &u3_ldlq,
                r,
                &mut w_ldlq[r * cols..(r + 1) * cols],
                false,
            )?;
        }
        let err_diag = h.normalized_trace_distortion(&w, &w_diag, rows);
        let err_ldlq = h.normalized_trace_distortion(&w, &w_ldlq, rows);
        println!(
            "  U3_SLICED corr-H MSE: diag_imatrix={err_diag:.6} vs BlockLDLQ+E2E_QP={err_ldlq:.6} (delta={:+.1}%)",
            ((err_ldlq - err_diag) / err_diag.max(1e-12)) * 100.0
        );

        let u_tcq = dubu_core::quantize_uxsh_tcq(&w, rows, cols)?;
        for r in 0..rows {
            dubu_core::dequantize_uxsh_tcq_row(&u_tcq, r, &mut w_diag[r * cols..(r + 1) * cols])?;
        }
        let err_tcq = h.normalized_trace_distortion(&w, &w_diag, rows);
        println!(
            "  U_XSH_TCQ corr-H MSE: viterbi_beam32={err_tcq:.6} (vs U3_SLICED BlockLDLQ+E2E_QP delta={:+.1}%)",
            ((err_tcq - err_ldlq) / err_ldlq.max(1e-12)) * 100.0
        );

        let u2_diag = dubu_core::quantize_u2_i8_with_imatrix(&w, rows, cols, Some(&diag))?;
        let u2_ldlq = dubu_core::quantize_u2_i8_block_ldlq(&w, rows, cols, &h_rot, true)?;
        for r in 0..rows {
            dubu_core::dequantize_u2_i8_row(&u2_diag, r, &mut w_diag[r * cols..(r + 1) * cols])?;
            dubu_core::dequantize_u2_i8_row(&u2_ldlq, r, &mut w_ldlq[r * cols..(r + 1) * cols])?;
        }
        let err2_diag = h.normalized_trace_distortion(&w, &w_diag, rows);
        let err2_ldlq = h.normalized_trace_distortion(&w, &w_ldlq, rows);
        println!(
            "  U2_I8     corr-H MSE: diag_imatrix={err2_diag:.6} vs BlockLDLQ+E2E_QP={err2_ldlq:.6} (delta={:+.1}%)",
            ((err2_ldlq - err2_diag) / err2_diag.max(1e-12)) * 100.0
        );
    }

    // Part G4: Asymmetric KV (K4V3H / K4V2H), MoE-Spec B_exp Sweep, & B*(Δbpw) SSD Crossover
    println!("\n--- Part G4: Asymmetric KV, MoE-Spec Budget Sweep, & B*(Δbpw) SSD Crossover ---");
    {
        let hd = 128usize;
        let v_row = gen_normal_vec(256 * hd, 0xCAFE_4321, 0.45);
        let mut sqnr_4 = 0.0f64;
        let mut sqnr_3 = 0.0f64;
        let mut sqnr_2 = 0.0f64;
        let mut rec = vec![0.0f32; hd];
        for r in 0..256usize {
            let src = &v_row[r * hd..(r + 1) * hd];
            let q4 = dubu_core::quantize_kv_q4_h_row(src)?;
            dubu_core::dequantize_kv_q4_h_row(&q4, &mut rec)?;
            sqnr_4 += calc_sqnr_db(src, &rec);
            let q3 = dubu_core::quantize_kv_q3_h_row(src)?;
            dubu_core::dequantize_kv_q3_h_row(&q3, &mut rec)?;
            sqnr_3 += calc_sqnr_db(src, &rec);
            let q2 = dubu_core::quantize_kv_q2_h_row(src)?;
            dubu_core::dequantize_kv_q2_h_row(&q2, &mut rec)?;
            sqnr_2 += calc_sqnr_db(src, &rec);
        }
        println!(
            "  KV Values (128d): KV_Q4_H={:.2} dB (17u32/128) | KV_Q3_H={:.2} dB (13u32, -11.8% KV) | KV_Q2_H={:.2} dB (9u32, -23.5% KV)",
            sqnr_4 / 256.0,
            sqnr_3 / 256.0,
            sqnr_2 / 256.0,
        );

        // MoE-Spec B_exp sweep on 32E K=2 B=4 synthetic Zipf(alpha=0.85) verification batch.
        let top_idx = [0u32, 1, 2, 3, 0, 4, 5, 6];
        let top_w = [0.75f32, 0.25, 0.65, 0.35, 0.80, 0.20, 0.55, 0.45];
        for b_exp in 3..=6usize {
            let (_, pruned_w, uniq) = moe::prune_moe_batch_to_expert_budget(
                &top_idx,
                &top_w,
                4,
                2,
                moe::MoESpecBudgetConfig {
                    expert_budget: b_exp,
                    renormalize_weights: false,
                },
            );
            let retained_mass: f32 = pruned_w.iter().sum::<f32>() / top_w.iter().sum::<f32>();
            println!(
                "  MoE-Spec (32E K=2 B=4): B_exp={b_exp} -> unique={uniq}, retained_mass={:.1}%",
                retained_mass * 100.0
            );
        }

        // B*(Δbpw) crossover table
        for &(plat, eff_tf) in &[
            ("Strix Halo (35 TF eff)", 35.0f64),
            ("Apple M5   (14 TF est)", 14.0),
            ("Apple M4   (3.6 TF)", 3.6),
            ("Adreno X2  (7.58 TF)", 7.58),
        ] {
            println!(
                "  SSD B*(+1b / +2b) {plat}: Gen4(7G)={:.0}/{:.0} | Gen5(14G)={:.0}/{:.0} | RAID0(26G)={:.0}/{:.0}",
                dubu_core::compute_ssd_refinement_crossover_batch(1.0, eff_tf, 7.0),
                dubu_core::compute_ssd_refinement_crossover_batch(2.0, eff_tf, 7.0),
                dubu_core::compute_ssd_refinement_crossover_batch(1.0, eff_tf, 14.0),
                dubu_core::compute_ssd_refinement_crossover_batch(2.0, eff_tf, 14.0),
                dubu_core::compute_ssd_refinement_crossover_batch(1.0, eff_tf, 26.0),
                dubu_core::compute_ssd_refinement_crossover_batch(2.0, eff_tf, 26.0),
            );
        }
    }

    Ok(())
}
