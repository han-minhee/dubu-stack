use std::time::Instant;

use anyhow::Result;
use dubu_core::{
    dequantize_q4_k_row, dequantize_q8_0_row, quantize_q4_k_row, quantize_q8_0_row, repack_q4_k,
};
use dubu_kernels::{UmaDevice, attention, gemv, uma_quant_kernels};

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
    f();
    dev.sync()?;
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    dev.sync()?;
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
                gemv::quantize_f32_to_q8_1(dev, &gout_rot, &g_xq8_qs, &g_xq8_sc, 1, cols);
                time_kernel(
                    "U_PROG24 Full DP4A B=1",
                    q.full_byte_len(),
                    q.full_bits_per_weight(),
                    &mut || {
                        uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                            dev, &g_hi, &g_lo, &g_sc, &g_xq8_qs, &g_xq8_sc, &gout, rows, cols,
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

    Ok(())
}
