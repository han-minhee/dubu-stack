use super::*;

#[cfg(feature = "wgpu")]
#[test]
fn q4k_dp4a_gpu_exact_vs_cpu_q8_1_ref() {
    use crate::kernels::backend::{BackendPreference, Device};
    use crate::kernels::gemm::{CubeCount, CubeDim, reduce_gemm_ksplit};
    use crate::kernels::moe::quantize_f32_to_q8_1_sums;
    use dubu_core::core::{
        dequantize_q4_k_row, quantize_q4_k_row, repack_q4_k_compact, repack_q4_k_legacy,
    };

    let dev = match Device::init(BackendPreference::Wgpu) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    if !dev.supports_q4k_soa_dp4a() {
        eprintln!(
            "skipping q4k_dp4a GPU test on non-Adreno device: {}",
            dev.profile.name
        );
        return;
    }

    let unpack_i8 = |word: u32, lane: usize| -> i32 {
        let b = ((word >> (lane * 8)) & 0xFF) as u8;
        (b as i8) as i32
    };
    let cpu_q8_1_dp4a_ref = |qs: &[u32],
                             sm: &[u32],
                             compact: bool,
                             x_qs: &[u32],
                             x_sc: &[f32],
                             x_sums: &[i32],
                             batch: usize,
                             rows: usize,
                             cols: usize|
     -> Vec<f32> {
        let sb_per_row = cols / 256;
        let x_blocks = cols / 32;
        let mut out = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for sb in 0..sb_per_row {
                    for chunk in 0..4usize {
                        let (d1, m1, d2, m2) = if compact {
                            let rec = (r * sb_per_row + sb) * 5;
                            let meta = sm[rec];
                            let sw = sm[rec + 1 + chunk];
                            let d = half::f16::from_bits((meta & 0xFFFF) as u16).to_f32();
                            let dmin = half::f16::from_bits((meta >> 16) as u16).to_f32();
                            (
                                d * (sw & 0xFF) as f32,
                                dmin * ((sw >> 8) & 0xFF) as f32,
                                d * ((sw >> 16) & 0xFF) as f32,
                                dmin * (sw >> 24) as f32,
                            )
                        } else {
                            let base = (r * sb_per_row + sb) * 8 + chunk * 2;
                            let sm0 = sm[base];
                            let sm1 = sm[base + 1];
                            (
                                half::f16::from_bits((sm0 & 0xFFFF) as u16).to_f32(),
                                half::f16::from_bits((sm0 >> 16) as u16).to_f32(),
                                half::f16::from_bits((sm1 & 0xFFFF) as u16).to_f32(),
                                half::f16::from_bits((sm1 >> 16) as u16).to_f32(),
                            )
                        };
                        let q_base = (r * sb_per_row + sb) * 32 + chunk * 8;
                        let blk = sb * 8 + chunk * 2;
                        let xb_lo = (t * x_blocks + blk) * 8;
                        let xb_hi = (t * x_blocks + blk + 1) * 8;
                        let mut s_lo = 0i32;
                        let mut s_hi = 0i32;
                        for wi in 0..8usize {
                            let qw = qs[q_base + wi];
                            let xl = x_qs[xb_lo + wi];
                            let xh = x_qs[xb_hi + wi];
                            for b in 0..4usize {
                                let lo = ((qw >> (b * 8)) & 0x0F) as i32;
                                let hi = ((qw >> (b * 8 + 4)) & 0x0F) as i32;
                                s_lo += lo * unpack_i8(xl, b);
                                s_hi += hi * unpack_i8(xh, b);
                            }
                        }
                        let xs_lo = x_sc[t * x_blocks + blk];
                        let xs_hi = x_sc[t * x_blocks + blk + 1];
                        let sum_lo = x_sums[t * x_blocks + blk] as f32;
                        let sum_hi = x_sums[t * x_blocks + blk + 1] as f32;
                        acc += xs_lo * d1 * s_lo as f32;
                        acc += xs_hi * d2 * s_hi as f32;
                        acc -= m1 * (xs_lo * sum_lo);
                        acc -= m2 * (xs_hi * sum_hi);
                    }
                }
                out[t * rows + r] = acc;
            }
        }
        out
    };

    let cases: &[(usize, usize, usize, u32)] = &[
        (16, 128, 256, 1),
        (32, 128, 512, 1),
        (37, 130, 512, 2),
        (64, 256, 1024, 1),
        (64, 256, 1024, 2),
        (128, 128, 512, 1),
        (128, 300, 1024, 2),
    ];
    let tiles = [
        Q4kPrefillTile::T64x64,
        Q4kPrefillTile::T64x32,
        Q4kPrefillTile::T32x64,
        Q4kPrefillTile::T128x64,
    ];

    for &(batch, rows, cols, k_split) in cases {
        let mut raw_q4k = Vec::new();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let wf: Vec<f32> = (0..cols)
                .map(|c| {
                    let s = ((r as f32) * 0.13 + (c as f32) * 0.07).sin();
                    let t = ((r as f32) * 0.03 - (c as f32) * 0.11).cos();
                    s * 0.4 + t * 0.3
                })
                .collect();
            let qrow = quantize_q4_k_row(&wf).unwrap();
            dequantize_q4_k_row(&qrow, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw_q4k.extend_from_slice(&qrow);
        }
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.19).sin() * 1.3 + ((i as f32) * 0.05).cos() * 0.7)
            .collect();
        let gx = dev.create_f32(&x);
        let x_blocks = batch * cols / 32;
        let gx_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
        let gx_sc = dev.empty_f32(x_blocks);
        let gx_sums = dev.empty_u32(x_blocks);
        quantize_f32_to_q8_1_sums(&dev, &gx, &gx_qs, &gx_sc, &gx_sums, batch * cols);
        let h_xqs = dev.read_u32(&gx_qs).unwrap();
        let h_xsc = dev.read_f32(&gx_sc).unwrap();
        let h_xsums: Vec<i32> = dev
            .read_u32(&gx_sums)
            .unwrap()
            .into_iter()
            .map(|w| w as i32)
            .collect();

        // Check GPU Q8_1 sums match exact sum of GPU's own quantized bytes.
        for blk in 0..x_blocks {
            let mut s = 0i32;
            for wi in 0..8usize {
                let w = h_xqs[blk * 8 + wi];
                for b in 0..4usize {
                    s += unpack_i8(w, b);
                }
            }
            assert_eq!(s, h_xsums[blk], "Q8_1 sum mismatch at blk={blk}");
        }

        // Exact f32 dequantized matmul reference (for reporting Q8_1 error vs kernel error).
        let mut ref_f32 = vec![0.0f32; batch * rows];
        for t in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_deq[r * cols + c] * x[t * cols + c];
                }
                ref_f32[t * rows + r] = acc;
            }
        }

        for compact in [true, false] {
            let rep = if compact {
                repack_q4_k_compact(&raw_q4k, rows, cols).unwrap()
            } else {
                repack_q4_k_legacy(&raw_q4k, rows, cols).unwrap()
            };
            let g_qs = dev.create_u32(&rep.qs);
            let g_sm = dev.create_u32(&rep.scales_mins);
            let ref_q8 = cpu_q8_1_dp4a_ref(
                &rep.qs,
                &rep.scales_mins,
                compact,
                &h_xqs,
                &h_xsc,
                &h_xsums,
                batch,
                rows,
                cols,
            );
            let g_out = dev.empty_f32(batch * rows);
            let g_part = dev.empty_f32(batch * rows * (k_split as usize));

            for tile in tiles {
                let grid = q4k_prefill_grid(batch, rows, cols, tile);
                let count = CubeCount::Static(grid.n_tiles as u32, grid.m_tiles as u32, k_split);
                let dim = CubeDim::new_1d(tile.cube_dim());
                let target = if k_split > 1 { &g_part } else { &g_out };
                unsafe {
                    match tile {
                        Q4kPrefillTile::T64x64 => {
                            gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T64x32 => {
                            gemm_q4k_q8_1_dp4a_64x32_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T32x64 => {
                            gemm_q4k_q8_1_dp4a_32x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                        Q4kPrefillTile::T128x64 => {
                            gemm_q4k_q8_1_dp4a_128x64_kernel::launch_unchecked(
                                &dev.client,
                                count,
                                dim,
                                g_qs.as_vec4_arg(),
                                g_sm.as_arg(),
                                gx_qs.as_vec4_arg(),
                                gx_sc.as_arg(),
                                gx_sums.as_arg(),
                                target.as_arg(),
                                batch as u32,
                                rows as u32,
                                cols as u32,
                                k_split,
                                compact,
                            )
                        }
                    }
                }
                if k_split > 1 {
                    reduce_gemm_ksplit(&dev, target, &g_out, batch, rows, k_split);
                }
                let got = dev.read_f32(&g_out).unwrap();
                let mut max_abs = 0.0f32;
                let mut max_abs_f32 = 0.0f32;
                let mut max_rel = 0.0f32;
                let mut nan_cnt = 0usize;
                for i in 0..batch * rows {
                    if !got[i].is_finite() {
                        nan_cnt += 1;
                        continue;
                    }
                    let d = (got[i] - ref_q8[i]).abs();
                    max_abs = max_abs.max(d);
                    let denom = ref_q8[i].abs().max(1.0);
                    max_rel = max_rel.max(d / denom);
                    max_abs_f32 = max_abs_f32.max((got[i] - ref_f32[i]).abs());
                }
                eprintln!(
                    "dp4a tile={tile:?} compact={compact} M={batch} N={rows} K={cols} ks={k_split}: nan={nan_cnt} max_abs_vs_q8ref={max_abs:.6e} max_rel={max_rel:.6e} max_abs_vs_f32={max_abs_f32:.6e}"
                );
                assert_eq!(nan_cnt, 0, "NaN/Inf in output");
                assert!(
                    max_abs <= 1e-4,
                    "dp4a mismatch tile={tile:?} compact={compact} M={batch} N={rows} K={cols} ks={k_split}: max_abs={max_abs:.6e}"
                );
            }
        }
    }
}

#[test]
fn q4k_prefill_dp4a_adaptive_policy_resolution() {
    // Adaptive 15-bit DP4A is opt-in via `=adaptive` or `=3`; unset/other overrides stay off.
    for raw in [
        None,
        Some(""),
        Some("  "),
        Some("0"),
        Some("1"),
        Some("2"),
        Some("off"),
        Some("bogus"),
    ] {
        for model in [Q4kPrefillModel::Gemma4, Q4kPrefillModel::Other] {
            assert!(!resolve_q4k_prefill_dp4a_adaptive(true, model, raw));
        }
    }
    for raw in [Some("adaptive"), Some("ADAPTIVE"), Some("3")] {
        for model in [Q4kPrefillModel::Gemma4, Q4kPrefillModel::Other] {
            assert!(resolve_q4k_prefill_dp4a_adaptive(true, model, raw));
            assert!(!resolve_q4k_prefill_dp4a_adaptive(false, model, raw));
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_dp4a_adaptive_wgsl_uses_dot4_i8_packed() {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let kernel = gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel::GemmQ4kQ81Dp4aAdaptive64x64Kernel::new(
        settings,
        Arc::new(props),
        Arc::new(TargetProperties::default()),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        buf(),
        (),
        (),
        (),
        true,
    );
    let wgsl = compile_kernel_wgsl(kernel, true);
    // 512 primary Q8_hi dots + 512 sparse Q8_lo residual dots = 1024 native dot4I8Packed calls.
    assert_eq!(
        wgsl.matches("dot4I8Packed(").count(),
        1024,
        "expected 1024 native dp4a calls in adaptive 64x64 kernel"
    );
    assert!(!wgsl.contains("0x80u"), "dp4a polyfill must not be emitted");
    assert!(
        !wgsl.contains("var<private>"),
        "adaptive kernel arrays must scalarize into registers"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_dp4a_adaptive_gpu_outlier_accuracy() {
    use crate::kernels::backend::{BackendPreference, Device};
    use crate::kernels::gemm::{CubeCount, CubeDim};
    use crate::kernels::moe::quantize_f32_to_q8_1_sums;
    use dubu_core::core::{quantize_q4_k_row, repack_q4_k_compact, repack_q4_k_legacy};

    let dev = match Device::init(BackendPreference::Wgpu) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("skipping GPU test: {e}");
            return;
        }
    };
    if !dev.supports_q4k_soa_dp4a() {
        eprintln!(
            "skipping adaptive q4k_dp4a GPU test on non-Adreno device: {}",
            dev.profile.name
        );
        return;
    }

    let (batch, rows, cols) = (64usize, 128usize, 512usize);
    let mut raw_q4k = Vec::new();
    for r in 0..rows {
        let wf: Vec<f32> = (0..cols)
            .map(|c| {
                let s = ((r as f32) * 0.13 + (c as f32) * 0.07).sin();
                let t = ((r as f32) * 0.03 - (c as f32) * 0.11).cos();
                s * 0.35 + t * 0.25
            })
            .collect();
        let qrow = quantize_q4_k_row(&wf).unwrap();
        raw_q4k.extend_from_slice(&qrow);
    }

    // Gemma 4-style activation matrix: small normal values (~0.08) + one massive BOS/sink
    // & GeGLU outlier per affected row. Row width `cols = 512 > 144`, so a single spike `s`
    // has `s / RMS(row) ~= sqrt(512) ~= 22.6 >= 12.0`.
    let mut x = vec![0.0f32; batch * cols];
    for t in 0..batch {
        for c in 0..cols {
            let mut v = ((t * 17 + c * 31) as f32 * 0.11).sin() * 0.08;
            if c == 7 && (t == 0 || t % 11 == 0) {
                v = if t == 0 { 450.0 } else { 180.0 };
            }
            x[t * cols + c] = v;
        }
    }
    for t in (0..batch).step_by(11) {
        let mut sum_sq = 0.0f32;
        for c in 0..cols {
            let v = x[t * cols + c];
            sum_sq += v * v;
        }
        let rms = (sum_sq / cols as f32).sqrt();
        let spike = x[t * cols + 7];
        assert!(
            spike.abs() / rms >= 12.0,
            "spike row t={t} must reach 12x row-RMS: |x_j|/rms={}",
            spike.abs() / rms
        );
    }

    let gx = dev.create_f32(&x);
    let x_blocks = batch * cols / 32;
    let q_u32_len = (batch * cols / 4).next_multiple_of(4);
    let gx_qs = dev.empty_u32(q_u32_len);
    let gx_sc = dev.empty_f32(x_blocks);
    let gx_sums = dev.empty_u32(x_blocks);
    quantize_f32_to_q8_1_sums(&dev, &gx, &gx_qs, &gx_sc, &gx_sums, batch * cols);

    let gx_qs_hi = dev.empty_u32(q_u32_len);
    let gx_sc_hi = dev.empty_f32(x_blocks);
    let gx_sums_hi = dev.empty_u32(x_blocks);
    let gx_qs_lo = dev.empty_u32(q_u32_len);
    let gx_sc_lo = dev.empty_f32(x_blocks);
    let gx_sums_lo = dev.empty_u32(x_blocks);
    let gx_row_rms = dev.empty_f32(batch);
    let gx_out_mask = dev.empty_u32(x_blocks);
    let q_cubes = (x_blocks as u32).div_ceil(128).max(1);
    let rms_cubes = (batch as u32).div_ceil(128).max(1);
    unsafe {
        compute_q4k_activation_row_rms_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(rms_cubes, 1, 1),
            CubeDim::new_1d(128),
            gx.as_vec4_arg(),
            gx_row_rms.as_arg(),
            batch as u32,
            cols as u32,
        );
        quantize_f32_to_q8_1_adaptive_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(q_cubes, 1, 1),
            CubeDim::new_1d(128),
            gx.as_vec4_arg(),
            gx_qs_hi.as_vec4_arg(),
            gx_sc_hi.as_arg(),
            gx_sums_hi.as_arg(),
            gx_qs_lo.as_vec4_arg(),
            gx_sc_lo.as_arg(),
            gx_sums_lo.as_arg(),
            gx_row_rms.as_arg(),
            gx_out_mask.as_arg(),
            x_blocks as u32,
            cols as u32,
            6.25f32,
        );
    }

    for compact in [true, false] {
        let rep = if compact {
            repack_q4_k_compact(&raw_q4k, rows, cols).unwrap()
        } else {
            repack_q4_k_legacy(&raw_q4k, rows, cols).unwrap()
        };
        // Exact f32 reference using the repacked layout's own (d, m) scales so compact=false
        // measures activation quantization error rather than legacy f16(d*sc) scale rounding.
        let mut ref_layout = vec![0.0f32; batch * rows];
        let sb_per_row = cols / 256;
        for r in 0..rows {
            let mut w_row = vec![0.0f32; cols];
            for sb in 0..sb_per_row {
                for chunk in 0..4usize {
                    let (d1, m1, d2, m2) = if compact {
                        let rec = (r * sb_per_row + sb) * 5;
                        let meta = rep.scales_mins[rec];
                        let sw = rep.scales_mins[rec + 1 + chunk];
                        let d = half::f16::from_bits((meta & 0xFFFF) as u16).to_f32();
                        let dmin = half::f16::from_bits((meta >> 16) as u16).to_f32();
                        (
                            d * (sw & 0xFF) as f32,
                            dmin * ((sw >> 8) & 0xFF) as f32,
                            d * ((sw >> 16) & 0xFF) as f32,
                            dmin * (sw >> 24) as f32,
                        )
                    } else {
                        let base = (r * sb_per_row + sb) * 8 + chunk * 2;
                        let sm0 = rep.scales_mins[base];
                        let sm1 = rep.scales_mins[base + 1];
                        (
                            half::f16::from_bits((sm0 & 0xFFFF) as u16).to_f32(),
                            half::f16::from_bits((sm0 >> 16) as u16).to_f32(),
                            half::f16::from_bits((sm1 & 0xFFFF) as u16).to_f32(),
                            half::f16::from_bits((sm1 >> 16) as u16).to_f32(),
                        )
                    };
                    let q_base = (r * sb_per_row + sb) * 32 + chunk * 8;
                    let k_base = sb * 256 + chunk * 64;
                    for wi in 0..8usize {
                        let qw = rep.qs[q_base + wi];
                        for b in 0..4usize {
                            let lo = ((qw >> (b * 8)) & 0x0F) as f32;
                            let hi = ((qw >> (b * 8 + 4)) & 0x0F) as f32;
                            w_row[k_base + wi * 4 + b] = d1 * lo - m1;
                            w_row[k_base + 32 + wi * 4 + b] = d2 * hi - m2;
                        }
                    }
                }
            }
            for t in 0..batch {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_row[c] * x[t * cols + c];
                }
                ref_layout[t * rows + r] = acc;
            }
        }
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let g_out_single = dev.empty_f32(batch * rows);
        let g_out_adapt = dev.empty_f32(batch * rows);
        let count = CubeCount::Static(rows.div_ceil(64) as u32, batch.div_ceil(64) as u32, 1);

        unsafe {
            gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                count.clone(),
                CubeDim::new_1d(128),
                g_qs.as_vec4_arg(),
                g_sm.as_arg(),
                gx_qs.as_vec4_arg(),
                gx_sc.as_arg(),
                gx_sums.as_arg(),
                g_out_single.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                1,
                compact,
            );
            gemm_q4k_q8_1_dp4a_adaptive_64x64_kernel::launch_unchecked(
                &dev.client,
                count.clone(),
                CubeDim::new_1d(128),
                g_qs.as_vec4_arg(),
                g_sm.as_arg(),
                gx_qs_hi.as_vec4_arg(),
                gx_sc_hi.as_arg(),
                gx_sums_hi.as_arg(),
                gx_qs_lo.as_vec4_arg(),
                gx_sc_lo.as_arg(),
                gx_sums_lo.as_arg(),
                g_out_adapt.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                compact,
            );
            let side_cubes = ((batch * rows) as u32).div_ceil(128).max(1);
            q4k_dp4a_outlier_sideband_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(side_cubes, 1, 1),
                CubeDim::new_1d(128),
                g_qs.as_vec4_arg(),
                g_sm.as_arg(),
                gx.as_vec4_arg(),
                gx_out_mask.as_arg(),
                g_out_adapt.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                compact,
            );
        }

        let got_single = dev.read_f32(&g_out_single).unwrap();
        let got_adapt = dev.read_f32(&g_out_adapt).unwrap();
        let mut max_err_single = 0.0f32;
        let mut max_err_adapt = 0.0f32;
        for i in 0..batch * rows {
            assert!(
                got_adapt[i].is_finite(),
                "non-finite adaptive output at {i}"
            );
            max_err_single = max_err_single.max((got_single[i] - ref_layout[i]).abs());
            max_err_adapt = max_err_adapt.max((got_adapt[i] - ref_layout[i]).abs());
        }
        eprintln!(
            "adaptive outlier test compact={compact}: single_q8_max_err={max_err_single:.4e} adaptive_15bit_max_err={max_err_adapt:.4e} improvement={:.1}x",
            max_err_single / max_err_adapt.max(1e-9)
        );
        assert!(
            max_err_adapt < max_err_single * 0.05,
            "adaptive dual-level DP4A should slash outlier error by >20x (single={max_err_single:.4e}, adapt={max_err_adapt:.4e})"
        );
        assert!(
            max_err_adapt < 0.05,
            "adaptive dual-level DP4A max_abs={max_err_adapt:.4e} exceeded 0.05"
        );
    }
}
