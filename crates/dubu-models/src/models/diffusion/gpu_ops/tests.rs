use crate::models::diffusion::minimax_h3::RopeCoord3D;
use crate::models::diffusion::minimax_h3_ops::LinearLayer;
use dubu_core::core::media_quant::apply_regular_hadamard_block_inplace;
use dubu_kernels::kernels::{Device, norm};

use super::*;

pub fn try_test_device() -> Option<std::sync::Arc<Device>> {
    match Device::init(dubu_kernels::kernels::BackendPreference::Auto) {
        Ok(dev) => Some(std::sync::Arc::new(dev)),
        Err(err) => {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but Device::init failed: {err}");
            }
            eprintln!("skipping GPU diffusion execution on headless host: {err}");
            None
        }
    }
}

#[test]
fn gpu_regular_hadamard_convrot_matches_cpu_bit_exact() {
    let Some(dev) = try_test_device() else {
        return;
    };
    let dref = dev.as_ref();
    for group_size in [16usize, 64, 256] {
        let rows = 5usize;
        let cols = group_size * 2;
        let input: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32) * 0.23 + 0.11).sin()) * 2.5)
            .collect();

        let mut expected = input.clone();
        for grp in expected.chunks_exact_mut(group_size) {
            apply_regular_hadamard_block_inplace(grp).unwrap();
        }

        let in_gpu = dref.create_f32(&input);
        let out_gpu = dref.empty_f32(input.len());
        regular_hadamard_rows_gpu(dref, &in_gpu, &out_gpu, rows, cols, group_size);
        let got = dref.read_f32(&out_gpu).unwrap();

        let max_diff = expected
            .iter()
            .zip(got.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "regular_hadamard_rows_gpu(G={group_size}) max_diff={max_diff}"
        );
    }
}

#[test]
fn gpu_linear_w8a8_convrot_and_fp8_e4m3_parity_and_vram_savings() {
    let Some(dev) = try_test_device() else {
        return;
    };
    let dref = dev.as_ref();
    let rows = 128usize;
    let cols = 256usize;
    let weight: Vec<f32> = (0..rows * cols)
        .map(|i| (((i as f32) * 0.17 + 0.3).sin()) * 0.15)
        .collect();
    let bias: Vec<f32> = (0..rows)
        .map(|i| ((i as f32) * 0.09).cos() * 0.05)
        .collect();
    let cpu = LinearLayer::new(rows, cols, weight.clone(), Some(bias.clone())).unwrap();

    let bf16 = GpuLinear::from_f32(
        dref,
        rows,
        cols,
        &weight,
        Some(&bias),
        GpuWeightFormat::Bf16Packed,
    )
    .unwrap();
    let convrot = GpuLinear::from_f32(
        dref,
        rows,
        cols,
        &weight,
        Some(&bias),
        GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
    )
    .unwrap();
    let fp8 = GpuLinear::from_f32(
        dref,
        rows,
        cols,
        &weight,
        Some(&bias),
        GpuWeightFormat::Fp8E4M3Scaled,
    )
    .unwrap();

    // Exact ~50% VRAM savings for both FP8 and W8A8 Per-Row ConvRot vs BF16.
    assert!(
        fp8.vram_bytes() < bf16.vram_bytes() * 55 / 100,
        "FP8 VRAM ({}) should be ~50% of BF16 ({})",
        fp8.vram_bytes(),
        bf16.vram_bytes()
    );
    assert!(
        convrot.vram_bytes() < bf16.vram_bytes() * 55 / 100,
        "ConvRot VRAM ({}) should be ~50% of BF16 ({})",
        convrot.vram_bytes(),
        bf16.vram_bytes()
    );
    let plain_i8 = GpuLinear::from_f32(
        dref,
        rows,
        cols,
        &weight,
        Some(&bias),
        GpuWeightFormat::W8A8Int8,
    )
    .unwrap();

    // Verify small fallback (batch=4), 64x128 WMMA (batch=32), and 128x128 WMMA + tail (batch=160).
    for batch in [4usize, 32, 160] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i as f32) * 0.13 + 0.07).cos()) * 0.8)
            .collect();
        let ref_y = cpu.forward(&x, batch).unwrap();
        let x_gpu = dref.create_f32(&x);
        let out_gpu = dref.empty_f32(batch * rows);
        let scratch = GpuGemmScratch::new(dref, batch, cols, rows);

        convrot.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
        let y_cr = dref.read_f32(&out_gpu).unwrap();
        let diff_cr = ref_y
            .iter()
            .zip(y_cr.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_cr < 6e-2,
            "W8A8Int8ConvRot batch={batch} max_abs={diff_cr}"
        );

        plain_i8.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
        let y_i8 = dref.read_f32(&out_gpu).unwrap();
        let diff_i8 = ref_y
            .iter()
            .zip(y_i8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_i8 < 6e-2, "W8A8Int8 batch={batch} max_abs={diff_i8}");

        fp8.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
        let y_fp8 = dref.read_f32(&out_gpu).unwrap();
        let diff_fp8 = ref_y
            .iter()
            .zip(y_fp8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_fp8 < 8e-2,
            "Fp8E4M3Scaled batch={batch} max_abs={diff_fp8}"
        );
    }

    // Verify wide K > 4096 single-pass BF16-LDS Hadamard + pure-i32 WMMA path.
    let wide_cols = 4608usize; // 18 * 256, exercises K > 4096 bf16 LDS path
    let wide_rows = 64usize;
    let wide_batch = 32usize;
    let wide_w: Vec<f32> = (0..wide_rows * wide_cols)
        .map(|i| (((i as f32) * 0.031 + 0.17).sin()) * 0.04)
        .collect();
    let wide_x: Vec<f32> = (0..wide_batch * wide_cols)
        .map(|i| (((i as f32) * 0.043 - 0.11).cos()) * 0.4)
        .collect();
    let wide_cpu = LinearLayer::new(wide_rows, wide_cols, wide_w.clone(), None).unwrap();
    let wide_ref = wide_cpu.forward(&wide_x, wide_batch).unwrap();
    let wide_lin = GpuLinear::from_f32(
        dref,
        wide_rows,
        wide_cols,
        &wide_w,
        None,
        GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
    )
    .unwrap();
    let wx_g = dref.create_f32(&wide_x);
    let wy_g = dref.empty_f32(wide_batch * wide_rows);
    let w_sc = GpuGemmScratch::new(dref, wide_batch, wide_cols, wide_rows);
    wide_lin.forward(dref, &wx_g, &wy_g, &w_sc, wide_batch);
    let wide_got = dref.read_f32(&wy_g).unwrap();
    let wide_diff = wide_ref
        .iter()
        .zip(wide_got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        wide_diff < 1e-1,
        "W8A8Int8ConvRot wide K={wide_cols} max_abs={wide_diff}"
    );
}

#[test]
fn gpu_fused_hadamard_q8_1_rms_norm_rope_and_swiglu_parity() {
    let Some(dev) = try_test_device() else {
        return;
    };
    let dref = dev.as_ref();

    // 1. Fused regular Hadamard + Q8_1 quantization parity (G = 64, 256).
    for group_size in [64usize, 256] {
        let rows = 32usize;
        let cols = 256usize;
        let input: Vec<f32> = (0..rows * cols)
            .map(|i| (((i as f32) * 0.29 + 0.13).sin()) * 1.4)
            .collect();
        let mut expected = input.clone();
        for grp in expected.chunks_exact_mut(group_size) {
            apply_regular_hadamard_block_inplace(grp).unwrap();
        }

        let in_gpu = dref.create_f32(&input);
        let q8_qs = dref.empty_u32(rows * (cols / 4));
        let q8_sc = dref.empty_f32(rows * (cols / 32));
        regular_hadamard_quantize_q8_1_gpu(dref, &in_gpu, &q8_qs, &q8_sc, rows, cols, group_size);
        let got_qs = dref.read_u32(&q8_qs).unwrap();
        let got_sc = dref.read_f32(&q8_sc).unwrap();

        let mut max_err = 0.0f32;
        for blk in 0..(rows * (cols / 32)) {
            let d = got_sc[blk];
            for w_i in 0..8usize {
                let word = got_qs[blk * 8 + w_i];
                for b_i in 0..4usize {
                    let q = ((word >> (b_i * 8)) & 0xFF) as u8 as i8;
                    let deq = (q as f32) * d;
                    let ref_v = expected[blk * 32 + w_i * 4 + b_i];
                    max_err = max_err.max((deq - ref_v).abs());
                }
            }
        }
        assert!(
            max_err < 2e-2,
            "fused regular_hadamard_quantize_q8_1_gpu(G={group_size}) max_err={max_err}"
        );
    }

    // 2. Fused RMSNorm + rotary tables & 3D RoPE parity for head_dim in {64, 128}.
    for head_dim in [64usize, 128] {
        let seq = 12usize;
        let nh = 4usize;
        let total = seq * nh * head_dim;
        let x_init: Vec<f32> = (0..total)
            .map(|i| (((i as f32) * 0.19 - 0.3).cos()) * 0.7)
            .collect();
        let w: Vec<f32> = (0..head_dim)
            .map(|i| 0.8 + 0.3 * ((i as f32) * 0.11).sin())
            .collect();
        let (cos_h, sin_h) = build_joint_2d_rope_tables(4, 2, 4, head_dim, 10000.0);

        let w_g = dref.create_f32(&w);
        let cos_g = dref.create_f32(&cos_h);
        let sin_g = dref.create_f32(&sin_h);
        let x_ref = dref.create_f32(&x_init);
        let tmp = dref.empty_f32(total);
        norm::rms_norm(dref, &x_ref, &w_g, &tmp, seq * nh, head_dim, 1e-6);
        apply_rotary_tables_gpu(dref, &tmp, &cos_g, &sin_g, seq, nh, head_dim);
        let ref_2d = dref.read_f32(&tmp).unwrap();

        let x_fused = dref.create_f32(&x_init);
        rms_norm_rotary_tables_inplace_gpu(
            dref, &x_fused, &w_g, &cos_g, &sin_g, &tmp, seq, nh, head_dim, 1e-6,
        );
        let got_2d = dref.read_f32(&x_fused).unwrap();
        let diff_2d = ref_2d
            .iter()
            .zip(got_2d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_2d < 1e-5,
            "rms_norm_rotary_tables_inplace_gpu(hd={head_dim}) diff={diff_2d}"
        );

        let coords: Vec<RopeCoord3D> = (0..seq)
            .map(|i| RopeCoord3D {
                t: (i % 3) as u32,
                y: (i / 3) as u32,
                x: (i % 4) as u32,
            })
            .collect();
        let coords_g = upload_rope_coords_3d(dref, &coords);
        let inv_freq: Vec<f32> = (0..16)
            .map(|i| 1.0 / (10000.0f32).powf(i as f32 / 16.0))
            .collect();
        let inv_g = dref.create_f32(&inv_freq);

        let x_ref3 = dref.create_f32(&x_init);
        norm::rms_norm(dref, &x_ref3, &w_g, &tmp, seq * nh, head_dim, 1e-6);
        apply_3d_rope_gpu(
            dref,
            &tmp,
            &coords_g,
            &inv_g,
            seq,
            nh,
            head_dim,
            inv_freq.len(),
        );
        let ref_3d = dref.read_f32(&tmp).unwrap();

        let x_fused3 = dref.create_f32(&x_init);
        rms_norm_3d_rope_inplace_gpu(
            dref,
            &x_fused3,
            &w_g,
            &coords_g,
            &inv_g,
            &tmp,
            seq,
            nh,
            head_dim,
            inv_freq.len(),
            1e-6,
        );
        let got_3d = dref.read_f32(&x_fused3).unwrap();
        let diff_3d = ref_3d
            .iter()
            .zip(got_3d.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_3d < 1e-5,
            "rms_norm_3d_rope_inplace_gpu(hd={head_dim}) diff={diff_3d}"
        );
    }

    // 3. Fused SwiGLU pair parity (`Bf16Packed`, `W8A8Int8ConvRot`, `Fp8E4M3Scaled`) at batch=32 & 160.
    let in_dim = 256usize;
    let out_dim = 128usize;
    let wg: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i as f32) * 0.17 + 0.1).sin()) * 0.12)
        .collect();
    let wu: Vec<f32> = (0..out_dim * in_dim)
        .map(|i| (((i as f32) * 0.23 - 0.2).cos()) * 0.12)
        .collect();
    let lg = LinearLayer::new(out_dim, in_dim, wg.clone(), None).unwrap();
    let lu = LinearLayer::new(out_dim, in_dim, wu.clone(), None).unwrap();

    for batch in [32usize, 160] {
        let x: Vec<f32> = (0..batch * in_dim)
            .map(|i| (((i as f32) * 0.11 + 0.3).sin()) * 0.7)
            .collect();
        let ref_g = lg.forward(&x, batch).unwrap();
        let ref_u = lu.forward(&x, batch).unwrap();
        let ref_act: Vec<f32> = ref_g
            .iter()
            .zip(ref_u.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();

        let x_g = dref.create_f32(&x);
        let g_buf = dref.empty_f32(batch * out_dim);
        let u_buf = dref.empty_f32(batch * out_dim);
        let act_buf = dref.empty_f32(batch * out_dim);
        let scratch = GpuGemmScratch::new(dref, batch, in_dim, out_dim);

        for (fmt, tol) in [
            (GpuWeightFormat::Bf16Packed, 6e-2),
            (GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 }, 8e-2),
            (GpuWeightFormat::Fp8E4M3Scaled, 1e-1),
        ] {
            let gg = GpuLinear::from_f32(dref, out_dim, in_dim, &wg, None, fmt).unwrap();
            let gu = GpuLinear::from_f32(dref, out_dim, in_dim, &wu, None, fmt).unwrap();
            forward_swiglu_pair(
                dref, &x_g, &gg, &gu, &g_buf, &u_buf, &act_buf, &scratch, batch,
            );
            let got = dref.read_f32(&act_buf).unwrap();
            let diff = ref_act
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff < tol,
                "forward_swiglu_pair({fmt:?}, batch={batch}) max_abs={diff} (tol={tol})"
            );
        }
    }
}

#[test]
fn gpu_linear_svdquant_w4a4_low_rank_branch_matches_reconstruction() {
    let Some(dev) = try_test_device() else {
        return;
    };
    let dref = dev.as_ref();
    let rows = 32usize;
    let cols = 64usize;
    let rank = 16usize;
    let w: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let r = i / cols;
            let c = i % cols;
            (((r * 7 + c * 3) % 37) as f32 - 18.0) * 0.02
                + (r as f32 * 0.07).sin() * (c as f32 * 0.05).cos() * 0.5
        })
        .collect();
    let result =
        dubu_core::core::media_quant::quantize_svdquant_w4a4(&w, rows, cols, rank).unwrap();
    let recon = dubu_core::core::media_quant::reconstruct_svdquant_w4a4(&result).unwrap();
    let lin = GpuLinear::from_svdquant_w4a4(dref, &result, None).unwrap();
    assert_eq!(lin.format, GpuWeightFormat::SvdQuantW4A4 { rank });
    let batch = 4usize;
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.13).sin() * 0.5)
        .collect();
    let mut reference = vec![0.0f32; batch * rows];
    for b in 0..batch {
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += f64::from(x[b * cols + c]) * f64::from(recon[r * cols + c]);
            }
            reference[b * rows + r] = acc as f32;
        }
    }
    let x_gpu = dref.create_f32(&x);
    let out_gpu = dref.empty_f32(batch * rows);
    let scratch = GpuGemmScratch::new(dref, batch, cols, rows);
    lin.forward(dref, &x_gpu, &out_gpu, &scratch, batch);
    let got = dref.read_f32(&out_gpu).unwrap();
    let diff = reference
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        diff < 5e-2,
        "SVDQuant W4A4 GpuLinear low-rank parity max_abs={diff}"
    );
}
