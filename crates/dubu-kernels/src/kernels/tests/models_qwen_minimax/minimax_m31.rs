use super::super::common::*;
use crate::kernels::*;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row, repack_q8_0};

#[test]
fn gpu_minimax_m31_decode_opt_kernels_parity() {
    let dev = test_device();

    // 1. gemv_uprog24_full (rowquad vec4 path: rows % 4 == 0, cols % 32 == 0)
    {
        let rows = 68usize;
        let cols = 128usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let x_orig: Vec<f32> = (0..cols)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let rep = dubu_core::core::quantize_uprog24(&w, rows, cols).unwrap();
        let mut deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::core::dequantize_uprog24_row(
                &rep,
                r,
                &mut deq[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let gx = dev.create_f32(&x_orig);
        let gx_rot = dev.empty_f32(cols);
        quant::fwht_rows_block32(&dev, &gx, &gx_rot, cols);
        let gout = dev.empty_f32(rows);
        quant::gemv_uprog24_full(
            &dev,
            &dev.create_u32(&rep.plane_hi),
            &dev.create_u32(&rep.plane_lo),
            &dev.create_u32(&rep.scales),
            &gx_rot,
            &gout,
            rows,
            cols,
        );
        let got = dev.read_f32(&gout).unwrap();
        let cpu = dubu_core::core::cpu_matvec_f32(&deq, &x_orig, rows, cols, 1);
        let diff = max_abs_diff(&got, &cpu);
        assert!(diff < 5e-4, "gemv_uprog24_full vec4 diff={diff}");
    }

    // 2. gemv_f32 (vec4 batch=1 path)
    {
        let rows = 256usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + 1) % 61) as f32 - 30.0) * 0.01)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 11 + 2) % 43) as f32 - 21.0) * 0.02)
            .collect();
        let gout = dev.empty_f32(rows);
        gemv::gemv_f32(
            &dev,
            &dev.create_f32(&w),
            &dev.create_f32(&x),
            &gout,
            rows,
            cols,
            1,
        );
        let got = dev.read_f32(&gout).unwrap();
        let cpu = dubu_core::core::cpu_matvec_f32(&w, &x, rows, cols, 1);
        let diff = max_abs_diff(&got, &cpu);
        assert!(diff < 1e-4, "gemv_f32 vec4 diff={diff}");
    }

    // 3. moe_topk_sigmoid_bias (Wave32 n_experts=256 with exact tie breaking)
    {
        let batch = 2usize;
        let n_exp = 256usize;
        let k_used = 8usize;
        let mut logits: Vec<f32> = (0..batch * n_exp)
            .map(|i| ((i as f32) * 0.17).sin() * 2.0)
            .collect();
        let mut bias: Vec<f32> = (0..n_exp)
            .map(|i| ((i as f32) * 0.11).cos() * 0.3)
            .collect();
        // Force identical score ties on row 0 at experts 5, 37, 69, 197
        for &idx in &[5usize, 37, 69, 197] {
            logits[idx] = 4.25;
            bias[idx] = 0.5;
        }
        let g_idx = dev.empty_u32(batch * k_used);
        let g_w = dev.empty_f32(batch * k_used);
        moe::moe_topk_sigmoid_bias(
            &dev,
            &dev.create_f32(&logits),
            Some(&dev.create_f32(&bias)),
            &g_idx,
            &g_w,
            batch,
            n_exp,
            k_used,
            true,
            2.5,
        );
        let gpu_idx = dev.read_u32(&g_idx).unwrap();
        let gpu_w = dev.read_f32(&g_w).unwrap();
        for t in 0..batch {
            let mut pairs: Vec<(usize, f32, f32)> = (0..n_exp)
                .map(|e| {
                    let p = 1.0 / (1.0 + (-logits[t * n_exp + e]).exp());
                    (e, p + bias[e], p)
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let w_sum: f32 = pairs[..k_used].iter().map(|p| p.2).sum();
            let scale = 2.5 / w_sum.max(1e-9);
            for s in 0..k_used {
                assert_eq!(
                    gpu_idx[t * k_used + s],
                    pairs[s].0 as u32,
                    "row={t} slot={s} idx mismatch"
                );
                assert!(
                    (gpu_w[t * k_used + s] - pairs[s].2 * scale).abs() < 1e-5,
                    "row={t} slot={s} weight mismatch"
                );
            }
        }
    }

    // 4. gemv_q8_0_soa_gate_up_swiglu_oai_b1 parity vs unfused Q8_0 gate/up + SwiGLU-OAI
    if dev.supports_f16 {
        let rows = 64usize;
        let cols = 128usize;
        let alpha = 1.702f32;
        let limit = 7.0f32;
        let mk_q8 = |seed: usize| -> (GpuBuffer, GpuBuffer, usize, usize, Vec<f32>) {
            let wf: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * seed + 3) % 89) as f32 - 44.0) * 0.025)
                .collect();
            let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
            let mut deq = vec![0.0f32; rows * cols];
            let rb = DType::Q8_0.row_bytes(cols).unwrap();
            for r in 0..rows {
                let row_b = quantize_q8_0_row(&wf[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &row_b, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&row_b);
                let _ = rb;
            }
            let rep = repack_q8_0(&raw, rows, cols).unwrap();
            (
                dev.create_u32(&rep.qs),
                dev.create_u32(&rep.scales),
                cols / 4,
                rep.scales_per_row_u32,
                deq,
            )
        };
        let (g_qs, g_sc, qs_str, sc_str, g_deq) = mk_q8(17);
        let (u_qs, u_sc, _, _, u_deq) = mk_q8(29);
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q8_0_soa_gate_up_swiglu_oai_b1(
            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &gx, &gout, rows, cols, qs_str, sc_str, alpha, limit,
        );
        let got = dev.read_f32(&gout).unwrap();
        let g_cpu = dubu_core::core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
        let u_cpu = dubu_core::core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);
        let exp: Vec<f32> = g_cpu
            .iter()
            .zip(u_cpu.iter())
            .map(|(&gv, &uv)| {
                let g = gv.min(limit);
                let u = uv.clamp(-limit, limit);
                let sig = 1.0 / (1.0 + (-alpha * g).exp());
                g * sig * (u + 1.0)
            })
            .collect();
        let diff = max_abs_diff(&got, &exp);
        assert!(diff < 1e-4, "fused q8_0 gate+up+swiglu_oai diff={diff}");
    }
}
