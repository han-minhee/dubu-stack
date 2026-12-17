#![allow(
    clippy::manual_is_multiple_of,
    clippy::assign_op_pattern,
    clippy::manual_clamp,
    clippy::unnecessary_cast
)]

pub mod activation;
pub mod attention;
pub mod backend;
pub mod deltanet;
pub mod embedding;
pub mod fp16_util;
pub mod gemm;
pub mod gemv;
pub mod hyperconn;
pub mod indexer;
pub mod lora;
pub mod moe;
pub mod norm;
pub mod rope;
pub mod sampling;
pub mod shortconv;
pub mod uma_quant_kernels;
pub mod uma_quant_v3_kernels;

pub use backend::{
    BackendPreference, GpuBuffer, GpuWeightBudgetGuard, KernelError, Result, UmaDevice,
};

use cubecl::prelude::*;

#[cube(launch_unchecked)]
fn stream_copy_vec4_kernel(
    src: &[Vector<f32, Const<4>>],
    dst: &mut [Vector<f32, Const<4>>],
    n_vec4: u32,
) {
    let idx = ABSOLUTE_POS as usize;
    if idx < (n_vec4 as usize) {
        dst[idx] = src[idx];
    }
}

#[cube(launch_unchecked)]
fn stream_read_vec4_kernel(
    src: &[Vector<f32, Const<4>>],
    out: &mut [f32],
    n_vec4: u32,
    cubes_x: u32,
) {
    let tid = ABSOLUTE_POS as usize;
    let total_threads = (CUBE_COUNT_X * CUBE_COUNT_Y * CUBE_DIM_X) as usize;
    let n = n_vec4 as usize;
    let mut acc = Vector::<f32, Const<4>>::new(0.0f32);
    let mut i = tid;
    while i < n {
        acc = acc + src[i];
        i += total_threads;
    }
    let lane_sum =
        acc.extract(0usize) + acc.extract(1usize) + acc.extract(2usize) + acc.extract(3usize);
    let wg_sum = plane_sum(lane_sum);
    let wg_id = (CUBE_POS_Y * cubes_x + CUBE_POS_X) as usize;
    let n_planes = (CUBE_DIM_X / PLANE_DIM) as usize;
    if UNIT_POS_PLANE == 0u32 {
        out[wg_id * n_planes + (PLANE_POS as usize)] = wg_sum;
    }
}

/// Measure pure DRAM copy bandwidth (`src -> dst`, `2 * len * 4` bytes moved).
pub fn stream_copy_vec4(dev: &UmaDevice, src: &GpuBuffer, dst: &GpuBuffer, len_f32: usize) {
    let n_vec4 = (len_f32 / 4) as u32;
    let wg = 256u32;
    let total_cubes = n_vec4.div_ceil(wg).max(1);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    unsafe {
        stream_copy_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_vec4_arg(),
            dst.as_vec4_arg(),
            n_vec4,
        );
    }
    dev.record_launch();
}

/// Measure pure DRAM read bandwidth (`src` -> tiny partial sums, `len * 4` bytes read).
pub fn stream_read_vec4(dev: &UmaDevice, src: &GpuBuffer, scratch: &GpuBuffer, len_f32: usize) {
    let n_vec4 = (len_f32 / 4) as u32;
    let wg = 256u32
        .max(dev.profile.plane_dim)
        .min(dev.max_units_per_cube);
    let total_cubes = (n_vec4 / 4).div_ceil(wg).clamp(1, 8192);
    let cubes_x = total_cubes.min(65535);
    let cubes_y = total_cubes.div_ceil(cubes_x);
    unsafe {
        stream_read_vec4_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(cubes_x, cubes_y, 1),
            CubeDim::new_1d(wg),
            src.as_vec4_arg(),
            scratch.as_arg(),
            n_vec4,
            cubes_x,
        );
    }
    dev.record_launch();
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::{
        DType, dequantize_q5_k_row, dequantize_repacked_q5_k_row, dequantize_repacked_q6_k_row,
        dequantize_row, f32_to_f16_bits, quantize_q4_0_row, quantize_q4_k_row, quantize_q8_0_row,
        repack_q4_0, repack_q4_k, repack_q5_k, repack_q6_k, repack_q8_0,
    };

    fn test_device() -> UmaDevice {
        UmaDevice::init(BackendPreference::Auto)
            .expect("GPU/Compute device required for dubu-kernels tests")
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn packed_frontier_experts_match_cpu() {
        let dev = test_device();
        let (batch, h, width, k) = (2, 512, 96, 2);
        let x: Vec<_> = (0..batch * h)
            .map(|i| (i as f32 * 0.731).sin() * 0.3)
            .collect();
        let idx = [1u32, 0, 0, 1];
        let weights = [0.75, 0.25, 0.4, 0.6];
        let input = dev.create_f32(&x);
        let indices = dev.create_u32(&idx);
        let mix = dev.create_f32(&weights);
        let act = dev.empty_f32(batch * k * width);
        let output = dev.empty_f32(batch * h);
        let matrix = |dt: DType, rows: usize, cols: usize, seed: u32| {
            let bytes = dt.row_bytes(cols).unwrap();
            let mut raw = vec![0; rows * bytes];
            let mut decoded = vec![0.0; rows * cols];
            let mut state = seed;
            for block in raw.chunks_exact_mut(dt.block_bytes()) {
                for b in &mut *block {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    *b = (state >> 24) as u8;
                }
                let scale = if dt == DType::Q5_K { 0.0003 } else { 0.002 };
                block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                if matches!(dt, DType::Q5_K | DType::Q5_1) {
                    block[2..4].copy_from_slice(&half::f16::from_f32(-0.01).to_le_bytes());
                }
            }
            for (src, dst) in raw.chunks_exact(bytes).zip(decoded.chunks_exact_mut(cols)) {
                dequantize_row(dt, src, dst).unwrap();
            }
            (dev.create_u32_from_bytes(&raw), decoded)
        };
        let dot = |row: &[f32], x: &[f32]| row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
        for down in [DType::IQ4_NL, DType::Q5_1, DType::Q8_0] {
            let flash = down == DType::IQ4_NL;
            let dt = if flash { DType::IQ3_XXS } else { DType::Q5_K };
            let (gate, g) = matrix(dt, if flash { 2 } else { 4 } * width, h, 17);
            let (up, u) = matrix(dt, 2 * width, h, 29);
            let (proj, d) = matrix(down, 2 * h, width, 41);
            if flash {
                moe::moe_stage1_ggml_raw(
                    &dev, &gate, dt, &up, dt, &input, &indices, &act, batch, h, width, k,
                );
            } else {
                moe::inkling_gate_up(
                    &dev, &gate, &input, &indices, &act, batch, h, width, k, 2.0, 3.0,
                );
            }
            moe::moe_stage2_ggml_raw(
                &dev, &proj, down, &act, &indices, &mix, &output, batch, h, width, k,
            );
            let got_act = dev.read_f32(&act).unwrap();
            let got = dev.read_f32(&output).unwrap();
            let mut expected = vec![0.0; batch * h];
            let mut acts = vec![0.0; batch * k * width];
            for (pick, &e) in idx.iter().enumerate() {
                let t = pick / k;
                let xr = &x[t * h..(t + 1) * h];
                let a = &mut acts[pick * width..(pick + 1) * width];
                for (r, y) in a.iter_mut().enumerate() {
                    let offset = (e as usize * width * if flash { 1 } else { 2 } + r) * h;
                    let gate = dot(&g[offset..offset + h], xr);
                    let sig = 1.0 / (1.0 + (-gate).exp());
                    *y = if flash {
                        gate * sig * dot(&u[offset..offset + h], xr)
                    } else {
                        let j = offset + width * h;
                        2.0 * (gate / 2.0).tanh() * sig * 3.0 * (dot(&g[j..j + h], xr) / 3.0).tanh()
                    };
                }
                for r in 0..h {
                    let j = (e as usize * h + r) * width;
                    expected[t * h + r] += weights[pick] * dot(&d[j..j + width], a);
                }
            }
            for (actual, reference) in [(&got_act, &acts), (&got, &expected)] {
                assert!(actual.iter().all(|v| v.is_finite()));
                let error = max_abs_diff(actual, reference);
                assert!(error < 0.001, "{dt:?}/{down:?} error {error}");
            }
        }
    }

    #[test]
    fn gpu_rms_norm_and_fused_add() {
        let dev = test_device();
        let rows = 3;
        let cols = 512;
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin())
            .collect();
        let delta: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.023).cos() * 0.5)
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.8 + 0.4 * ((i as f32) * 0.01).sin())
            .collect();

        let gx = dev.create_f32(&x);
        let gw = dev.create_f32(&w);
        let gout = dev.empty_f32(rows * cols);
        norm::rms_norm(&dev, &gx, &gw, &gout, rows, cols, eps);
        let gpu_out = dev.read_f32(&gout).unwrap();

        for r in 0..rows {
            let slice = &x[r * cols..(r + 1) * cols];
            let ss: f32 = slice.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            let expected: Vec<f32> = slice
                .iter()
                .zip(w.iter())
                .map(|(v, wt)| v * inv * wt)
                .collect();
            let err = max_abs_diff(&gpu_out[r * cols..(r + 1) * cols], &expected);
            assert!(err < 1e-4, "rms_norm err={err}");
        }

        let gres = dev.create_f32(&x);
        let gdelta = dev.create_f32(&delta);
        let gnormed = dev.empty_f32(rows * cols);
        norm::fused_add_rms_norm(&dev, &gres, &gdelta, &gw, &gnormed, rows, cols, eps);
        let gpu_res = dev.read_f32(&gres).unwrap();
        let gpu_normed = dev.read_f32(&gnormed).unwrap();
        for r in 0..rows {
            let sum_row: Vec<f32> = x[r * cols..(r + 1) * cols]
                .iter()
                .zip(delta[r * cols..(r + 1) * cols].iter())
                .map(|(a, b)| a + b)
                .collect();
            let ss: f32 = sum_row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + eps).sqrt();
            let expected: Vec<f32> = sum_row
                .iter()
                .zip(w.iter())
                .map(|(v, wt)| v * inv * wt)
                .collect();
            assert!(max_abs_diff(&gpu_res[r * cols..(r + 1) * cols], &sum_row) < 1e-5);
            assert!(max_abs_diff(&gpu_normed[r * cols..(r + 1) * cols], &expected) < 1e-4);
        }
    }

    #[test]
    fn gpu_fused_swiglu_and_softmax() {
        let dev = test_device();
        let n = 512;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - 256.0) * 0.02).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).cos()).collect();
        let g_gate = dev.create_f32(&gate);
        let g_up = dev.create_f32(&up);
        let g_out = dev.empty_f32(n);
        activation::fused_swiglu(&dev, &g_gate, &g_up, &g_out, n);
        let gpu_out = dev.read_f32(&g_out).unwrap();
        let cpu_out: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        assert!(max_abs_diff(&gpu_out, &cpu_out) < 1e-4);

        // Pack -> unpack BF16 pairs roundtrip
        let bf16_buf = dev.empty_u32(n / 2);
        let rt_buf = dev.empty_f32(n);
        uma_quant_kernels::pack_f32_to_bf16_u32(&dev, &g_gate, &bf16_buf, n);
        uma_quant_kernels::unpack_bf16_u32_to_f32(&dev, &bf16_buf, &rt_buf, n);
        let gpu_rt = dev.read_f32(&rt_buf).unwrap();
        assert!(max_abs_diff(&gpu_rt, &gate) < 5e-2);

        let g_sm = dev.empty_f32(n);
        activation::softmax_rows(&dev, &g_gate, &g_sm, 2, 256);
        let gpu_sm = dev.read_f32(&g_sm).unwrap();
        for r in 0..2 {
            let row = &gate[r * 256..(r + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let expected: Vec<f32> = exps.iter().map(|e| e / sum).collect();
            assert!(max_abs_diff(&gpu_sm[r * 256..(r + 1) * 256], &expected) < 1e-5);
        }
    }

    #[test]
    fn gpu_gemv_all_dtypes_and_ksplit() {
        let dev = test_device();
        let rows = 32;
        let cols = 512;
        let batch = 3;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.011).sin() * 0.7)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.5)
            .collect();

        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);

        // 1. F32 GEMV
        let gw_f32 = dev.create_f32(&w_f32);
        gemv::gemv_f32(&dev, &gw_f32, &gx, &gout, rows, cols, batch);
        let gpu_f32 = dev.read_f32(&gout).unwrap();
        let mut cpu_f32 = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_f32[b * rows + r] = w_f32[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        assert!(max_abs_diff(&gpu_f32, &cpu_f32) < 1e-3, "f32 gemv mismatch");

        // 2. F16 packed GEMV
        let w_f16_u32: Vec<u32> = w_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (f32_to_f16_bits(c[0]) as u32) | ((f32_to_f16_bits(c[1]) as u32) << 16))
            .collect();
        let gw_f16 = dev.create_u32(&w_f16_u32);
        gemv::gemv_f16_packed(&dev, &gw_f16, &gx, &gout, rows, cols, batch);
        let gpu_f16 = dev.read_f32(&gout).unwrap();
        assert!(max_abs_diff(&gpu_f16, &cpu_f32) < 5e-2, "f16 gemv mismatch");

        // 3. Q4_K Direct vs Q4_K SoA (ksplit=1 and ksplit=2)
        let mut raw_q4k = Vec::new();
        for r in 0..rows {
            raw_q4k
                .extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq_q4k = vec![0.0f32; rows * cols];
        let rb = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_K,
                &raw_q4k[r * rb..(r + 1) * rb],
                &mut deq_q4k[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let mut cpu_q4k = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_q4k[b * rows + r] = deq_q4k[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }

        let g_raw_q4k = dev.create_u32_from_bytes(&raw_q4k);
        gemv::gemv_q4k_direct(&dev, &g_raw_q4k, &gx, &gout, rows, cols, batch);
        let gpu_direct = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_direct, &cpu_q4k) < 5e-2,
            "q4k direct mismatch: {}",
            max_abs_diff(&gpu_direct, &cpu_q4k)
        );

        let rep_q4k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let g_qs = dev.create_u32(&rep_q4k.qs);
        let g_sm = dev.create_u32(&rep_q4k.scales_mins);
        gemv::gemv_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, batch, 1);
        let gpu_soa1 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_soa1, &cpu_q4k) < 5e-2,
            "q4k soa ksplit=1 mismatch"
        );
        gemv::gemv_q4k_soa_row_pair(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols, batch);
        let gpu_rp = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_rp, &cpu_q4k) < 5e-2,
            "q4k soa row-pair mismatch: {}",
            max_abs_diff(&gpu_rp, &cpu_q4k)
        );

        let partial = dev.empty_f32(batch * rows * 2);
        gemv::gemv_q4k_soa(
            &dev,
            &g_qs,
            &g_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            batch,
            2,
        );
        let gpu_soa2 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_soa2, &cpu_q4k) < 5e-2,
            "q4k soa ksplit=2 mismatch"
        );

        // 4. Q8_0 SoA and Q4_0 SoA GEMV
        let mut raw_q8 = Vec::new();
        let mut raw_q4_0 = Vec::new();
        for r in 0..rows {
            raw_q8.extend_from_slice(&quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
            raw_q4_0
                .extend_from_slice(&quantize_q4_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let rep8 = repack_q8_0(&raw_q8, rows, cols).unwrap();
        let g8_q = dev.create_u32(&rep8.qs);
        let g8_s = dev.create_u32(&rep8.scales);
        gemv::gemv_q8_0_soa(
            &dev,
            &g8_q,
            &g8_s,
            &gx,
            &gout,
            rows,
            cols,
            rep8.scales_per_row_u32,
            batch,
        );
        let gpu_q8 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q8, &cpu_f32) < 0.25,
            "q8_0 soa gemv mismatch"
        );

        let rep4 = repack_q4_0(&raw_q4_0, rows, cols).unwrap();
        let g4_q = dev.create_u32(&rep4.qs);
        let g4_s = dev.create_u32(&rep4.scales);
        gemv::gemv_q4_0_soa(
            &dev,
            &g4_q,
            &g4_s,
            &gx,
            &gout,
            rows,
            cols,
            rep4.scales_per_row_u32,
            batch,
        );
        let gpu_q4_0 = dev.read_f32(&gout).unwrap();
        assert!(
            max_abs_diff(&gpu_q4_0, &cpu_f32) < 1.0,
            "q4_0 soa gemv mismatch"
        );
    }

    #[test]
    fn gpu_gemm_prefill_matches_cpu() {
        let dev = test_device();
        let batch = 20;
        let rows = 36;
        let cols = 256;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.019).cos() * 0.6)
            .collect();
        let mut raw_q4k = Vec::new();
        for r in 0..rows {
            raw_q4k
                .extend_from_slice(&quantize_q4_k_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let mut deq = vec![0.0f32; rows * cols];
        let rb = DType::Q4_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_row(
                DType::Q4_K,
                &raw_q4k[r * rb..(r + 1) * rb],
                &mut deq[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let mut cpu_out = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                cpu_out[b * rows + r] = deq[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x[b * cols..(b + 1) * cols].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }

        let rep = repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(batch * rows);
        gemm::gemm_q4k_soa(&dev, &g_qs, &g_sm, &gx, &gout, batch, rows, cols);
        let gpu_out = dev.read_f32(&gout).unwrap();
        assert!(max_abs_diff(&gpu_out, &cpu_out) < 5e-2);

        // Non-multiple-of-32 Q4_0 and Q8_0 SoA 32x32x32 prefill GEMM parity check
        let b2 = 35usize;
        let r2 = 67usize;
        let c2 = 128usize;
        let w2: Vec<f32> = (0..r2 * c2)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let x2: Vec<f32> = (0..b2 * c2)
            .map(|i| ((i as f32) * 0.023).cos() * 0.7)
            .collect();
        let gx2 = dev.create_f32(&x2);

        let mut raw_q4 = Vec::new();
        let mut raw_q8 = Vec::new();
        for r in 0..r2 {
            let row = &w2[r * c2..(r + 1) * c2];
            raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
            raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
        }

        let mut deq4 = vec![0.0f32; r2 * c2];
        let rb4 = DType::Q4_0.row_bytes(c2).unwrap();
        for r in 0..r2 {
            dequantize_row(
                DType::Q4_0,
                &raw_q4[r * rb4..(r + 1) * rb4],
                &mut deq4[r * c2..(r + 1) * c2],
            )
            .unwrap();
        }
        let mut cpu4 = vec![0.0f32; b2 * r2];
        for b in 0..b2 {
            for r in 0..r2 {
                cpu4[b * r2 + r] = deq4[r * c2..(r + 1) * c2]
                    .iter()
                    .zip(x2[b * c2..(b + 1) * c2].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let rep4 = repack_q4_0(&raw_q4, r2, c2).unwrap();
        let gqs4 = dev.create_u32(&rep4.qs);
        let gsc4 = dev.create_u32(&rep4.scales);
        let go4 = dev.empty_f32(b2 * r2);
        gemm::gemm_q4_0_soa(
            &dev,
            &gqs4,
            &gsc4,
            &gx2,
            &go4,
            b2,
            r2,
            c2,
            rep4.scales_per_row_u32,
        );
        let go4_diff = max_abs_diff(&dev.read_f32(&go4).unwrap(), &cpu4);
        assert!(go4_diff < 1e-1, "gemm_q4_0_soa max_abs_diff={go4_diff}");

        let mut deq8 = vec![0.0f32; r2 * c2];
        let rb8 = DType::Q8_0.row_bytes(c2).unwrap();
        for r in 0..r2 {
            dequantize_row(
                DType::Q8_0,
                &raw_q8[r * rb8..(r + 1) * rb8],
                &mut deq8[r * c2..(r + 1) * c2],
            )
            .unwrap();
        }
        let mut cpu8 = vec![0.0f32; b2 * r2];
        for b in 0..b2 {
            for r in 0..r2 {
                cpu8[b * r2 + r] = deq8[r * c2..(r + 1) * c2]
                    .iter()
                    .zip(x2[b * c2..(b + 1) * c2].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let rep8 = repack_q8_0(&raw_q8, r2, c2).unwrap();
        let gqs8 = dev.create_u32(&rep8.qs);
        let gsc8 = dev.create_u32(&rep8.scales);
        let go8 = dev.empty_f32(b2 * r2);
        gemm::gemm_q8_0_soa(
            &dev,
            &gqs8,
            &gsc8,
            &gx2,
            &go8,
            b2,
            r2,
            c2,
            rep8.scales_per_row_u32,
        );
        assert!(max_abs_diff(&dev.read_f32(&go8).unwrap(), &cpu8) < 5e-2);

        // Odd >64 boundary test for 64x64x32 F16Packed, Q4_0, and Q8_0 prefill GEMM
        let b3 = 67usize;
        let r3 = 131usize;
        let c3 = 128usize;
        let w3: Vec<f32> = (0..r3 * c3)
            .map(|i| ((i as f32) * 0.011).cos() * 0.4)
            .collect();
        let x3: Vec<f32> = (0..b3 * c3)
            .map(|i| ((i as f32) * 0.019).sin() * 0.6)
            .collect();
        let gx3 = dev.create_f32(&x3);
        let mut packed_f16 = Vec::with_capacity(r3 * (c3 / 2));
        let mut w3_f16 = vec![0.0f32; r3 * c3];
        for i in 0..(r3 * c3 / 2) {
            let b0 = f32_to_f16_bits(w3[i * 2]);
            let b1 = f32_to_f16_bits(w3[i * 2 + 1]);
            packed_f16.push((b0 as u32) | ((b1 as u32) << 16));
            w3_f16[i * 2] = half::f16::from_bits(b0).to_f32();
            w3_f16[i * 2 + 1] = half::f16::from_bits(b1).to_f32();
        }
        let mut cpu_f16 = vec![0.0f32; b3 * r3];
        for b in 0..b3 {
            for r in 0..r3 {
                cpu_f16[b * r3 + r] = w3_f16[r * c3..(r + 1) * c3]
                    .iter()
                    .zip(x3[b * c3..(b + 1) * c3].iter())
                    .map(|(a, c)| a * c)
                    .sum();
            }
        }
        let gf16 = dev.create_u32(&packed_f16);
        let go_f16 = dev.empty_f32(b3 * r3);
        gemm::gemm_f16_packed(&dev, &gf16, &gx3, &go_f16, b3, r3, c3);
        let f16_diff = max_abs_diff(&dev.read_f32(&go_f16).unwrap(), &cpu_f16);
        assert!(f16_diff < 1e-1, "gemm_f16_packed max_abs_diff={f16_diff}");

        // Exercise WMMA 64x128x64 tile sizes + non-multiple tail rows/batches.
        for &(bt, rt, ct) in &[(16usize, 128usize, 64usize), (20usize, 140usize, 128usize)] {
            let wt: Vec<f32> = (0..rt * ct)
                .map(|i| ((i as f32) * 0.013).sin() * 0.3)
                .collect();
            let xt: Vec<f32> = (0..bt * ct)
                .map(|i| ((i as f32) * 0.017).cos() * 0.5)
                .collect();
            let mut packed_wt = Vec::with_capacity(rt * (ct / 2));
            let mut wt_f16 = vec![0.0f32; rt * ct];
            for i in 0..(rt * ct / 2) {
                let h0 = f32_to_f16_bits(wt[i * 2]);
                let h1 = f32_to_f16_bits(wt[i * 2 + 1]);
                packed_wt.push((h0 as u32) | ((h1 as u32) << 16));
                wt_f16[i * 2] = half::f16::from_bits(h0).to_f32();
                wt_f16[i * 2 + 1] = half::f16::from_bits(h1).to_f32();
            }
            let mut cpu_wt = vec![0.0f32; bt * rt];
            for b in 0..bt {
                for r in 0..rt {
                    cpu_wt[b * rt + r] = wt_f16[r * ct..(r + 1) * ct]
                        .iter()
                        .zip(xt[b * ct..(b + 1) * ct].iter())
                        .map(|(a, c)| a * c)
                        .sum();
                }
            }
            let gwt = dev.create_u32(&packed_wt);
            let gxt = dev.create_f32(&xt);
            let got = dev.empty_f32(bt * rt);
            gemm::gemm_f16_packed(&dev, &gwt, &gxt, &got, bt, rt, ct);
            let td = max_abs_diff(&dev.read_f32(&got).unwrap(), &cpu_wt);
            assert!(
                td < 2e-1,
                "gemm_f16_packed ({bt},{rt},{ct}) max_abs_diff={td}"
            );
        }

        // gemm_bf16_packed parity (both tiled %32==0 path and fallback cols=48 path)
        for &(bb, rr, cc) in &[(20usize, 64usize, 64usize), (20usize, 64usize, 48usize)] {
            let wb: Vec<f32> = (0..rr * cc)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let xb: Vec<f32> = (0..bb * cc)
                .map(|i| ((i as f32) * 0.023).cos() * 0.5)
                .collect();
            let mut packed_bf16 = Vec::with_capacity(rr * (cc / 2));
            let mut wb_q = vec![0.0f32; rr * cc];
            for i in 0..(rr * cc / 2) {
                let h0 = half::bf16::from_f32(wb[i * 2]);
                let h1 = half::bf16::from_f32(wb[i * 2 + 1]);
                packed_bf16.push((h0.to_bits() as u32) | ((h1.to_bits() as u32) << 16));
                wb_q[i * 2] = h0.to_f32();
                wb_q[i * 2 + 1] = h1.to_f32();
            }
            let cpu_bf = dubu_core::cpu_matvec_f32(&wb_q, &xb, rr, cc, bb);
            let gwb = dev.create_u32(&packed_bf16);
            let gxb = dev.create_f32(&xb);
            let gob = dev.empty_f32(bb * rr);
            gemm::gemm_bf16_packed(&dev, &gwb, &gxb, &gob, bb, rr, cc);
            let bf_diff = max_abs_diff(&dev.read_f32(&gob).unwrap(), &cpu_bf);
            assert!(
                bf_diff < 1e-1,
                "gemm_bf16_packed b={bb} r={rr} c={cc} diff={bf_diff}"
            );
        }
    }

    #[test]
    fn gpu_rope_kv_and_flash_attention_f16_and_q8() {
        let dev = test_device();
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let block_size = 16usize;
        let batch = 3usize;

        for kv_q8 in [false, true] {
            let row_stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let cache_words = 2 * block_size * n_kv_heads * row_stride_u32;
            let k_cache = dev.empty_u32(cache_words);
            let v_cache = dev.empty_u32(cache_words);
            let block_table = dev.create_u32(&[0, 1]);

            let q_data: Vec<f32> = (0..batch * n_heads * head_dim)
                .map(|i| ((i as f32) * 0.03).sin() * 0.5)
                .collect();
            let k_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.05).cos() * 0.5)
                .collect();
            let v_data: Vec<f32> = (0..batch * n_kv_heads * head_dim)
                .map(|i| ((i as f32) * 0.07).sin() * 0.4)
                .collect();

            let gq = dev.create_f32(&q_data);
            let gk = dev.create_f32(&k_data);
            let gv = dev.create_f32(&v_data);
            let gout = dev.empty_f32(batch * n_heads * head_dim);

            rope::fused_rope_kv_write(
                &dev,
                &gq,
                &gk,
                &gv,
                None,
                None,
                &block_table,
                &k_cache,
                &v_cache,
                0,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                10000.0,
                1e-6,
                true,
                kv_q8,
            );

            attention::flash_attention(
                &dev,
                &gq,
                &block_table,
                &k_cache,
                &v_cache,
                &gout,
                0,
                batch,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                row_stride_u32,
                kv_q8,
            );

            let gpu_attn = dev.read_f32(&gout).unwrap();
            let q_rot = dev.read_f32(&gq).unwrap();
            let k_rot = dev.read_f32(&gk).unwrap();

            // CPU causal GQA attention over exact rotated Q/K and V
            let scale = 1.0 / (head_dim as f32).sqrt();
            let gqa = n_heads / n_kv_heads;
            let mut cpu_attn = vec![0.0f32; batch * n_heads * head_dim];
            for b in 0..batch {
                for h in 0..n_heads {
                    let kv_h = h / gqa;
                    let qh = &q_rot[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                    let mut scores = Vec::with_capacity(b + 1);
                    for t in 0..=b {
                        let kh = &k_rot[(t * n_kv_heads + kv_h) * head_dim
                            ..(t * n_kv_heads + kv_h + 1) * head_dim];
                        let s: f32 =
                            qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                        scores.push(s);
                    }
                    let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..head_dim {
                        let mut acc = 0.0f32;
                        for (t, &e) in exps.iter().enumerate() {
                            acc += (e / sum) * v_data[(t * n_kv_heads + kv_h) * head_dim + d];
                        }
                        cpu_attn[(b * n_heads + h) * head_dim + d] = acc;
                    }
                }
            }
            let tol = if kv_q8 { 2e-2 } else { 2e-3 };
            let err = max_abs_diff(&gpu_attn, &cpu_attn);
            assert!(err < tol, "flash_attention kv_q8={kv_q8} err={err}");
        }

        // Prefill Q-tiled multi-plane FlashAttention parity (`batch=20, head_dim=256`, F16 & Q8_0 + SWA)
        {
            let p_batch = 20usize;
            let p_nh = 4usize;
            let p_nkv = 2usize;
            let p_hd = 256usize;
            let p_bs = 16usize;
            for (kv_q8, window_size) in [(false, 0usize), (true, 8usize)] {
                let row_stride_u32 = if kv_q8 { (p_hd / 32) * 9 } else { p_hd / 2 };
                let cache_words = 2 * p_bs * p_nkv * row_stride_u32;
                let k_cache = dev.empty_u32(cache_words);
                let v_cache = dev.empty_u32(cache_words);
                let block_table = dev.create_u32(&[0, 1]);

                let q_data: Vec<f32> = (0..p_batch * p_nh * p_hd)
                    .map(|i| ((i as f32) * 0.023).sin() * 0.35)
                    .collect();
                let k_data: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                    .map(|i| ((i as f32) * 0.037).cos() * 0.35)
                    .collect();
                let v_data: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                    .map(|i| ((i as f32) * 0.053).sin() * 0.4)
                    .collect();

                let gq = dev.create_f32(&q_data);
                let gk = dev.create_f32(&k_data);
                let gv = dev.create_f32(&v_data);
                let gout = dev.empty_f32(p_batch * p_nh * p_hd);

                rope::fused_rope_kv_write(
                    &dev,
                    &gq,
                    &gk,
                    &gv,
                    None,
                    None,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    0,
                    p_batch,
                    p_nh,
                    p_nkv,
                    p_hd,
                    p_bs,
                    row_stride_u32,
                    10000.0,
                    1e-6,
                    true,
                    kv_q8,
                );

                let scale = 1.0 / (p_hd as f32).sqrt();
                attention::flash_attention_ex(
                    &dev,
                    &gq,
                    &block_table,
                    &k_cache,
                    &v_cache,
                    &gout,
                    0,
                    p_batch,
                    p_nh,
                    p_nkv,
                    p_hd,
                    p_bs,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size,
                        sinks: None,
                    },
                );

                let gpu_attn = dev.read_f32(&gout).unwrap();
                let q_rot = dev.read_f32(&gq).unwrap();
                let k_rot = dev.read_f32(&gk).unwrap();
                let gqa = p_nh / p_nkv;
                let mut cpu_attn = vec![0.0f32; p_batch * p_nh * p_hd];
                for b in 0..p_batch {
                    let t_s = if window_size > 0 && (b + 1) > window_size {
                        b + 1 - window_size
                    } else {
                        0
                    };
                    for h in 0..p_nh {
                        let kv_h = h / gqa;
                        let qh = &q_rot[(b * p_nh + h) * p_hd..(b * p_nh + h + 1) * p_hd];
                        let mut scores = Vec::with_capacity(b + 1 - t_s);
                        for t in t_s..=b {
                            let kh =
                                &k_rot[(t * p_nkv + kv_h) * p_hd..(t * p_nkv + kv_h + 1) * p_hd];
                            let s: f32 =
                                qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale;
                            scores.push(s);
                        }
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        for d in 0..p_hd {
                            let mut acc = 0.0f32;
                            for (idx_t, t) in (t_s..=b).enumerate() {
                                acc += (exps[idx_t] / sum) * v_data[(t * p_nkv + kv_h) * p_hd + d];
                            }
                            cpu_attn[(b * p_nh + h) * p_hd + d] = acc;
                        }
                    }
                }
                let tol = if kv_q8 { 2e-2 } else { 2e-3 };
                let err = max_abs_diff(&gpu_attn, &cpu_attn);
                assert!(
                    err < tol,
                    "flash_attention_prefill_tiled kv_q8={kv_q8} err={err}"
                );
            }
        }

        // GQA-pair Split-KV FlashDecoding + fused Q8_1 decode output (`hd=256`, `kv_len=24` & `80`)
        if dev.plane_size_min >= 8
            && matches!(256usize / (4 * dev.plane_size_min as usize), 1 | 2 | 4)
            && 256usize.is_multiple_of(4 * dev.plane_size_min as usize)
        {
            let d_nh = 4usize;
            let d_nkv = 2usize;
            let d_hd = 256usize;
            let d_bs = 16usize;
            for kv_len in [24usize, 80usize] {
                for kv_q8 in [false, true] {
                    let n_blocks = kv_len.div_ceil(d_bs);
                    let row_stride_u32 = if kv_q8 { (d_hd / 32) * 9 } else { d_hd / 2 };
                    let cache_words = n_blocks * d_bs * d_nkv * row_stride_u32;
                    let k_cache = dev.empty_u32(cache_words);
                    let v_cache = dev.empty_u32(cache_words);
                    let bt_vec: Vec<u32> = (0..n_blocks as u32).collect();
                    let block_table = dev.create_u32(&bt_vec);

                    let q_last: Vec<f32> = (0..d_nh * d_hd)
                        .map(|i| ((i as f32) * 0.031).sin() * 0.35)
                        .collect();
                    let k_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                        .map(|i| ((i as f32) * 0.041).cos() * 0.35)
                        .collect();
                    let v_hist: Vec<f32> = (0..kv_len * d_nkv * d_hd)
                        .map(|i| ((i as f32) * 0.059).sin() * 0.4)
                        .collect();

                    let gq = dev.create_f32(&q_last);
                    let gk = dev.create_f32(&k_hist);
                    let gv = dev.create_f32(&v_hist);
                    rope::kv_write_only(
                        &dev,
                        &gk,
                        &gv,
                        &block_table,
                        &k_cache,
                        &v_cache,
                        0,
                        kv_len,
                        d_nkv,
                        d_hd,
                        d_bs,
                        row_stride_u32,
                        kv_q8,
                    );

                    let scale = 1.0 / (d_hd as f32).sqrt();
                    let gqa = d_nh / d_nkv;
                    let mut cpu_attn = vec![0.0f32; d_nh * d_hd];
                    for h in 0..d_nh {
                        let kv_h = h / gqa;
                        let qh = &q_last[h * d_hd..(h + 1) * d_hd];
                        let mut scores = Vec::with_capacity(kv_len);
                        for t in 0..kv_len {
                            let kh =
                                &k_hist[(t * d_nkv + kv_h) * d_hd..(t * d_nkv + kv_h + 1) * d_hd];
                            scores.push(
                                qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>() * scale,
                            );
                        }
                        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                        let sum: f32 = exps.iter().sum();
                        for d in 0..d_hd {
                            let mut acc = 0.0f32;
                            for (t, &e) in exps.iter().enumerate() {
                                acc += (e / sum) * v_hist[(t * d_nkv + kv_h) * d_hd + d];
                            }
                            cpu_attn[h * d_hd + d] = acc;
                        }
                    }

                    let split_buf = dev.empty_f32(8 * d_nh * (d_hd + 2));
                    let gout_f32 = dev.empty_f32(d_nh * d_hd);
                    attention::flash_attention_ex_with_split(
                        &dev,
                        &gq,
                        &block_table,
                        &k_cache,
                        &v_cache,
                        &gout_f32,
                        Some(&split_buf),
                        kv_len - 1,
                        1,
                        d_nh,
                        d_nkv,
                        d_hd,
                        d_bs,
                        row_stride_u32,
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                    let gpu_f32 = dev.read_f32(&gout_f32).unwrap();
                    let f32_tol = if kv_q8 { 2e-2 } else { 2e-3 };
                    let f32_err = max_abs_diff(&gpu_f32, &cpu_attn);
                    assert!(
                        f32_err < f32_tol,
                        "decode split_pair kv_len={kv_len} kv_q8={kv_q8} err={f32_err}"
                    );

                    let out_qs = dev.empty_u32((d_nh * d_hd) / 4);
                    let out_scales = dev.empty_f32((d_nh * d_hd) / 32);
                    let ok = attention::flash_attention_decode_q8_1(
                        &dev,
                        &gq,
                        &block_table,
                        &k_cache,
                        &v_cache,
                        &out_qs,
                        &out_scales,
                        Some(&split_buf),
                        kv_len - 1,
                        d_nh,
                        d_nkv,
                        d_hd,
                        d_bs,
                        row_stride_u32,
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size: 0,
                            sinks: None,
                        },
                    );
                    assert!(
                        ok,
                        "flash_attention_decode_q8_1 unexpectedly returned false"
                    );
                    let qs_host = dev.read_u32(&out_qs).unwrap();
                    let sc_host = dev.read_f32(&out_scales).unwrap();
                    let mut deq = vec![0.0f32; d_nh * d_hd];
                    for blk in 0..((d_nh * d_hd) / 32) {
                        let d = sc_host[blk];
                        for w in 0..8 {
                            let packed = qs_host[blk * 8 + w];
                            for bi in 0..4 {
                                let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                                deq[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                            }
                        }
                    }
                    let q8_tol = if kv_q8 { 3e-2 } else { 2e-2 };
                    let q8_err = max_abs_diff(&deq, &cpu_attn);
                    assert!(
                        q8_err < q8_tol,
                        "flash_attention_decode_q8_1 kv_len={kv_len} kv_q8={kv_q8} err={q8_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_embedding_and_argmax() {
        let dev = test_device();
        let vocab = 128usize;
        let hidden = 256usize;
        let mut table = Vec::with_capacity(vocab * hidden);
        for i in 0..vocab * hidden {
            table.push(((i as f32) * 0.021).sin());
        }
        let g_table = dev.create_f32(&table);
        let g_toks = dev.create_u32(&[5, 42]);
        let g_out = dev.empty_f32(2 * hidden);
        embedding::embedding_f32(&dev, &g_table, &g_toks, &g_out, 2, hidden);
        let gpu_emb = dev.read_f32(&g_out).unwrap();
        assert!(max_abs_diff(&gpu_emb[..hidden], &table[5 * hidden..6 * hidden]) < 1e-6);
        assert!(max_abs_diff(&gpu_emb[hidden..], &table[42 * hidden..43 * hidden]) < 1e-6);

        let mut logits = vec![-1.0f32; 1024];
        logits[777] = 9.5;
        let g_logits = dev.create_f32(&logits);
        let g_idx = dev.empty_u32(1);
        sampling::argmax_f32(&dev, &g_logits, &g_idx, logits.len());
        let idx = dev.read_u32(&g_idx).unwrap();
        assert_eq!(idx[0], 777);

        // Two-stage parallel batched argmax over large vocab rows
        let v_len = 65_537usize;
        let batch_n = 3usize;
        let mut b_logits = vec![-5.0f32; batch_n * v_len];
        let expected_ids = [12_345u32, 65_536u32, 3u32];
        for (r, &eid) in expected_ids.iter().enumerate() {
            b_logits[r * v_len + (eid as usize)] = 12.5;
        }
        let g_blogits = dev.create_f32(&b_logits);
        let s1_v = dev.empty_f32(batch_n * sampling::ARGMAX_MAX_STAGE1_CUBES);
        let s1_i = dev.empty_u32(batch_n * sampling::ARGMAX_MAX_STAGE1_CUBES);
        let g_bout = dev.empty_u32(batch_n);
        sampling::argmax_f32_batch_with_scratch(
            &dev, &g_blogits, &s1_v, &s1_i, &g_bout, batch_n, v_len,
        );
        assert_eq!(dev.read_u32(&g_bout).unwrap(), expected_ids);

        // GPU Gumbel-max sampling should concentrate heavily on dominant logit
        let mut sharp = vec![-30.0f32; v_len];
        sharp[42_000] = 20.0;
        let g_sharp = dev.create_f32(&sharp);
        let g_out1 = dev.empty_u32(1);
        sampling::sample_gumbel_argmax_f32(
            &dev, &g_sharp, &s1_v, &s1_i, &g_out1, v_len, 0.8, 12345,
        );
        assert_eq!(dev.read_u32(&g_out1).unwrap()[0], 42_000);

        // Atomic-free candidate filter extracts exact subset >= max_logit - window
        let mut sparse = vec![-40.0f32; v_len];
        sparse[17] = 10.0;
        sparse[32_001] = 8.0;
        sparse[65_500] = 5.0;
        let g_sparse = dev.create_f32(&sparse);
        let max_pair = dev.empty_u32(2);
        let wg_c = dev.empty_u32(64);
        let wg_o = dev.empty_u32(64);
        let c_tot = dev.empty_u32(1);
        let c_ids = dev.empty_u32(128);
        let c_vals = dev.empty_f32(128);
        let cnt = sampling::filter_top_candidates_f32(
            &dev, &g_sparse, &s1_v, &s1_i, &max_pair, &wg_c, &wg_o, &c_tot, &c_ids, &c_vals, v_len,
            6.0,
        )
        .unwrap()
        .expect("should fit in 128 cands");
        assert_eq!(cnt, 3);
        let got_ids = dev.read_u32(&c_ids).unwrap();
        let mut sorted_ids = got_ids[..cnt].to_vec();
        sorted_ids.sort_unstable();
        assert_eq!(sorted_ids, vec![17, 32_001, 65_500]);
    }

    #[test]
    fn gpu_frontier_activations_and_norms() {
        let dev = test_device();
        let n = 128usize;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) - 64.0) * 0.08).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 2.5).collect();
        let gg = dev.create_f32(&gate);
        let gu = dev.create_f32(&up);
        let gout = dev.empty_f32(n);

        // GeGLU
        activation::fused_geglu(&dev, &gg, &gu, &gout, n);
        let gpu_geglu = dev.read_f32(&gout).unwrap();
        let cpu_geglu: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let t = (0.797_884_6_f32 * (g + 0.044715 * g * g * g)).tanh();
                0.5 * g * (1.0 + t) * u
            })
            .collect();
        assert!(max_abs_diff(&gpu_geglu, &cpu_geglu) < 1e-4);

        // SwiGLU-OAI
        activation::fused_swiglu_oai(&dev, &gg, &gu, &gout, n, 1.702, 7.0);
        let gpu_oai = dev.read_f32(&gout).unwrap();
        let cpu_oai: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let gc = g.min(7.0);
                let uc = u.clamp(-7.0, 7.0);
                gc * (1.0 / (1.0 + (-1.702 * gc).exp())) * (uc + 1.0)
            })
            .collect();
        assert!(max_abs_diff(&gpu_oai, &cpu_oai) < 1e-4);

        // SiTU
        activation::fused_situ(&dev, &gg, &gu, &gout, n, 2.0, 3.0);
        let gpu_situ = dev.read_f32(&gout).unwrap();
        let cpu_situ: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let sig = 1.0 / (1.0 + (-g).exp());
                let act = 2.0 * (g / 2.0).tanh() * sig;
                let uu = 3.0 * (u / 3.0).tanh();
                act * uu
            })
            .collect();
        assert!(max_abs_diff(&gpu_situ, &cpu_situ) < 1e-4);

        // Softcap
        let gsc = dev.create_f32(&gate);
        activation::softcap_tanh(&dev, &gsc, n, 30.0);
        let gpu_sc = dev.read_f32(&gsc).unwrap();
        let cpu_sc: Vec<f32> = gate.iter().map(|&v| 30.0 * (v / 30.0).tanh()).collect();
        assert!(max_abs_diff(&gpu_sc, &cpu_sc) < 1e-4);

        // Weightless RMSNorm, L2 norm, L2 clip, Gated RMSNorm (rows=4, cols=32)
        let rows = 4;
        let cols = 32;
        let eps = 1e-6f32;
        let scale: Vec<f32> = (0..cols).map(|i| 0.5 + (i as f32) * 0.03).collect();
        let gscale = dev.create_f32(&scale);

        norm::rms_norm_no_weight(&dev, &gg, &gout, rows, cols, eps);
        let gpu_rmsnw = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() / cols as f32 + eps).sqrt();
            let cpu: Vec<f32> = row.iter().map(|&x| x * inv).collect();
            assert!(max_abs_diff(&gpu_rmsnw[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::l2_norm_rows(&dev, &gg, &gout, rows, cols, eps);
        let gpu_l2 = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            let cpu: Vec<f32> = row.iter().map(|&x| x * inv).collect();
            assert!(max_abs_diff(&gpu_l2[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::l2_clip_rows(&dev, &gg, Some(&gscale), &gout, rows, cols, 5.0, eps);
        let gpu_clip = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let nrm = (row.iter().map(|x| x * x).sum::<f32>() + eps).sqrt();
            let cf = (5.0 / nrm).min(1.0);
            let cpu: Vec<f32> = row
                .iter()
                .zip(scale.iter())
                .map(|(&x, &s)| x * s * cf)
                .collect();
            assert!(max_abs_diff(&gpu_clip[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }

        norm::gated_rms_norm(&dev, &gg, &gscale, &gu, &gout, rows, cols, eps);
        let gpu_grm = dev.read_f32(&gout).unwrap();
        for r in 0..rows {
            let row = &gate[r * cols..(r + 1) * cols];
            let urow = &up[r * cols..(r + 1) * cols];
            let inv = 1.0 / (row.iter().map(|x| x * x).sum::<f32>() / cols as f32 + eps).sqrt();
            let cpu: Vec<f32> = (0..cols)
                .map(|c| {
                    let z = urow[c];
                    row[c] * inv * scale[c] * (z / (1.0 + (-z).exp()))
                })
                .collect();
            assert!(max_abs_diff(&gpu_grm[r * cols..(r + 1) * cols], &cpu) < 1e-4);
        }
    }

    #[test]
    fn gpu_frontier_rope_variants() {
        let dev = test_device();
        let batch = 2;
        let n_heads = 2;
        let head_dim = 16;
        let rot_dim = 8;
        let rope_offset = 4;
        let pos_start = 3;
        let x: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let freqs = vec![1.0f32, 3.0, 9.0, 27.0];
        let gfreqs = dev.create_f32(&freqs);

        // Apply forward offset + custom frequency NeoX RoPE, then apply inverse (`derope`) -> must recover original!
        let gbuf = dev.create_f32(&x);
        let mut cfg = rope::RopeConfig::standard(head_dim, 10000.0, true);
        cfg.rot_dim = rot_dim;
        cfg.rope_offset = rope_offset;
        cfg.custom_freqs = Some(&gfreqs);
        rope::rope_apply_inplace(&dev, &gbuf, pos_start, batch, n_heads, head_dim, cfg);
        let after_fwd = dev.read_f32(&gbuf).unwrap();
        // Verify unrotated dims [0..4] and [12..16] are completely unchanged and rotated dims match base_freq / ff
        for b in 0..batch {
            let pos = (pos_start + b) as f32;
            for h in 0..n_heads {
                let off = (b * n_heads + h) * head_dim;
                assert!(max_abs_diff(&after_fwd[off..off + 4], &x[off..off + 4]) < 1e-6);
                assert!(
                    max_abs_diff(&after_fwd[off + 12..off + 16], &x[off + 12..off + 16]) < 1e-6
                );
                let half_r = rot_dim / 2;
                for p in 0..half_r {
                    let freq = 10000.0f32.powf(-2.0 * (p as f32) / (rot_dim as f32)) / freqs[p];
                    let ang = pos * freq;
                    let x0 = x[off + rope_offset + p];
                    let x1 = x[off + rope_offset + p + half_r];
                    assert!(
                        (after_fwd[off + rope_offset + p] - (x0 * ang.cos() - x1 * ang.sin()))
                            .abs()
                            < 1e-5
                    );
                    assert!(
                        (after_fwd[off + rope_offset + p + half_r]
                            - (x0 * ang.sin() + x1 * ang.cos()))
                        .abs()
                            < 1e-5
                    );
                }
            }
        }
        cfg.inverse = true;
        rope::rope_apply_inplace(&dev, &gbuf, pos_start, batch, n_heads, head_dim, cfg);
        let roundtrip = dev.read_f32(&gbuf).unwrap();
        assert!(max_abs_diff(&roundtrip, &x) < 1e-5);
    }

    #[test]
    fn gpu_frontier_attention_variants() {
        let dev = test_device();
        let seq_len = 6usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 32usize;
        let block_size = 4usize;
        let row_stride_u32 = head_dim / 2;

        let k_data: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.09).cos() * 0.5)
            .collect();
        let v_data: Vec<f32> = (0..seq_len * n_kv_heads * head_dim)
            .map(|i| ((i as f32) * 0.14).sin() * 0.6)
            .collect();
        let q_data: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.17).sin() * 0.5)
            .collect();

        let n_blocks = seq_len.div_ceil(block_size);
        let gk = dev.create_f32(&k_data);
        let gv = dev.create_f32(&v_data);
        let gq = dev.create_f32(&q_data);
        let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
        let gkc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let gvc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
        let gout = dev.empty_f32(seq_len * n_heads * head_dim);

        rope::kv_write_only(
            &dev,
            &gk,
            &gv,
            &gbt,
            &gkc,
            &gvc,
            0,
            seq_len,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
        );

        // 1. SWA (window=3) + attention sinks + scale=1.0
        let sinks = vec![0.1f32, -0.3, 0.5, 0.0];
        let gsinks = dev.create_f32(&sinks);
        attention::flash_attention_ex(
            &dev,
            &gq,
            &gbt,
            &gkc,
            &gvc,
            &gout,
            0,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
            attention::AttnConfig {
                scale: 1.0,
                window_size: 3,
                sinks: Some(&gsinks),
            },
        );
        let gpu_swa = dev.read_f32(&gout).unwrap();
        let gqa = n_heads / n_kv_heads;
        for b in 0..seq_len {
            let t0 = (b + 1).saturating_sub(3);
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q_data[(b * n_heads + h) * head_dim..(b * n_heads + h + 1) * head_dim];
                let mut sc = Vec::new();
                for t in t0..=b {
                    let kh = &k_data
                        [(t * n_kv_heads + kvh) * head_dim..(t * n_kv_heads + kvh + 1) * head_dim];
                    sc.push(qh.iter().zip(kh.iter()).map(|(a, c)| a * c).sum::<f32>());
                }
                let mx = sc.iter().copied().fold(sinks[h], f32::max);
                let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let denom = (sinks[h] - mx).exp() + exps.iter().sum::<f32>();
                for d in 0..head_dim {
                    let mut acc = 0.0;
                    for (idx_t, t) in (t0..=b).enumerate() {
                        acc +=
                            (exps[idx_t] / denom) * v_data[(t * n_kv_heads + kvh) * head_dim + d];
                    }
                    let got = gpu_swa[(b * n_heads + h) * head_dim + d];
                    assert!(
                        (got - acc).abs() < 2e-3,
                        "swa+sink err={}",
                        (got - acc).abs()
                    );
                }
            }
        }

        // 2. Sparse FlashAttention (selecting tokens [0, 2, 4] for last token)
        let last_q = dev.create_f32(&q_data[(seq_len - 1) * n_heads * head_dim..]);
        let gsel = dev.create_u32(&[0, 2, 4, 5]);
        let gcnt = dev.create_u32(&[4]);
        let gsout = dev.empty_f32(n_heads * head_dim);
        attention::sparse_flash_attention(
            &dev,
            &last_q,
            &gbt,
            &gkc,
            &gvc,
            &gsel,
            &gcnt,
            &gsout,
            1,
            n_heads,
            n_kv_heads,
            1,
            head_dim,
            block_size,
            row_stride_u32,
            4,
            false,
            attention::AttnConfig::standard(head_dim),
        );
        let gpu_sp = dev.read_f32(&gsout).unwrap();
        let scale = 1.0 / (head_dim as f32).sqrt();
        for h in 0..n_heads {
            let kvh = h / gqa;
            let qh = &q_data[((seq_len - 1) * n_heads + h) * head_dim..];
            let sel = [0usize, 2, 4, 5];
            let sc: Vec<f32> = sel
                .iter()
                .map(|&t| {
                    let kh = &k_data[(t * n_kv_heads + kvh) * head_dim..];
                    qh.iter()
                        .zip(kh.iter())
                        .take(head_dim)
                        .map(|(a, c)| a * c)
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let expected: f32 = sel
                    .iter()
                    .enumerate()
                    .map(|(i, &t)| (exps[i] / sum) * v_data[(t * n_kv_heads + kvh) * head_dim + d])
                    .sum();
                assert!((gpu_sp[h * head_dim + d] - expected).abs() < 2e-3);
            }
        }

        // 2b. Sparse FlashAttention (head_dim=256 plane64 wave path, Q8_0 KV)
        {
            let hd256 = 256usize;
            let n_h2 = 4usize;
            let n_kv2 = 2usize;
            let seq2 = 6usize;
            let q2: Vec<f32> = (0..n_h2 * hd256)
                .map(|i| ((i as f32) * 0.037).sin() * 0.5)
                .collect();
            let k2: Vec<f32> = (0..seq2 * n_kv2 * hd256)
                .map(|i| ((i as f32) * 0.053).cos() * 0.6)
                .collect();
            let v2: Vec<f32> = (0..seq2 * n_kv2 * hd256)
                .map(|i| ((i as f32) * 0.071).sin() * 0.4)
                .collect();
            let pack_q8 = |src: &[f32]| -> Vec<u32> {
                let mut words = Vec::with_capacity((src.len() / 32) * 9);
                for blk in src.as_chunks::<32>().0 {
                    let amax = blk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                    let f16d = half::f16::from_f32(d);
                    let d_rt = f16d.to_f32();
                    words.push(f16d.to_bits() as u32);
                    for g in 0..8 {
                        let mut w = 0u32;
                        for b in 0..4 {
                            let qv = (blk[g * 4 + b] / d_rt).round().clamp(-127.0, 127.0) as i8;
                            w |= ((qv as u8) as u32) << (b * 8);
                        }
                        words.push(w);
                    }
                }
                words
            };
            let k2_q8 = pack_q8(&k2);
            let v2_q8 = pack_q8(&v2);
            let rs2 = (hd256 / 32) * 9;
            let gq2 = dev.create_f32(&q2);
            let gkc2 = dev.create_u32(&k2_q8);
            let gvc2 = dev.create_u32(&v2_q8);
            let gbt2 = dev.create_u32(&[0u32]);
            let gsel2 = dev.create_u32(&[0, 1, 3, 5]);
            let gcnt2 = dev.create_u32(&[4]);
            let gsout2 = dev.empty_f32(n_h2 * hd256);
            attention::sparse_flash_attention(
                &dev,
                &gq2,
                &gbt2,
                &gkc2,
                &gvc2,
                &gsel2,
                &gcnt2,
                &gsout2,
                1,
                n_h2,
                n_kv2,
                1,
                hd256,
                16,
                rs2,
                4,
                true,
                attention::AttnConfig::standard(hd256),
            );
            let got2 = dev.read_f32(&gsout2).unwrap();
            let s2 = 1.0 / (hd256 as f32).sqrt();
            let gqa2 = n_h2 / n_kv2;
            for h in 0..n_h2 {
                let kvh = h / gqa2;
                let qh = &q2[h * hd256..(h + 1) * hd256];
                let sel = [0usize, 1, 3, 5];
                let sc: Vec<f32> = sel
                    .iter()
                    .map(|&t| {
                        let kh = &k2[(t * n_kv2 + kvh) * hd256..];
                        qh.iter()
                            .zip(kh.iter())
                            .take(hd256)
                            .map(|(a, c)| a * c)
                            .sum::<f32>()
                            * s2
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = sc.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hd256 {
                    let expected: f32 = sel
                        .iter()
                        .enumerate()
                        .map(|(i, &t)| (exps[i] / sum) * v2[(t * n_kv2 + kvh) * hd256 + d])
                        .sum();
                    assert!(
                        (got2[h * hd256 + d] - expected).abs() < 2e-2,
                        "sparse hd256 mismatch at h={h} d={d}: got={} expected={expected}",
                        got2[h * hd256 + d]
                    );
                }
            }
        }

        // 3. RelPos FlashAttention (NoPE + relative-position bias + zero sink)
        let n_rel = 4usize;
        let rel_extent = 5usize; // rel_bias rows = 4 (distances 0..4)
        let rel_q: Vec<f32> = (0..seq_len * n_heads * n_rel)
            .map(|i| ((i as f32) * 0.2).cos() * 0.3)
            .collect();
        let rel_bias: Vec<f32> = (0..(rel_extent - 1) * n_rel)
            .map(|i| ((i as f32) * 0.15).sin() * 0.4)
            .collect();
        let q_sinks: Vec<f32> = (0..seq_len * n_heads).map(|i| (i as f32) * 0.05).collect();
        let grel = dev.create_f32(&rel_q);
        let grel_b = dev.create_f32(&rel_bias);
        let gqsinks = dev.create_f32(&q_sinks);
        attention::relpos_flash_attention(
            &dev,
            &gq,
            &grel,
            &grel_b,
            &gqsinks,
            &gbt,
            &gkc,
            &gvc,
            &gout,
            0,
            seq_len,
            n_heads,
            n_kv_heads,
            head_dim,
            n_rel,
            rel_extent,
            block_size,
            row_stride_u32,
            0,
            scale,
            false,
        );
        let gpu_rel = dev.read_f32(&gout).unwrap();
        for b in 0..seq_len {
            for h in 0..n_heads {
                let kvh = h / gqa;
                let qh = &q_data[(b * n_heads + h) * head_dim..];
                let rh = &rel_q[(b * n_heads + h) * n_rel..];
                let sb = q_sinks[b * n_heads + h];
                let sc: Vec<f32> = (0..=b)
                    .map(|t| {
                        let kh = &k_data[(t * n_kv_heads + kvh) * head_dim..];
                        let qk = qh
                            .iter()
                            .zip(kh.iter())
                            .take(head_dim)
                            .map(|(a, c)| a * c)
                            .sum::<f32>()
                            * scale;
                        let dist = b - t;
                        let rb = if dist < rel_extent - 1 {
                            (0..n_rel).map(|r| rh[r] * rel_bias[dist * n_rel + r]).sum()
                        } else {
                            0.0
                        };
                        qk + rb - sb
                    })
                    .collect();
                let mx = sc.iter().copied().fold(0.0f32, f32::max);
                let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                let denom = (0.0 - mx).exp() + exps.iter().sum::<f32>();
                for d in 0..head_dim {
                    let expected: f32 = (0..=b)
                        .map(|t| (exps[t] / denom) * v_data[(t * n_kv_heads + kvh) * head_dim + d])
                        .sum();
                    assert!((gpu_rel[(b * n_heads + h) * head_dim + d] - expected).abs() < 2e-3);
                }
            }
        }

        // 4. RelPos Split-KV decode parity (`kv_len` in {256, 1024}, full & SWA, F16 & Q8 KV)
        for &hd_split in &[64usize, 128] {
            let nh_s = 4usize;
            let nkv_s = 2usize;
            let n_rel_s = 16usize;
            let ext_s = 300usize;
            let bsize_s = 16usize;
            let kv_len_s = 1024usize;
            let n_blocks_s = kv_len_s.div_ceil(bsize_s);
            let q_s: Vec<f32> = (0..nh_s * hd_split)
                .map(|i| ((i as f32) * 0.11).sin() * 0.4)
                .collect();
            let rel_s: Vec<f32> = (0..nh_s * n_rel_s)
                .map(|i| ((i as f32) * 0.17).cos() * 0.3)
                .collect();
            let rb_s: Vec<f32> = (0..(ext_s - 1) * n_rel_s)
                .map(|i| ((i as f32) * 0.09).sin() * 0.25)
                .collect();
            let sink_s: Vec<f32> = (0..nh_s).map(|i| (i as f32) * 0.07).collect();
            let k_s: Vec<f32> = (0..kv_len_s * nkv_s * hd_split)
                .map(|i| ((i as f32) * 0.037).sin() * 0.5)
                .collect();
            let v_s: Vec<f32> = (0..kv_len_s * nkv_s * hd_split)
                .map(|i| ((i as f32) * 0.053).cos() * 0.5)
                .collect();
            let bt_s: Vec<u32> = (0..n_blocks_s as u32).collect();
            let gq_s = dev.create_f32(&q_s);
            let grel_s = dev.create_f32(&rel_s);
            let grb_s = dev.create_f32(&rb_s);
            let gsink_s = dev.create_f32(&sink_s);
            let gbt_s = dev.create_u32(&bt_s);
            let gsplit = dev.empty_f32(32 * nh_s * (hd_split + 2));
            let gout_ref = dev.empty_f32(nh_s * hd_split);
            let gout_sp = dev.empty_f32(nh_s * hd_split);
            let scale_s = 1.0f32 / (hd_split as f32).sqrt();

            for &kv_q8 in &[false, true] {
                let stride_u32 = if kv_q8 {
                    (hd_split / 32) * 9
                } else {
                    hd_split / 2
                };
                let total_rows = n_blocks_s * bsize_s * nkv_s;
                let mut kc_u32 = vec![0u32; total_rows * stride_u32];
                let mut vc_u32 = vec![0u32; total_rows * stride_u32];
                for t in 0..kv_len_s {
                    for kvh in 0..nkv_s {
                        let rb = (t * nkv_s + kvh) * stride_u32;
                        let sb = (t * nkv_s + kvh) * hd_split;
                        if kv_q8 {
                            for sub in 0..(hd_split / 32) {
                                let dk = &k_s[sb + sub * 32..sb + (sub + 1) * 32];
                                let dv = &v_s[sb + sub * 32..sb + (sub + 1) * 32];
                                let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                                let av = dv.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                                let sk = ak / 127.0;
                                let sv = av / 127.0;
                                kc_u32[rb + sub * 9] = f32_to_f16_bits(sk) as u32;
                                vc_u32[rb + sub * 9] = f32_to_f16_bits(sv) as u32;
                                let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                                let iv = if av > 0.0 { 127.0 / av } else { 0.0 };
                                for w in 0..8 {
                                    let mut pk = 0u32;
                                    let mut pv = 0u32;
                                    for bi in 0..4 {
                                        let qk = (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0)
                                            as i32
                                            as i8
                                            as u8;
                                        let qv = (dv[w * 4 + bi] * iv).round().clamp(-127.0, 127.0)
                                            as i32
                                            as i8
                                            as u8;
                                        pk |= (qk as u32) << (bi * 8);
                                        pv |= (qv as u32) << (bi * 8);
                                    }
                                    kc_u32[rb + sub * 9 + 1 + w] = pk;
                                    vc_u32[rb + sub * 9 + 1 + w] = pv;
                                }
                            }
                        } else {
                            for w in 0..(hd_split / 2) {
                                kc_u32[rb + w] = (f32_to_f16_bits(k_s[sb + w * 2]) as u32)
                                    | ((f32_to_f16_bits(k_s[sb + w * 2 + 1]) as u32) << 16);
                                vc_u32[rb + w] = (f32_to_f16_bits(v_s[sb + w * 2]) as u32)
                                    | ((f32_to_f16_bits(v_s[sb + w * 2 + 1]) as u32) << 16);
                            }
                        }
                    }
                }
                let gkc_s = dev.create_u32(&kc_u32);
                let gvc_s = dev.create_u32(&vc_u32);

                for &(pos_s, win_s) in &[(255usize, 0usize), (1023, 0), (1023, 256)] {
                    attention::relpos_flash_attention(
                        &dev, &gq_s, &grel_s, &grb_s, &gsink_s, &gbt_s, &gkc_s, &gvc_s, &gout_ref,
                        pos_s, 1, nh_s, nkv_s, hd_split, n_rel_s, ext_s, bsize_s, stride_u32,
                        win_s, scale_s, kv_q8,
                    );
                    attention::relpos_flash_attention_with_split(
                        &dev,
                        &gq_s,
                        &grel_s,
                        &grb_s,
                        &gsink_s,
                        &gbt_s,
                        &gkc_s,
                        &gvc_s,
                        &gout_sp,
                        Some(&gsplit),
                        pos_s,
                        1,
                        nh_s,
                        nkv_s,
                        hd_split,
                        n_rel_s,
                        ext_s,
                        bsize_s,
                        stride_u32,
                        win_s,
                        scale_s,
                        kv_q8,
                    );
                    let r_ref = dev.read_f32(&gout_ref).unwrap();
                    let r_sp = dev.read_f32(&gout_sp).unwrap();
                    let diff = max_abs_diff(&r_ref, &r_sp);
                    assert!(
                        diff < 2e-3,
                        "relpos split_kv diff={diff} hd={hd_split} kv_q8={kv_q8} pos={pos_s} win={win_s}"
                    );
                }
            }

            // 5. RelPos zero-barrier plane prefill parity (`batch = 16`, F16 & Q8 KV)
            let b_pre = 16usize;
            let qp_s: Vec<f32> = (0..b_pre * nh_s * hd_split)
                .map(|i| ((i as f32) * 0.13).sin() * 0.35)
                .collect();
            let rp_s: Vec<f32> = (0..b_pre * nh_s * n_rel_s)
                .map(|i| ((i as f32) * 0.19).cos() * 0.25)
                .collect();
            let sp_s: Vec<f32> = (0..b_pre * nh_s).map(|i| (i as f32) * 0.03).collect();
            let gqp = dev.create_f32(&qp_s);
            let grp = dev.create_f32(&rp_s);
            let gsp = dev.create_f32(&sp_s);
            let gout_pre = dev.empty_f32(b_pre * nh_s * hd_split);
            for &kv_q8_p in &[false, true] {
                let stride_p = if kv_q8_p {
                    (hd_split / 32) * 9
                } else {
                    hd_split / 2
                };
                let total_rows = n_blocks_s * bsize_s * nkv_s;
                let mut kc_p = vec![0u32; total_rows * stride_p];
                let mut vc_p = vec![0u32; total_rows * stride_p];
                let mut k_deq_p = vec![0.0f32; total_rows * hd_split];
                let mut v_deq_p = vec![0.0f32; total_rows * hd_split];
                for t in 0..(b_pre + 64) {
                    for kvh in 0..nkv_s {
                        let rb = (t * nkv_s + kvh) * stride_p;
                        let sb = (t * nkv_s + kvh) * hd_split;
                        if kv_q8_p {
                            for sub in 0..(hd_split / 32) {
                                let dk = &k_s[sb + sub * 32..sb + (sub + 1) * 32];
                                let dv = &v_s[sb + sub * 32..sb + (sub + 1) * 32];
                                let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                                let av = dv.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                                let sk = half::f16::from_f32(ak / 127.0).to_f32();
                                let sv = half::f16::from_f32(av / 127.0).to_f32();
                                kc_p[rb + sub * 9] = f32_to_f16_bits(ak / 127.0) as u32;
                                vc_p[rb + sub * 9] = f32_to_f16_bits(av / 127.0) as u32;
                                let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                                let iv = if av > 0.0 { 127.0 / av } else { 0.0 };
                                for w in 0..8 {
                                    let mut pk = 0u32;
                                    let mut pv = 0u32;
                                    for bi in 0..4 {
                                        let qk = (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0)
                                            as i32
                                            as i8;
                                        let qv = (dv[w * 4 + bi] * iv).round().clamp(-127.0, 127.0)
                                            as i32
                                            as i8;
                                        k_deq_p[sb + sub * 32 + w * 4 + bi] = (qk as f32) * sk;
                                        v_deq_p[sb + sub * 32 + w * 4 + bi] = (qv as f32) * sv;
                                        pk |= ((qk as u8) as u32) << (bi * 8);
                                        pv |= ((qv as u8) as u32) << (bi * 8);
                                    }
                                    kc_p[rb + sub * 9 + 1 + w] = pk;
                                    vc_p[rb + sub * 9 + 1 + w] = pv;
                                }
                            }
                        } else {
                            for w in 0..(hd_split / 2) {
                                let k0b = f32_to_f16_bits(k_s[sb + w * 2]);
                                let k1b = f32_to_f16_bits(k_s[sb + w * 2 + 1]);
                                let v0b = f32_to_f16_bits(v_s[sb + w * 2]);
                                let v1b = f32_to_f16_bits(v_s[sb + w * 2 + 1]);
                                k_deq_p[sb + w * 2] = half::f16::from_bits(k0b).to_f32();
                                k_deq_p[sb + w * 2 + 1] = half::f16::from_bits(k1b).to_f32();
                                v_deq_p[sb + w * 2] = half::f16::from_bits(v0b).to_f32();
                                v_deq_p[sb + w * 2 + 1] = half::f16::from_bits(v1b).to_f32();
                                kc_p[rb + w] = (k0b as u32) | ((k1b as u32) << 16);
                                vc_p[rb + w] = (v0b as u32) | ((v1b as u32) << 16);
                            }
                        }
                    }
                }
                let gkc_p = dev.create_u32(&kc_p);
                let gvc_p = dev.create_u32(&vc_p);
                let pos_start_p = 48usize;
                attention::relpos_flash_attention_with_split(
                    &dev,
                    &gqp,
                    &grp,
                    &grb_s,
                    &gsp,
                    &gbt_s,
                    &gkc_p,
                    &gvc_p,
                    &gout_pre,
                    Some(&gsplit),
                    pos_start_p,
                    b_pre,
                    nh_s,
                    nkv_s,
                    hd_split,
                    n_rel_s,
                    ext_s,
                    bsize_s,
                    stride_p,
                    0,
                    scale_s,
                    kv_q8_p,
                );
                let got_p = dev.read_f32(&gout_pre).unwrap();
                let gqa_p = nh_s / nkv_s;
                for b in 0..b_pre {
                    let pq = pos_start_p + b;
                    for h in 0..nh_s {
                        let kvh = h / gqa_p;
                        let qh = &qp_s[(b * nh_s + h) * hd_split..];
                        let rh = &rp_s[(b * nh_s + h) * n_rel_s..];
                        let sb = sp_s[b * nh_s + h];
                        let sc: Vec<f32> = (0..=pq)
                            .map(|t| {
                                let kh = &k_deq_p[(t * nkv_s + kvh) * hd_split..];
                                let qk: f32 = qh
                                    .iter()
                                    .zip(kh.iter())
                                    .take(hd_split)
                                    .map(|(a, c)| a * c)
                                    .sum::<f32>()
                                    * scale_s;
                                let dist = pq - t;
                                let rb: f32 = if dist < ext_s - 1 {
                                    (0..n_rel_s).map(|r| rh[r] * rb_s[dist * n_rel_s + r]).sum()
                                } else {
                                    0.0
                                };
                                qk + rb - sb
                            })
                            .collect();
                        let mx = sc.iter().copied().fold(0.0f32, f32::max);
                        let exps: Vec<f32> = sc.iter().map(|s| (s - mx).exp()).collect();
                        let denom = (0.0 - mx).exp() + exps.iter().sum::<f32>();
                        for d in 0..hd_split {
                            let expected: f32 = (0..=pq)
                                .map(|t| {
                                    (exps[t] / denom) * v_deq_p[(t * nkv_s + kvh) * hd_split + d]
                                })
                                .sum();
                            let err = (got_p[(b * nh_s + h) * hd_split + d] - expected).abs();
                            assert!(
                                err < 2e-3,
                                "relpos plane prefill err={err} hd={hd_split} kv_q8={kv_q8_p} b={b} h={h} d={d}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_frontier_deltanet_and_shortconv() {
        let dev = test_device();
        let batch = 4usize;
        let n_k_heads = 2usize;
        let n_v_heads = 4usize;
        let dk = 8usize;
        let dv = 8usize;
        let d_conv = 4usize;
        let ch = dk * n_k_heads * 2 + dv * n_v_heads;

        let x: Vec<f32> = (0..batch * ch)
            .map(|i| ((i as f32) * 0.07).sin() * 0.4)
            .collect();
        let cw: Vec<f32> = (0..ch * d_conv)
            .map(|i| ((i as f32) * 0.13).cos() * 0.3)
            .collect();

        // Full 4-token prefill conv vs step-by-step single-token decode equivalence
        let g_state_prefill = dev.zeros_f32((d_conv - 1) * ch);
        let g_out_prefill = dev.empty_f32(batch * ch);
        let gcw = dev.create_f32(&cw);
        let gx_full = dev.create_f32(&x);
        deltanet::ssm_conv1d(
            &dev,
            &gx_full,
            &g_state_prefill,
            &gcw,
            &g_out_prefill,
            batch,
            ch,
            d_conv,
            1,
            true,
        );
        let out_prefill = dev.read_f32(&g_out_prefill).unwrap();

        let g_state_step = dev.zeros_f32((d_conv - 1) * ch);
        let g_out_step = dev.empty_f32(ch);
        let mut out_step_all = Vec::new();
        for t in 0..batch {
            let gx_t = dev.create_f32(&x[t * ch..(t + 1) * ch]);
            deltanet::ssm_conv1d(
                &dev,
                &gx_t,
                &g_state_step,
                &gcw,
                &g_out_step,
                1,
                ch,
                d_conv,
                1,
                true,
            );
            out_step_all.extend(dev.read_f32(&g_out_step).unwrap());
        }
        assert!(max_abs_diff(&out_prefill, &out_step_all) < 1e-5);

        // DeltaNet recurrence prefill vs decode equivalence + CPU check
        let q: Vec<f32> = (0..batch * n_k_heads * dk)
            .map(|i| ((i as f32) * 0.19).sin() * 0.3)
            .collect();
        let k: Vec<f32> = (0..batch * n_k_heads * dk)
            .map(|i| ((i as f32) * 0.23).cos() * 0.3)
            .collect();
        let v: Vec<f32> = (0..batch * n_v_heads * dv)
            .map(|i| ((i as f32) * 0.11).sin() * 0.5)
            .collect();
        let beta: Vec<f32> = (0..batch * n_v_heads)
            .map(|i| 0.2 + 0.1 * ((i % 4) as f32))
            .collect();
        let g: Vec<f32> = (0..batch * n_v_heads)
            .map(|i| -0.05 * ((i % 4 + 1) as f32))
            .collect();

        let gs_full = dev.zeros_f32(n_v_heads * dk * dv);
        let go_full = dev.empty_f32(batch * n_v_heads * dv);
        let gq = dev.create_f32(&q);
        let gk = dev.create_f32(&k);
        let gv = dev.create_f32(&v);
        let gbeta = dev.create_f32(&beta);
        let gg = dev.create_f32(&g);
        let q_scale = 1.0 / (dk as f32).sqrt();
        deltanet::gated_delta_rule_step(
            &dev, &gq, &gk, &gv, &gbeta, &gg, &gs_full, &go_full, batch, n_k_heads, n_v_heads, dk,
            dv, q_scale,
        );
        let gpu_dn_full = dev.read_f32(&go_full).unwrap();

        let gs_step = dev.zeros_f32(n_v_heads * dk * dv);
        let go_step = dev.empty_f32(n_v_heads * dv);
        let mut gpu_dn_step = Vec::new();
        for t in 0..batch {
            let gqt = dev.create_f32(&q[t * n_k_heads * dk..(t + 1) * n_k_heads * dk]);
            let gkt = dev.create_f32(&k[t * n_k_heads * dk..(t + 1) * n_k_heads * dk]);
            let gvt = dev.create_f32(&v[t * n_v_heads * dv..(t + 1) * n_v_heads * dv]);
            let gbt = dev.create_f32(&beta[t * n_v_heads..(t + 1) * n_v_heads]);
            let ggt = dev.create_f32(&g[t * n_v_heads..(t + 1) * n_v_heads]);
            deltanet::gated_delta_rule_step(
                &dev, &gqt, &gkt, &gvt, &gbt, &ggt, &gs_step, &go_step, 1, n_k_heads, n_v_heads,
                dk, dv, q_scale,
            );
            gpu_dn_step.extend(dev.read_f32(&go_step).unwrap());
        }
        assert!(max_abs_diff(&gpu_dn_full, &gpu_dn_step) < 1e-5);

        // ShortConv with dynamic taps: prefill vs step-by-step decode
        let sc_heads = 2usize;
        let sc_hd = 8usize;
        let sc_ch = sc_heads * sc_hd;
        let sc_k = 3usize;
        let sc_x: Vec<f32> = (0..batch * sc_ch)
            .map(|i| ((i as f32) * 0.1).cos())
            .collect();
        let sc_w: Vec<f32> = (0..sc_ch * sc_k)
            .map(|i| ((i as f32) * 0.21).sin() * 0.3)
            .collect();
        let sc_dyn: Vec<f32> = (0..batch * sc_heads * sc_k)
            .map(|i| ((i as f32) * 0.17).sin() * 0.2)
            .collect();
        let g_sc_x = dev.create_f32(&sc_x);
        let g_sc_w = dev.create_f32(&sc_w);
        let g_sc_d = dev.create_f32(&sc_dyn);
        let g_sc_st1 = dev.zeros_f32((sc_k - 1) * sc_ch);
        let g_sc_o1 = dev.empty_f32(batch * sc_ch);
        let scale = 1.0 / ((2 * sc_k + 1) as f32).sqrt();
        shortconv::causal_shortconv(
            &dev,
            &g_sc_x,
            &g_sc_st1,
            &g_sc_w,
            Some(&g_sc_d),
            &g_sc_o1,
            batch,
            sc_heads,
            sc_hd,
            sc_k,
            true,
            scale,
        );
        let sc_prefill = dev.read_f32(&g_sc_o1).unwrap();

        let g_sc_st2 = dev.zeros_f32((sc_k - 1) * sc_ch);
        let g_sc_o2 = dev.empty_f32(sc_ch);
        let mut sc_step_all = Vec::new();
        for t in 0..batch {
            let gxt = dev.create_f32(&sc_x[t * sc_ch..(t + 1) * sc_ch]);
            let gdt = dev.create_f32(&sc_dyn[t * sc_heads * sc_k..(t + 1) * sc_heads * sc_k]);
            shortconv::causal_shortconv(
                &dev,
                &gxt,
                &g_sc_st2,
                &g_sc_w,
                Some(&gdt),
                &g_sc_o2,
                1,
                sc_heads,
                sc_hd,
                sc_k,
                true,
                scale,
            );
            sc_step_all.extend(dev.read_f32(&g_sc_o2).unwrap());
        }
        assert!(max_abs_diff(&sc_prefill, &sc_step_all) < 1e-5);
    }

    #[test]
    fn gpu_frontier_hyperconn_and_indexers() {
        let dev = test_device();
        let batch = 2usize;
        let hc = 4usize;
        let hidden = 32usize;

        // mHC Sinkhorn: check doubly stochastic property (row & col sums ~= 1.0)
        let mix_dim = (2 + hc) * hc;
        let raw_mixes: Vec<f32> = (0..batch * mix_dim)
            .map(|i| ((i as f32) * 0.27).sin() * 0.5)
            .collect();
        let hc_scale = vec![0.1f32, 0.2, 0.3];
        let hc_base = vec![0.0f32; mix_dim];
        let graw = dev.create_f32(&raw_mixes);
        let gscale = dev.create_f32(&hc_scale);
        let gbase = dev.create_f32(&hc_base);
        let gpre = dev.empty_f32(batch * hc);
        let gpost = dev.empty_f32(batch * hc);
        let gcomb = dev.empty_f32(batch * hc * hc);
        hyperconn::dsv41_mhc_split_sinkhorn(
            &dev, &graw, &gscale, &gbase, &gpre, &gpost, &gcomb, batch, hc, 1e-6, 10,
        );
        let comb = dev.read_f32(&gcomb).unwrap();
        for t in 0..batch {
            let mat = &comb[t * hc * hc..(t + 1) * hc * hc];
            for r in 0..hc {
                let rsum: f32 = (0..hc).map(|c| mat[r * hc + c]).sum();
                assert!((rsum - 1.0).abs() < 1e-2, "row sum={rsum}");
            }
            for c in 0..hc {
                let csum: f32 = (0..hc).map(|r| mat[r * hc + c]).sum();
                assert!((csum - 1.0).abs() < 1e-2, "col sum={csum}");
            }
        }

        // Inkling 2 depth_mix vs CPU reference
        let n_states = 3usize;
        let n_queries = 2usize;
        let states: Vec<f32> = (0..n_states * batch * hidden)
            .map(|i| ((i as f32) * 0.05).sin())
            .collect();
        let queries: Vec<f32> = (0..n_queries * hidden)
            .map(|i| ((i as f32) * 0.09).cos())
            .collect();
        let gstates = dev.create_f32(&states);
        let gqueries = dev.create_f32(&queries);
        let gmix_out = dev.empty_f32(n_queries * batch * hidden);
        hyperconn::depth_mix(
            &dev, &gstates, &gqueries, &gmix_out, n_states, n_queries, batch, hidden, 1e-6,
        );
        let gpu_mix = dev.read_f32(&gmix_out).unwrap();
        let scale = 1.0 / (hidden as f32).sqrt();
        for q_i in 0..n_queries {
            for t in 0..batch {
                let mut norm_s = Vec::new();
                let mut logits = Vec::new();
                for s in 0..n_states {
                    let row = &states[(s * batch + t) * hidden..(s * batch + t + 1) * hidden];
                    let inv = 1.0
                        / (row.iter().map(|v| v * v).sum::<f32>() / hidden as f32 + 1e-6).sqrt();
                    let nv: Vec<f32> = row.iter().map(|v| v * inv).collect();
                    let dot: f32 = nv
                        .iter()
                        .zip(&queries[q_i * hidden..(q_i + 1) * hidden])
                        .map(|(a, b)| a * b)
                        .sum();
                    logits.push(dot * scale);
                    norm_s.push(nv);
                }
                let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for d in 0..hidden {
                    let expected: f32 = (0..n_states).map(|s| (exps[s] / sum) * norm_s[s][d]).sum();
                    assert!((gpu_mix[(q_i * batch + t) * hidden + d] - expected).abs() < 1e-4);
                }
            }
        }

        // QSA Pool & Score Indexer
        let idx_dim = 16usize;
        let ratio = 2usize;
        let seq_len = 6usize;
        let ik_raw: Vec<f32> = (0..seq_len * idx_dim)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect();
        let iq: Vec<f32> = (0..seq_len * 2 * idx_dim)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let n_pools = seq_len / ratio;
        let gik_raw = dev.create_f32(&ik_raw);
        let gik_pool = dev.empty_f32(n_pools * idx_dim);
        indexer::qsa_pool_keys(&dev, &gik_raw, &gik_pool, 0, n_pools, ratio, idx_dim);
        let gscores = dev.empty_f32(seq_len * n_pools);
        let giq = dev.create_f32(&iq);
        indexer::qsa_score_blocks(
            &dev, &giq, &gik_pool, &gscores, seq_len, 0, 2, idx_dim, n_pools, ratio,
        );
        let scores = dev.read_f32(&gscores).unwrap();
        // Token 0 cannot attend to pooled block 0 (ends at pos 1 > pos 0)
        assert!(scores[0] < -1e20);
        // Token 5 can attend to all 3 pooled blocks
        for p in 0..n_pools {
            assert!(scores[5 * n_pools + p] >= 0.0);
        }

        // Verify 100% GPU qsa_select_topk_blocks matches CPU select_top_k_indices + tail expansion
        let n_top_pools = 2usize;
        let max_sel = (n_top_pools * ratio + ratio).min(seq_len);
        let g_sel_pos = dev.empty_u32(seq_len * max_sel);
        let g_sel_cnt = dev.empty_u32(seq_len);
        indexer::qsa_select_topk_blocks(
            &dev,
            &gscores,
            &g_sel_pos,
            &g_sel_cnt,
            seq_len,
            0,
            n_pools,
            n_top_pools,
            ratio,
            max_sel,
        );
        let got_pos = dev.read_u32(&g_sel_pos).unwrap();
        let got_cnt = dev.read_u32(&g_sel_cnt).unwrap();
        let tail_start = n_pools * ratio;
        for t in 0..seq_len {
            let row_scores = &scores[t * n_pools..(t + 1) * n_pools];
            let mut expected = Vec::new();
            for p in indexer::select_top_k_indices(row_scores, n_top_pools) {
                for r in 0..ratio {
                    let p_idx = p * ratio + r;
                    if p_idx <= t {
                        expected.push(p_idx as u32);
                    }
                }
            }
            for p_idx in tail_start..=t {
                if !expected.contains(&(p_idx as u32)) {
                    expected.push(p_idx as u32);
                }
            }
            expected.sort_unstable();
            expected.dedup();
            let c = got_cnt[t] as usize;
            let mut actual = got_pos[t * max_sel..t * max_sel + c].to_vec();
            actual.sort_unstable();
            assert_eq!(
                actual, expected,
                "qsa_select_topk_blocks mismatch at token {t}"
            );
        }
    }

    #[test]
    fn gpu_csa2_select_topk_parity() {
        let dev = test_device();
        let cpu_ref = |scores: &[f32],
                       batch: usize,
                       n_comp_avail: usize,
                       k_sel: usize,
                       cand_bs: usize,
                       cand_topk: usize|
         -> (Vec<u32>, Vec<u32>) {
            let mut sel_ids = vec![0u32; batch * k_sel];
            let mut sel_cnts = vec![0u32; batch];
            let use_cand = cand_bs > 0 && cand_topk > 0 && n_comp_avail > cand_bs * cand_topk;
            for t in 0..batch {
                let row = &scores[t * n_comp_avail..(t + 1) * n_comp_avail];
                let picked = if use_cand {
                    let n_macro = n_comp_avail.div_ceil(cand_bs);
                    let mut macro_scores = Vec::with_capacity(n_macro);
                    for b in 0..n_macro {
                        let lo = b * cand_bs;
                        let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                        let mx = row[lo..hi]
                            .iter()
                            .copied()
                            .fold(f32::NEG_INFINITY, f32::max);
                        macro_scores.push(mx);
                    }
                    let top_macro =
                        indexer::select_top_k_indices(&macro_scores, cand_topk.min(n_macro));
                    let mut filtered = vec![f32::NEG_INFINITY; n_comp_avail];
                    for b in top_macro {
                        let lo = b * cand_bs;
                        let hi = ((b + 1) * cand_bs).min(n_comp_avail);
                        filtered[lo..hi].copy_from_slice(&row[lo..hi]);
                    }
                    indexer::select_top_k_indices(&filtered, k_sel)
                } else {
                    indexer::select_top_k_indices(row, k_sel)
                };
                sel_cnts[t] = picked.len() as u32;
                for (j, c) in picked.into_iter().enumerate() {
                    sel_ids[t * k_sel + j] = c as u32;
                }
            }
            (sel_ids, sel_cnts)
        };

        // 1) Direct mode (`use_cand == false`): includes masked -1e30 entries and tied values
        {
            let batch = 3usize;
            let n_comp_avail = 40usize;
            let k_sel = 7usize;
            let mut scores = vec![-1.0e30_f32; batch * n_comp_avail];
            for (i, slot) in scores.iter_mut().enumerate().take(30usize) {
                *slot = if i % 4 == 0 {
                    1.25
                } else {
                    (i as f32) * 0.1 - 1.5
                };
            }
            for i in 0..5usize {
                scores[n_comp_avail + i] = (i as f32) * 0.25;
            }
            for i in 0..n_comp_avail {
                scores[2 * n_comp_avail + i] = ((i * 7) as f32).sin();
            }
            let g_scores = dev.create_f32(&scores);
            let g_ids = dev.empty_u32(batch * k_sel);
            let g_cnt = dev.empty_u32(batch);
            indexer::csa2_select_topk(
                &dev,
                &g_scores,
                &g_ids,
                &g_cnt,
                batch,
                n_comp_avail,
                k_sel,
                0,
                0,
            );
            let got_ids = dev.read_u32(&g_ids).unwrap();
            let got_cnt = dev.read_u32(&g_cnt).unwrap();
            let (exp_ids, exp_cnt) = cpu_ref(&scores, batch, n_comp_avail, k_sel, 0, 0);
            assert_eq!(got_cnt, exp_cnt, "csa2_select_topk direct cnt mismatch");
            for t in 0..batch {
                let c = exp_cnt[t] as usize;
                assert_eq!(
                    &got_ids[t * k_sel..t * k_sel + c],
                    &exp_ids[t * k_sel..t * k_sel + c],
                    "csa2_select_topk direct ids mismatch at token {t}"
                );
            }
        }

        // 2) Two-stage candidate block mode (`use_cand == true`)
        {
            let batch = 4usize;
            let n_comp_avail = 100usize;
            let cand_bs = 8usize;
            let cand_topk = 4usize;
            let k_sel = 12usize;
            let mut scores = vec![-1.0e30_f32; batch * n_comp_avail];
            for t in 0..batch {
                let valid = if t == 0 { 70 } else { n_comp_avail };
                for i in 0..valid {
                    scores[t * n_comp_avail + i] = (((t * 53 + i * 17) as f32) * 0.21).sin() * 4.0;
                }
            }
            let g_scores = dev.create_f32(&scores);
            let g_ids = dev.empty_u32(batch * k_sel);
            let g_cnt = dev.empty_u32(batch);
            indexer::csa2_select_topk(
                &dev,
                &g_scores,
                &g_ids,
                &g_cnt,
                batch,
                n_comp_avail,
                k_sel,
                cand_bs,
                cand_topk,
            );
            let got_ids = dev.read_u32(&g_ids).unwrap();
            let got_cnt = dev.read_u32(&g_cnt).unwrap();
            let (exp_ids, exp_cnt) =
                cpu_ref(&scores, batch, n_comp_avail, k_sel, cand_bs, cand_topk);
            assert_eq!(got_cnt, exp_cnt, "csa2_select_topk cand cnt mismatch");
            for t in 0..batch {
                let c = exp_cnt[t] as usize;
                assert_eq!(
                    &got_ids[t * k_sel..t * k_sel + c],
                    &exp_ids[t * k_sel..t * k_sel + c],
                    "csa2_select_topk cand ids mismatch at token {t}"
                );
            }
        }
    }

    #[test]
    fn gpu_csa2_flash_attention_split_and_prefill_parity() {
        let dev = test_device();
        let bsize = 16usize;
        let max_kv_len = 208usize;
        let n_blocks = max_kv_len.div_ceil(bsize);
        let n_comp_pool = 96usize;
        let max_sel_comp = 48usize;
        let n_heads = 4usize;
        let bt_cpu: Vec<u32> = (0..n_blocks as u32).rev().collect();
        let gbt = dev.create_u32(&bt_cpu);

        let pack_k_cache =
            |k_src: &[f32], hd: usize, kv_q8: bool| -> (GpuBuffer, Vec<f32>, usize) {
                let stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
                let total_rows = n_blocks * bsize;
                let mut kc_u32 = vec![0u32; total_rows * stride_u32];
                let mut k_deq = vec![0.0f32; max_kv_len * hd];
                for t in 0..max_kv_len {
                    let blk_idx = t / bsize;
                    let slot = t % bsize;
                    let phys_blk = bt_cpu[blk_idx] as usize;
                    let rb = (phys_blk * bsize + slot) * stride_u32;
                    let sb = t * hd;
                    if kv_q8 {
                        for sub in 0..(hd / 32) {
                            let dk = &k_src[sb + sub * 32..sb + (sub + 1) * 32];
                            let ak = dk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
                            let sk = ak / 127.0;
                            let sk_f16 = dubu_core::f16_bits_to_f32(f32_to_f16_bits(sk));
                            kc_u32[rb + sub * 9] = f32_to_f16_bits(sk) as u32;
                            let ik = if ak > 0.0 { 127.0 / ak } else { 0.0 };
                            for w in 0..8 {
                                let mut pk = 0u32;
                                for bi in 0..4 {
                                    let qk = (dk[w * 4 + bi] * ik).round().clamp(-127.0, 127.0)
                                        as i32 as i8;
                                    pk |= ((qk as u8) as u32) << (bi * 8);
                                    k_deq[sb + sub * 32 + w * 4 + bi] = (qk as f32) * sk_f16;
                                }
                                kc_u32[rb + sub * 9 + 1 + w] = pk;
                            }
                        }
                    } else {
                        for w in 0..(hd / 2) {
                            let b0 = f32_to_f16_bits(k_src[sb + w * 2]);
                            let b1 = f32_to_f16_bits(k_src[sb + w * 2 + 1]);
                            kc_u32[rb + w] = (b0 as u32) | ((b1 as u32) << 16);
                            k_deq[sb + w * 2] = dubu_core::f16_bits_to_f32(b0);
                            k_deq[sb + w * 2 + 1] = dubu_core::f16_bits_to_f32(b1);
                        }
                    }
                }
                (dev.create_u32(&kc_u32), k_deq, stride_u32)
            };

        for &hd in &[128usize, 256, 512] {
            let k_src: Vec<f32> = (0..max_kv_len * hd)
                .map(|i| ((i as f32) * 0.017).cos() * 0.4)
                .collect();
            let comp_kv: Vec<f32> = (0..n_comp_pool * hd)
                .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                .collect();
            let g_comp = dev.create_f32(&comp_kv);
            let sinks_vec: Vec<f32> = (0..n_heads).map(|h| -0.4 + (h as f32) * 0.2).collect();
            let g_sinks = dev.create_f32(&sinks_vec);
            let g_split = dev.empty_f32(32 * n_heads * (hd + 2));
            let scale = 1.0f32 / (hd as f32).sqrt();
            let window_size = 144usize;

            for &kv_q8 in &[false, true] {
                let (g_kc, k_deq, stride_u32) = pack_k_cache(&k_src, hd, kv_q8);
                let tol = if kv_q8 { 2e-2 } else { 5e-3 };

                for &(batch, pos_start, with_sinks) in &[
                    (1usize, 180usize, false),
                    (1usize, 180usize, true),
                    (8usize, 160usize, false),
                    (8usize, 160usize, true),
                ] {
                    let q: Vec<f32> = (0..batch * n_heads * hd)
                        .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                        .collect();
                    let mut sel_ids = vec![0u32; batch * max_sel_comp];
                    let mut sel_cnts = vec![0u32; batch];
                    for b in 0..batch {
                        let cnt = (32 + b * 2).min(max_sel_comp);
                        sel_cnts[b] = cnt as u32;
                        for j in 0..cnt {
                            sel_ids[b * max_sel_comp + j] = ((j * 2 + b) % n_comp_pool) as u32;
                        }
                    }
                    let g_q = dev.create_f32(&q);
                    let g_ids = dev.create_u32(&sel_ids);
                    let g_cnts = dev.create_u32(&sel_cnts);
                    let g_out = dev.empty_f32(batch * n_heads * hd);
                    attention::csa2_flash_attention_with_split(
                        &dev,
                        &g_q,
                        &gbt,
                        &g_kc,
                        &g_comp,
                        &g_ids,
                        &g_cnts,
                        &g_out,
                        if batch == 1 { Some(&g_split) } else { None },
                        pos_start,
                        batch,
                        n_heads,
                        hd,
                        bsize,
                        stride_u32,
                        max_sel_comp,
                        kv_q8,
                        attention::AttnConfig {
                            scale,
                            window_size,
                            sinks: if with_sinks { Some(&g_sinks) } else { None },
                        },
                    );
                    let gpu_out = dev.read_f32(&g_out).unwrap();

                    let mut cpu_out = vec![0.0f32; batch * n_heads * hd];
                    for b in 0..batch {
                        let kv_len = pos_start + b + 1;
                        let t_start = kv_len.saturating_sub(window_size);
                        let n_comp = sel_cnts[b] as usize;
                        for h in 0..n_heads {
                            let qb = &q[(b * n_heads + h) * hd..(b * n_heads + h + 1) * hd];
                            let mut scores = Vec::with_capacity((kv_len - t_start) + n_comp);
                            let mut keys = Vec::with_capacity((kv_len - t_start) + n_comp);
                            for t in t_start..kv_len {
                                let kr = &k_deq[t * hd..(t + 1) * hd];
                                let dot: f32 = qb.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                                scores.push(dot * scale);
                                keys.push(kr);
                            }
                            for s in 0..n_comp {
                                let ci = sel_ids[b * max_sel_comp + s] as usize;
                                let cr = &comp_kv[ci * hd..(ci + 1) * hd];
                                let dot: f32 = qb.iter().zip(cr.iter()).map(|(a, b)| a * b).sum();
                                scores.push(dot * scale);
                                keys.push(cr);
                            }
                            let mut mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            if with_sinks {
                                mx = mx.max(sinks_vec[h]);
                            }
                            let exps: Vec<f32> = scores.iter().map(|&s| (s - mx).exp()).collect();
                            let denom: f32 = exps.iter().sum::<f32>()
                                + if with_sinks {
                                    (sinks_vec[h] - mx).exp()
                                } else {
                                    0.0
                                };
                            let ob =
                                &mut cpu_out[(b * n_heads + h) * hd..(b * n_heads + h + 1) * hd];
                            for (p, kr) in exps.into_iter().zip(keys) {
                                let w = p / denom;
                                for d in 0..hd {
                                    ob[d] += w * kr[d];
                                }
                            }
                        }
                    }
                    let diff = max_abs_diff(&gpu_out, &cpu_out);
                    assert!(
                        diff < tol,
                        "csa2_flash_attention_with_split hd={hd} kv_q8={kv_q8} b={batch} sinks={with_sinks} diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_inkling2_wave2_fused_kernels_parity() {
        let dev = test_device();
        let eps = 1e-6f32;

        // 1) fused_dual_rms_norm_interleave_offset & _q8_1_offset
        {
            let batch = 2usize;
            let h = 128usize;
            let cur_off = h;
            let msg_off = 2 * h;
            let cur_pad: Vec<f32> = (0..(cur_off + batch * h))
                .map(|i| ((i as f32) * 0.11).sin() * 1.3)
                .collect();
            let msg_pad: Vec<f32> = (0..(msg_off + batch * h))
                .map(|i| ((i as f32) * 0.17).cos() * 0.9)
                .collect();
            let g_cur = dev.create_f32(&cur_pad);
            let g_msg = dev.create_f32(&msg_pad);
            let g_gcat = dev.empty_f32(batch * 2 * h);
            hyperconn::fused_dual_rms_norm_interleave_offset(
                &dev, &g_cur, cur_off, &g_msg, msg_off, &g_gcat, batch, h, eps,
            );
            let got_gcat = dev.read_f32(&g_gcat).unwrap();
            let mut cpu_gcat = vec![0.0f32; batch * 2 * h];
            for t in 0..batch {
                let c_sl = &cur_pad[cur_off + t * h..cur_off + (t + 1) * h];
                let m_sl = &msg_pad[msg_off + t * h..msg_off + (t + 1) * h];
                let inv_c =
                    1.0 / (c_sl.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
                let inv_m =
                    1.0 / (m_sl.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
                for j in 0..h {
                    cpu_gcat[t * 2 * h + j] = c_sl[j] * inv_c;
                    cpu_gcat[t * 2 * h + h + j] = m_sl[j] * inv_m;
                }
            }
            assert!(
                max_abs_diff(&got_gcat, &cpu_gcat) < 1e-5,
                "fused_dual_rms_norm_interleave_offset diff={}",
                max_abs_diff(&got_gcat, &cpu_gcat)
            );

            let ref_qs = dev.empty_u32((batch * 2 * h / 4).next_multiple_of(4));
            let ref_sc = dev.empty_f32(batch * 2 * h / 32);
            gemv::quantize_f32_to_q8_1(&dev, &g_gcat, &ref_qs, &ref_sc, batch, 2 * h);

            let got_qs = dev.empty_u32((batch * 2 * h / 4).next_multiple_of(4));
            let got_sc = dev.empty_f32(batch * 2 * h / 32);
            hyperconn::fused_dual_rms_norm_interleave_q8_1_offset(
                &dev, &g_cur, cur_off, &g_msg, msg_off, &got_qs, &got_sc, batch, h, eps,
            );
            assert_eq!(
                dev.read_u32(&got_qs).unwrap(),
                dev.read_u32(&ref_qs).unwrap(),
                "fused_dual_rms_norm_interleave_q8_1_offset qs mismatch"
            );
            assert!(
                max_abs_diff(
                    &dev.read_f32(&got_sc).unwrap(),
                    &dev.read_f32(&ref_sc).unwrap()
                ) < 1e-6
            );
        }

        // 2) rms_norm_to_q8_1_offset
        {
            let rows = 2usize;
            let cols = 128usize;
            let x_off = cols;
            let x_pad: Vec<f32> = (0..(x_off + rows * cols))
                .map(|i| ((i as f32) * 0.19).sin() * 1.5)
                .collect();
            let w: Vec<f32> = (0..cols)
                .map(|i| 0.7 + 0.25 * ((i as f32) * 0.09).cos())
                .collect();
            let g_x_pad = dev.create_f32(&x_pad);
            let g_x = dev.create_f32(&x_pad[x_off..]);
            let g_w = dev.create_f32(&w);
            let ref_f32 = dev.empty_f32(rows * cols);
            norm::rms_norm(&dev, &g_x, &g_w, &ref_f32, rows, cols, eps);
            let ref_qs = dev.empty_u32((rows * cols / 4).next_multiple_of(4));
            let ref_sc = dev.empty_f32(rows * cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &ref_f32, &ref_qs, &ref_sc, rows, cols);

            let got_f32 = dev.empty_f32(rows * cols);
            let got_qs = dev.empty_u32((rows * cols / 4).next_multiple_of(4));
            let got_sc = dev.empty_f32(rows * cols / 32);
            norm::rms_norm_to_q8_1_offset(
                &dev,
                &g_x_pad,
                x_off,
                &g_w,
                Some(&got_f32),
                &got_qs,
                &got_sc,
                rows,
                cols,
                eps,
            );
            assert!(
                max_abs_diff(
                    &dev.read_f32(&got_f32).unwrap(),
                    &dev.read_f32(&ref_f32).unwrap()
                ) < 1e-5
            );
            assert_eq!(
                dev.read_u32(&got_qs).unwrap(),
                dev.read_u32(&ref_qs).unwrap()
            );
            assert!(
                max_abs_diff(
                    &dev.read_f32(&got_sc).unwrap(),
                    &dev.read_f32(&ref_sc).unwrap()
                ) < 1e-6
            );
        }

        // 3) l2_clip_rows_tau
        {
            let batch = 3usize;
            let heads = 4usize;
            let cols = 64usize;
            let thresh = 0.85f32;
            let x: Vec<f32> = (0..batch * heads * cols)
                .map(|i| ((i as f32) * 0.23).sin() * 0.4)
                .collect();
            let scale: Vec<f32> = (0..cols)
                .map(|i| 0.8 + 0.3 * ((i as f32) * 0.1).cos())
                .collect();
            let tau: Vec<f32> = vec![1.0, 1.35, 0.72];
            let g_x = dev.create_f32(&x);
            let g_sc = dev.create_f32(&scale);
            let g_tau = dev.create_f32(&tau);
            let g_out = dev.empty_f32(batch * heads * cols);
            norm::l2_clip_rows_tau(
                &dev,
                &g_x,
                Some(&g_sc),
                Some(&g_tau),
                &g_out,
                batch * heads,
                cols,
                heads,
                thresh,
                eps,
            );
            let got = dev.read_f32(&g_out).unwrap();
            let mut cpu = vec![0.0f32; batch * heads * cols];
            for (b, &tau_b) in tau.iter().enumerate().take(batch) {
                for h in 0..heads {
                    let row = b * heads + h;
                    let sl = &x[row * cols..(row + 1) * cols];
                    let norm_v = (sl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    let fac = (thresh / norm_v).min(1.0) * tau_b;
                    for c in 0..cols {
                        cpu[row * cols + c] = sl[c] * scale[c] * fac;
                    }
                }
            }
            assert!(max_abs_diff(&got, &cpu) < 1e-5);
        }

        // 4) gemv_q8_0_loop_blend_b1 + loop_gate_blend_offset
        if dev.supports_native_dp4a && dev.supports_f16 && dev.profile.plane_dim == 32 {
            let rows = 128usize;
            let cols = 128usize;
            let cur_off = rows;
            let msg_off = rows * 2;
            let out_off = rows;
            let cur_pad: Vec<f32> = (0..(cur_off + rows))
                .map(|i| ((i as f32) * 0.09).sin())
                .collect();
            let msg_pad: Vec<f32> = (0..(msg_off + rows))
                .map(|i| ((i as f32) * 0.13).cos())
                .collect();
            let gate: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.21).sin() * 1.1).collect();
            let pack_q8 = |seed: f32| {
                let mut raw = Vec::new();
                for r in 0..rows {
                    let vals: Vec<f32> = (0..cols)
                        .map(|c| (((r * 17 + c * 5) as f32) * seed).sin() * 0.35)
                        .collect();
                    raw.extend_from_slice(&quantize_q8_0_row(&vals).unwrap());
                }
                let rep = repack_q8_0(&raw, rows, cols).unwrap();
                (
                    dev.create_u32(&rep.qs),
                    dev.create_u32(&rep.scales),
                    cols / 4,
                    rep.scales_per_row_u32,
                )
            };
            let (g_qs, g_sc, qrs, spr) = pack_q8(0.11);
            let (f_qs, f_sc, _, _) = pack_q8(0.19);
            let g_cur = dev.create_f32(&cur_pad);
            let g_msg = dev.create_f32(&msg_pad);
            let g_gate = dev.create_f32(&gate);

            let ref_xq = dev.empty_u32((cols / 4).next_multiple_of(4));
            let ref_xs = dev.empty_f32(cols / 32);
            gemv::quantize_f32_to_q8_1(&dev, &g_gate, &ref_xq, &ref_xs, 1, cols);
            let ref_gain = dev.empty_f32(rows);
            let ref_forget = dev.empty_f32(rows);
            gemv::gemv_q8_0_q8_1_b1(
                &dev, &g_qs, &g_sc, &ref_xq, &ref_xs, &ref_gain, rows, cols, qrs, spr,
            );
            gemv::gemv_q8_0_q8_1_b1(
                &dev,
                &f_qs,
                &f_sc,
                &ref_xq,
                &ref_xs,
                &ref_forget,
                rows,
                cols,
                qrs,
                spr,
            );
            let ref_out = dev.empty_f32(out_off + rows);
            hyperconn::loop_gate_blend_offset(
                &dev,
                &g_cur,
                cur_off,
                &g_msg,
                msg_off,
                &ref_forget,
                &ref_gain,
                &ref_out,
                out_off,
                rows,
            );

            let got_out = dev.empty_f32(out_off + rows);
            gemv::gemv_q8_0_loop_blend_b1(
                &dev, &g_qs, &g_sc, &f_qs, &f_sc, &g_gate, &g_cur, cur_off, &g_msg, msg_off,
                &got_out, out_off, rows, cols, qrs, spr,
            );
            let ref_v = dev.read_f32(&ref_out).unwrap();
            let got_v = dev.read_f32(&got_out).unwrap();
            assert!(
                max_abs_diff(&got_v[out_off..], &ref_v[out_off..]) < 1e-4,
                "gemv_q8_0_loop_blend_b1 diff={}",
                max_abs_diff(&got_v[out_off..], &ref_v[out_off..])
            );
        }
    }

    #[test]
    fn gpu_rms_norm_residual_ple_rope_and_row_quad_gemv() {
        let dev = test_device();

        // 1) rms_norm_add_residual & rms_norm_scaled_add_residual
        let rows = 3usize;
        let cols = 64usize;
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let w: Vec<f32> = (0..cols)
            .map(|i| 0.5 + 0.1 * ((i as f32) * 0.21).cos())
            .collect();
        let res_init: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.07).cos())
            .collect();
        let eps = 1e-6f32;
        let scale = 0.70710677f32;

        let gx = dev.create_f32(&x);
        let gw = dev.create_f32(&w);
        let gres1 = dev.create_f32(&res_init);
        let gres2 = dev.create_f32(&res_init);
        norm::rms_norm_add_residual(&dev, &gx, &gw, &gres1, rows, cols, eps);
        norm::rms_norm_scaled_add_residual(&dev, &gx, &gw, &gres2, rows, cols, eps, scale);
        let out1 = dev.read_f32(&gres1).unwrap();
        let out2 = dev.read_f32(&gres2).unwrap();

        let mut ref1 = res_init.clone();
        let mut ref2 = res_init.clone();
        for r in 0..rows {
            let ss: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
            let inv = 1.0f32 / (ss / cols as f32 + eps).sqrt();
            for c in 0..cols {
                let n = x[r * cols + c] * inv * w[c];
                ref1[r * cols + c] += n;
                ref2[r * cols + c] += n * scale;
            }
        }
        assert!(max_abs_diff(&out1, &ref1) < 1e-4);
        assert!(max_abs_diff(&out2, &ref2) < 1e-4);

        // 2) ple_gate_mul
        let tot_p = 3usize * 16usize;
        let pdim = 16usize;
        let ple_all: Vec<f32> = (0..4 * tot_p).map(|i| ((i as f32) * 0.09).sin()).collect();
        let gate: Vec<f32> = (0..2 * pdim).map(|i| ((i as f32) * 0.17).cos()).collect();
        let gple = dev.create_f32(&ple_all);
        let ggate = dev.create_f32(&gate);
        let gout = dev.empty_f32(2 * pdim);
        activation::ple_gate_mul(&dev, &gple, &ggate, &gout, 2, tot_p, 1, pdim, pdim);
        let got_ple = dev.read_f32(&gout).unwrap();
        let c_gelu = (2.0f32 / std::f32::consts::PI).sqrt();
        for row in 0..2usize {
            for col in 0..pdim {
                let g = gate[row * pdim + col];
                let gelu = 0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh());
                let expected = gelu * ple_all[(1 + row) * tot_p + pdim + col];
                assert!((got_ple[row * pdim + col] - expected).abs() < 1e-4);
            }
        }

        // 3) rms_norm_rope_inplace parity vs separate rms_norm + rope_apply_inplace
        let batch = 2usize;
        let nh = 4usize;
        let hd = 64usize;
        let q: Vec<f32> = (0..batch * nh * hd)
            .map(|i| ((i as f32) * 0.15).sin())
            .collect();
        let qnw: Vec<f32> = (0..hd)
            .map(|i| 0.8 + 0.2 * ((i as f32) * 0.1).sin())
            .collect();
        let gq_fused = dev.create_f32(&q);
        let gq_ref_in = dev.create_f32(&q);
        let gq_ref_out = dev.empty_f32(batch * nh * hd);
        let gqnw = dev.create_f32(&qnw);
        let rcfg = rope::RopeConfig::standard(hd, 10000.0, true);
        norm::rms_norm(&dev, &gq_ref_in, &gqnw, &gq_ref_out, batch * nh, hd, eps);
        rope::rope_apply_inplace(&dev, &gq_ref_out, 5, batch, nh, hd, rcfg);
        rope::rms_norm_rope_inplace(&dev, &gq_fused, &gqnw, 5, batch, nh, hd, eps, rcfg);
        let fused_res = dev.read_f32(&gq_fused).unwrap();
        let ref_res = dev.read_f32(&gq_ref_out).unwrap();
        assert!(max_abs_diff(&fused_res, &ref_res) < 1e-4);

        // 4) Row-Quad Q4_0 and Q8_0 SoA GEMV parity on non-multiple-of-4 rows (65) and 256 rows
        for &m_rows in &[65usize, 256usize] {
            let k_cols = 256usize;
            let weights: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.037).sin() * 0.8)
                .collect();
            let mut raw_q4 = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
            let mut raw_q8 = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                let row = &weights[r * k_cols..(r + 1) * k_cols];
                raw_q4.extend_from_slice(&quantize_q4_0_row(row).unwrap());
                raw_q8.extend_from_slice(&quantize_q8_0_row(row).unwrap());
            }
            let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.05).sin()).collect();
            let gx_in = dev.create_f32(&x_in);

            let rep4 = repack_q4_0(&raw_q4, m_rows, k_cols).unwrap();
            let gqs4 = dev.create_u32(&rep4.qs);
            let gsc4 = dev.create_u32(&rep4.scales);
            let go4 = dev.empty_f32(m_rows);
            gemv::gemv_q4_0_soa(
                &dev,
                &gqs4,
                &gsc4,
                &gx_in,
                &go4,
                m_rows,
                k_cols,
                rep4.scales_per_row_u32,
                1,
            );
            let gpu4 = dev.read_f32(&go4).unwrap();
            let bpr4 = (k_cols / 32) * 18;
            let mut deq4 = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q4_0, &raw_q4[r * bpr4..(r + 1) * bpr4], &mut deq4).unwrap();
                let cpu_dot: f32 = (0..k_cols).map(|c| deq4[c] * x_in[c]).sum();
                assert!(
                    (gpu4[r] - cpu_dot).abs() < 2e-3,
                    "q4 row {r}: {} vs {cpu_dot}",
                    gpu4[r]
                );
            }

            let rep8 = repack_q8_0(&raw_q8, m_rows, k_cols).unwrap();
            let gqs8 = dev.create_u32(&rep8.qs);
            let gsc8 = dev.create_u32(&rep8.scales);
            let go8 = dev.empty_f32(m_rows);
            gemv::gemv_q8_0_soa(
                &dev,
                &gqs8,
                &gsc8,
                &gx_in,
                &go8,
                m_rows,
                k_cols,
                rep8.scales_per_row_u32,
                1,
            );
            let gpu8 = dev.read_f32(&go8).unwrap();
            let bpr8 = (k_cols / 32) * 34;
            let mut deq8 = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw_q8[r * bpr8..(r + 1) * bpr8], &mut deq8).unwrap();
                let cpu_dot: f32 = (0..k_cols).map(|c| deq8[c] * x_in[c]).sum();
                assert!(
                    (gpu8[r] - cpu_dot).abs() < 2e-2,
                    "q8 row {r}: {} vs {cpu_dot}",
                    gpu8[r]
                );
            }
        }

        // 5) rms_norm_add_residual_and_scale & fused_post_add_pre_rms_norm
        let pre_w: Vec<f32> = (0..cols)
            .map(|i| 0.7 + 0.15 * ((i as f32) * 0.19).sin())
            .collect();
        let gpre_w = dev.create_f32(&pre_w);
        let gres3 = dev.create_f32(&res_init);
        let gres4 = dev.create_f32(&res_init);
        let gnorm4 = dev.empty_f32(rows * cols);
        let out_sc = 0.25f32;
        let gres5 = dev.create_f32(&res_init);
        let gnorm5 = dev.empty_f32(rows * cols);
        let scale5 = 0.73f32;
        norm::rms_norm_add_residual_and_scale(&dev, &gx, &gw, &gres3, rows, cols, eps, out_sc);
        norm::fused_post_add_pre_rms_norm(
            &dev, &gx, &gw, &gres4, &gpre_w, &gnorm4, rows, cols, eps,
        );
        norm::fused_post_add_scale_pre_rms_norm(
            &dev, &gx, &gw, &gres5, &gpre_w, &gnorm5, rows, cols, eps, scale5,
        );
        let got3 = dev.read_f32(&gres3).unwrap();
        let got4_res = dev.read_f32(&gres4).unwrap();
        let got4_norm = dev.read_f32(&gnorm4).unwrap();
        let got5_res = dev.read_f32(&gres5).unwrap();
        let got5_norm = dev.read_f32(&gnorm5).unwrap();
        for r in 0..rows {
            let ss_x: f32 = x[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum();
            let inv_x = 1.0f32 / (ss_x / cols as f32 + eps).sqrt();
            let mut updated = vec![0.0f32; cols];
            let mut scaled = vec![0.0f32; cols];
            for c in 0..cols {
                let n = res_init[r * cols + c] + x[r * cols + c] * inv_x * w[c];
                updated[c] = n;
                scaled[c] = n * scale5;
                assert!((got3[r * cols + c] - n * out_sc).abs() < 1e-4);
                assert!((got4_res[r * cols + c] - n).abs() < 1e-4);
                assert!((got5_res[r * cols + c] - scaled[c]).abs() < 1e-4);
            }
            let ss_r: f32 = updated.iter().map(|v| v * v).sum();
            let inv_r = 1.0f32 / (ss_r / cols as f32 + eps).sqrt();
            let ss_s: f32 = scaled.iter().map(|v| v * v).sum();
            let inv_s = 1.0f32 / (ss_s / cols as f32 + eps).sqrt();
            for c in 0..cols {
                assert!((got4_norm[r * cols + c] - updated[c] * inv_r * pre_w[c]).abs() < 1e-4);
                assert!((got5_norm[r * cols + c] - scaled[c] * inv_s * pre_w[c]).abs() < 1e-4);
            }
        }

        // 5b) fused_post_add_scale_pre_rms_norm_q8_1 vs fused_post_add_scale_pre_rms_norm + quantize_f32_to_q8_1
        {
            let blocks_per_row = cols / 32;
            let gres6 = dev.create_f32(&res_init);
            let gx_q8_qs = dev.empty_u32(rows * blocks_per_row * 8);
            let gx_q8_sc = dev.empty_f32(rows * blocks_per_row);
            let gq5_ref_qs = dev.empty_u32(rows * blocks_per_row * 8);
            let gq5_ref_sc = dev.empty_f32(rows * blocks_per_row);

            norm::fused_post_add_scale_pre_rms_norm_q8_1(
                &dev, &gx, &gw, &gres6, &gpre_w, &gx_q8_qs, &gx_q8_sc, rows, cols, eps, scale5,
            );
            gemv::quantize_f32_to_q8_1(&dev, &gnorm5, &gq5_ref_qs, &gq5_ref_sc, rows, cols);

            let got6_res = dev.read_f32(&gres6).unwrap();
            let got6_qs = dev.read_u32(&gx_q8_qs).unwrap();
            let got6_sc = dev.read_f32(&gx_q8_sc).unwrap();
            let ref_qs = dev.read_u32(&gq5_ref_qs).unwrap();
            let ref_sc = dev.read_f32(&gq5_ref_sc).unwrap();

            for i in 0..(rows * cols) {
                assert!(
                    (got6_res[i] - got5_res[i]).abs() < 1e-4,
                    "q8_1 norm residual mismatch at {i}: {} vs {}",
                    got6_res[i],
                    got5_res[i]
                );
            }
            for b in 0..(rows * blocks_per_row) {
                let d = got6_sc[b];
                assert!(
                    (d - ref_sc[b]).abs() < 1e-4,
                    "q8_1 scale mismatch at blk {b}: {d} vs {}",
                    ref_sc[b]
                );
                for w_i in 0..8usize {
                    let word = got6_qs[b * 8 + w_i];
                    let ref_word = ref_qs[b * 8 + w_i];
                    for lane in 0..4usize {
                        let q = ((word >> (lane * 8)) & 0xFF) as i8;
                        let rq = ((ref_word >> (lane * 8)) & 0xFF) as i8;
                        assert!(
                            (q as i32 - rq as i32).abs() <= 1,
                            "q8_1 quant step mismatch blk={b} word={w_i} lane={lane}: {q} vs {rq}"
                        );
                        let col = (b % blocks_per_row) * 32 + w_i * 4 + lane;
                        let r = b / blocks_per_row;
                        let deq = (q as f32) * d;
                        let expected = got5_norm[r * cols + col];
                        assert!(
                            (deq - expected).abs() < 0.03f32,
                            "q8_1 dequant mismatch at r={r} c={col}: {deq} vs {expected}"
                        );
                    }
                }
            }
        }

        // 6) Fused Q4_0 Gate+Up+GeGLU (rows=65) and PLE Gate+GeLU-Mul (rows=256)
        {
            let k_cols = 256usize;
            let m_inter = 65usize;
            let wg: Vec<f32> = (0..m_inter * k_cols)
                .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                .collect();
            let wu: Vec<f32> = (0..m_inter * k_cols)
                .map(|i| ((i as f32) * 0.043).cos() * 0.6)
                .collect();
            let mut raw_g = Vec::new();
            let mut raw_u = Vec::new();
            for r in 0..m_inter {
                raw_g.extend_from_slice(
                    &quantize_q4_0_row(&wg[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
                raw_u.extend_from_slice(
                    &quantize_q4_0_row(&wu[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.07).sin()).collect();
            let gx_in = dev.create_f32(&x_in);
            let rep_g = repack_q4_0(&raw_g, m_inter, k_cols).unwrap();
            let rep_u = repack_q4_0(&raw_u, m_inter, k_cols).unwrap();
            let go_geglu = dev.empty_f32(m_inter);
            gemv::gemv_q4_0_soa_gate_up_geglu_b1(
                &dev,
                &dev.create_u32(&rep_g.qs),
                &dev.create_u32(&rep_g.scales),
                &dev.create_u32(&rep_u.qs),
                &dev.create_u32(&rep_u.scales),
                &gx_in,
                &go_geglu,
                m_inter,
                k_cols,
                rep_g.scales_per_row_u32,
            );
            let got_geglu = dev.read_f32(&go_geglu).unwrap();
            let bpr4 = (k_cols / 32) * 18;
            let mut dg = vec![0.0f32; k_cols];
            let mut du = vec![0.0f32; k_cols];
            for r in 0..m_inter {
                dequantize_row(DType::Q4_0, &raw_g[r * bpr4..(r + 1) * bpr4], &mut dg).unwrap();
                dequantize_row(DType::Q4_0, &raw_u[r * bpr4..(r + 1) * bpr4], &mut du).unwrap();
                let sg: f32 = dg.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let su: f32 = du.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let gelu = 0.5 * sg * (1.0 + (c_gelu * (sg + 0.044715 * sg * sg * sg)).tanh());
                assert!((got_geglu[r] - gelu * su).abs() < 2e-3);
            }

            let m_ple = 256usize;
            let wp: Vec<f32> = (0..m_ple * k_cols)
                .map(|i| ((i as f32) * 0.027).sin() * 0.5)
                .collect();
            let mut raw_p = Vec::new();
            for r in 0..m_ple {
                raw_p.extend_from_slice(
                    &quantize_q4_0_row(&wp[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep_p = repack_q4_0(&raw_p, m_ple, k_cols).unwrap();
            let ple_off = 17usize;
            let ple_vec: Vec<f32> = (0..ple_off + m_ple + 8)
                .map(|i| ((i as f32) * 0.11).cos())
                .collect();
            let go_ple = dev.empty_f32(m_ple);
            gemv::gemv_q4_0_soa_ple_gate_mul_b1(
                &dev,
                &dev.create_u32(&rep_p.qs),
                &dev.create_u32(&rep_p.scales),
                &gx_in,
                &dev.create_f32(&ple_vec),
                &go_ple,
                m_ple,
                k_cols,
                rep_p.scales_per_row_u32,
                ple_off,
            );
            let got_ple2 = dev.read_f32(&go_ple).unwrap();
            let mut dp = vec![0.0f32; k_cols];
            for r in 0..m_ple {
                dequantize_row(DType::Q4_0, &raw_p[r * bpr4..(r + 1) * bpr4], &mut dp).unwrap();
                let sp: f32 = dp.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let gelu = 0.5 * sp * (1.0 + (c_gelu * (sp + 0.044715 * sp * sp * sp)).tanh());
                assert!((got_ple2[r] - gelu * ple_vec[ple_off + r]).abs() < 2e-3);
            }
        }

        // 7) Decode plane-only FlashAttention (hd=256 and hd=512, F16 and Q8_0 KV cache)
        let kv_len = 9usize;
        let blk_size = 16usize;
        let bt = dev.create_u32(&[0u32]);
        for &d_head in &[256usize, 512usize] {
            for &kv_q8 in &[false, true] {
                let attn_nh = 4usize;
                let attn_nkv = 2usize;
                let row_stride_u32 = if kv_q8 { (d_head / 32) * 9 } else { d_head / 2 };
                let q_vec: Vec<f32> = (0..attn_nh * d_head)
                    .map(|i| ((i as f32) * 0.05).sin())
                    .collect();
                let mut k_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
                let mut v_cache = vec![0u32; blk_size * attn_nkv * row_stride_u32];
                let mut k_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
                let mut v_ref = vec![0.0f32; kv_len * attn_nkv * d_head];
                for t in 0..kv_len {
                    for kh in 0..attn_nkv {
                        let base = (t * attn_nkv + kh) * row_stride_u32;
                        let kv_row_k: Vec<f32> = (0..d_head)
                            .map(|d| ((t * 17 + kh * 7 + d) as f32 * 0.03).sin() * 0.7)
                            .collect();
                        let kv_row_v: Vec<f32> = (0..d_head)
                            .map(|d| ((t * 13 + kh * 11 + d) as f32 * 0.04).cos() * 0.7)
                            .collect();
                        if !kv_q8 {
                            for p in 0..(d_head / 2) {
                                let k0 = f32_to_f16_bits(kv_row_k[p * 2]);
                                let k1 = f32_to_f16_bits(kv_row_k[p * 2 + 1]);
                                let v0 = f32_to_f16_bits(kv_row_v[p * 2]);
                                let v1 = f32_to_f16_bits(kv_row_v[p * 2 + 1]);
                                k_cache[base + p] = (k0 as u32) | ((k1 as u32) << 16);
                                v_cache[base + p] = (v0 as u32) | ((v1 as u32) << 16);
                                k_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                    half::f16::from_bits(k0).to_f32();
                                k_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                    half::f16::from_bits(k1).to_f32();
                                v_ref[(t * attn_nkv + kh) * d_head + p * 2] =
                                    half::f16::from_bits(v0).to_f32();
                                v_ref[(t * attn_nkv + kh) * d_head + p * 2 + 1] =
                                    half::f16::from_bits(v1).to_f32();
                            }
                        } else {
                            for sub in 0..(d_head / 32) {
                                let ks = 0.05f32;
                                let vs = 0.04f32;
                                let ks_b = f32_to_f16_bits(ks);
                                let vs_b = f32_to_f16_bits(vs);
                                k_cache[base + sub * 9] = ks_b as u32;
                                v_cache[base + sub * 9] = vs_b as u32;
                                let ks_f = half::f16::from_bits(ks_b).to_f32();
                                let vs_f = half::f16::from_bits(vs_b).to_f32();
                                for w in 0..8 {
                                    let mut kw = 0u32;
                                    let mut vw = 0u32;
                                    for b_i in 0..4 {
                                        let d = sub * 32 + w * 4 + b_i;
                                        let ki =
                                            (kv_row_k[d] / ks_f).round().clamp(-127.0, 127.0) as i8;
                                        let vi =
                                            (kv_row_v[d] / vs_f).round().clamp(-127.0, 127.0) as i8;
                                        kw |= ((ki as u8) as u32) << (b_i * 8);
                                        vw |= ((vi as u8) as u32) << (b_i * 8);
                                        k_ref[(t * attn_nkv + kh) * d_head + d] =
                                            (ki as f32) * ks_f;
                                        v_ref[(t * attn_nkv + kh) * d_head + d] =
                                            (vi as f32) * vs_f;
                                    }
                                    k_cache[base + sub * 9 + 1 + w] = kw;
                                    v_cache[base + sub * 9 + 1 + w] = vw;
                                }
                            }
                        }
                    }
                }
                let gq = dev.create_f32(&q_vec);
                let gk = dev.create_u32(&k_cache);
                let gv = dev.create_u32(&v_cache);
                let go = dev.empty_f32(attn_nh * d_head);
                let sc = 1.0f32 / (d_head as f32).sqrt();
                attention::flash_attention_ex(
                    &dev,
                    &gq,
                    &bt,
                    &gk,
                    &gv,
                    &go,
                    kv_len - 1,
                    1,
                    attn_nh,
                    attn_nkv,
                    d_head,
                    blk_size,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale: sc,
                        window_size: 4,
                        sinks: None,
                    },
                );
                let gpu_attn = dev.read_f32(&go).unwrap();
                for h_i in 0..attn_nh {
                    let kh = h_i / (attn_nh / attn_nkv);
                    let qh = &q_vec[h_i * d_head..(h_i + 1) * d_head];
                    let t_min = kv_len - 4;
                    let mut scores = Vec::new();
                    let mut mx = f32::NEG_INFINITY;
                    for t in t_min..kv_len {
                        let kr =
                            &k_ref[(t * attn_nkv + kh) * d_head..(t * attn_nkv + kh + 1) * d_head];
                        let s: f32 = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum_e: f32 = exps.iter().sum();
                    for d in 0..d_head {
                        let mut ref_v = 0.0f32;
                        for (idx, t) in (t_min..kv_len).enumerate() {
                            ref_v += (exps[idx] / sum_e) * v_ref[(t * attn_nkv + kh) * d_head + d];
                        }
                        assert!(
                            (gpu_attn[h_i * d_head + d] - ref_v).abs() < 5e-3,
                            "decode attn hd={d_head} q8={kv_q8} h={h_i} d={d}: {} vs {ref_v}",
                            gpu_attn[h_i * d_head + d]
                        );
                    }
                }
            }
        }

        // 8) Half-plane Q4_0 (cols=256), Vec4 Q4_0 (cols=2048), and Vec4 Q8_0 (cols=1024) GEMV parity
        for &(m_rows, k_cols, is_q8) in &[
            (65usize, 256usize, false),
            (65usize, 2048usize, false),
            (65usize, 1024usize, true),
        ] {
            let weights: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.021).sin() * 0.6)
                .collect();
            let x_in: Vec<f32> = (0..k_cols).map(|i| ((i as f32) * 0.033).cos()).collect();
            let gx_in = dev.create_f32(&x_in);
            let gout = dev.empty_f32(m_rows);
            if !is_q8 {
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 18);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q4_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                let rep = repack_q4_0(&raw, m_rows, k_cols).unwrap();
                gemv::gemv_q4_0_soa(
                    &dev,
                    &dev.create_u32(&rep.qs),
                    &dev.create_u32(&rep.scales),
                    &gx_in,
                    &gout,
                    m_rows,
                    k_cols,
                    rep.scales_per_row_u32,
                    1,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let bpr = (k_cols / 32) * 18;
                let mut deq = vec![0.0f32; k_cols];
                for r in 0..m_rows {
                    dequantize_row(DType::Q4_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                    let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    assert!(
                        (gpu[r] - cpu_dot).abs() < 5e-3,
                        "q4 vec4/hp r={r} k={k_cols}"
                    );
                }
            } else {
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&weights[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
                gemv::gemv_q8_0_soa(
                    &dev,
                    &dev.create_u32(&rep.qs),
                    &dev.create_u32(&rep.scales),
                    &gx_in,
                    &gout,
                    m_rows,
                    k_cols,
                    rep.scales_per_row_u32,
                    1,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let bpr = (k_cols / 32) * 34;
                let mut deq = vec![0.0f32; k_cols];
                for r in 0..m_rows {
                    dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                    let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    assert!((gpu[r] - cpu_dot).abs() < 3e-2, "q8 vec4 r={r} k={k_cols}");
                }
            }
        }

        // 9) packed QKV fused RoPE + KV write parity vs separate Q/K/V path
        for &kv_q8 in &[false, true] {
            let p_batch = 2usize;
            let p_nh = 4usize;
            let p_nkv = 2usize;
            let p_hd = 64usize;
            let p_bs = 16usize;
            let rs_u32 = if kv_q8 { (p_hd / 32) * 9 } else { p_hd / 2 };
            let qv: Vec<f32> = (0..p_batch * p_nh * p_hd)
                .map(|i| ((i as f32) * 0.05).sin())
                .collect();
            let kv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                .map(|i| ((i as f32) * 0.07).cos())
                .collect();
            let vv: Vec<f32> = (0..p_batch * p_nkv * p_hd)
                .map(|i| ((i as f32) * 0.09).sin())
                .collect();
            let qnw2: Vec<f32> = (0..p_hd)
                .map(|i| 0.9 + 0.1 * (i as f32 * 0.1).sin())
                .collect();
            let knw2: Vec<f32> = (0..p_hd)
                .map(|i| 1.1 - 0.1 * (i as f32 * 0.1).cos())
                .collect();
            let mut packed = Vec::with_capacity(p_batch * (p_nh + 2 * p_nkv) * p_hd);
            for b in 0..p_batch {
                packed.extend_from_slice(&qv[b * p_nh * p_hd..(b + 1) * p_nh * p_hd]);
                packed.extend_from_slice(&kv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
                packed.extend_from_slice(&vv[b * p_nkv * p_hd..(b + 1) * p_nkv * p_hd]);
            }
            let gq_sep = dev.create_f32(&qv);
            let gk_sep = dev.create_f32(&kv);
            let gv_sep = dev.create_f32(&vv);
            let gq_pk = dev.empty_f32(p_batch * p_nh * p_hd);
            let g_qkv = dev.create_f32(&packed);
            let gqn = dev.create_f32(&qnw2);
            let gkn = dev.create_f32(&knw2);
            let zeros_kv = vec![0u32; p_bs * p_nkv * rs_u32];
            let kc_sep = dev.create_u32(&zeros_kv);
            let vc_sep = dev.create_u32(&zeros_kv);
            let kc_pk = dev.create_u32(&zeros_kv);
            let vc_pk = dev.create_u32(&zeros_kv);
            let mut rcfg_kv = rope::RopeConfig::standard(p_hd, 10000.0, true);
            rcfg_kv.v_rms_norm = true;
            rope::fused_rope_kv_write_ex(
                &dev,
                &gq_sep,
                &gk_sep,
                &gv_sep,
                Some(&gqn),
                Some(&gkn),
                &bt,
                &kc_sep,
                &vc_sep,
                2,
                p_batch,
                p_nh,
                p_nkv,
                p_hd,
                p_bs,
                rs_u32,
                eps,
                kv_q8,
                rcfg_kv,
            );
            rope::fused_rope_kv_write_packed_qkv(
                &dev,
                &g_qkv,
                &gq_pk,
                Some(&gqn),
                Some(&gkn),
                &bt,
                &kc_pk,
                &vc_pk,
                2,
                p_batch,
                p_nh,
                p_nkv,
                p_hd,
                p_bs,
                rs_u32,
                eps,
                kv_q8,
                rcfg_kv,
            );
            assert!(
                max_abs_diff(
                    &dev.read_f32(&gq_pk).unwrap(),
                    &dev.read_f32(&gq_sep).unwrap()
                ) < 1e-5
            );
            assert_eq!(
                dev.read_u32(&kc_pk).unwrap(),
                dev.read_u32(&kc_sep).unwrap()
            );
            assert_eq!(
                dev.read_u32(&vc_pk).unwrap(),
                dev.read_u32(&vc_sep).unwrap()
            );
        }

        // 10) Multi-batch plane FlashAttention & Split-KV FlashDecoding parity (kv_len=80, Q8_0)
        {
            let sp_kv_len = 80usize;
            let sp_bs = 16usize;
            let n_blk = sp_kv_len.div_ceil(sp_bs);
            let sp_bt = dev.create_u32(&(0..n_blk as u32).collect::<Vec<u32>>());
            for &d_head in &[64usize, 128usize, 256usize, 512usize] {
                let nh_s = 4usize;
                let nkv_s = 2usize;
                let rs_u32 = (d_head / 32) * 9;
                let mut kc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
                let mut vc = vec![0u32; n_blk * sp_bs * nkv_s * rs_u32];
                let mut k_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
                let mut v_ref = vec![0.0f32; sp_kv_len * nkv_s * d_head];
                for t in 0..sp_kv_len {
                    for kh in 0..nkv_s {
                        let base = (t * nkv_s + kh) * rs_u32;
                        for sub in 0..(d_head / 32) {
                            let sb = f32_to_f16_bits(0.05);
                            let sf = half::f16::from_bits(sb).to_f32();
                            kc[base + sub * 9] = sb as u32;
                            vc[base + sub * 9] = sb as u32;
                            for w in 0..8 {
                                let mut kw = 0u32;
                                let mut vw = 0u32;
                                for bi in 0..4 {
                                    let d = sub * 32 + w * 4 + bi;
                                    let ki = (((t * 13 + kh * 5 + d) % 31) as i32 - 15) as i8;
                                    let vi = (((t * 17 + kh * 7 + d) % 31) as i32 - 15) as i8;
                                    kw |= ((ki as u8) as u32) << (bi * 8);
                                    vw |= ((vi as u8) as u32) << (bi * 8);
                                    k_ref[(t * nkv_s + kh) * d_head + d] = (ki as f32) * sf;
                                    v_ref[(t * nkv_s + kh) * d_head + d] = (vi as f32) * sf;
                                }
                                kc[base + sub * 9 + 1 + w] = kw;
                                vc[base + sub * 9 + 1 + w] = vw;
                            }
                        }
                    }
                }
                let q_sp: Vec<f32> = (0..nh_s * d_head)
                    .map(|i| ((i as f32) * 0.03).sin())
                    .collect();
                let split_scratch = dev.empty_f32(8 * nh_s * (d_head + 2));
                let go_sp = dev.empty_f32(nh_s * d_head);
                let sc = 1.0f32 / (d_head as f32).sqrt();
                attention::flash_attention_ex_with_split(
                    &dev,
                    &dev.create_f32(&q_sp),
                    &sp_bt,
                    &dev.create_u32(&kc),
                    &dev.create_u32(&vc),
                    &go_sp,
                    Some(&split_scratch),
                    sp_kv_len - 1,
                    1,
                    nh_s,
                    nkv_s,
                    d_head,
                    sp_bs,
                    rs_u32,
                    true,
                    attention::AttnConfig {
                        scale: sc,
                        window_size: 0,
                        sinks: None,
                    },
                );
                let got_sp = dev.read_f32(&go_sp).unwrap();
                for h_i in 0..nh_s {
                    let kh = h_i / (nh_s / nkv_s);
                    let qh = &q_sp[h_i * d_head..(h_i + 1) * d_head];
                    let mut scores = Vec::with_capacity(sp_kv_len);
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..sp_kv_len {
                        let kr = &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                        let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let se: f32 = exps.iter().sum();
                    for d in 0..d_head {
                        let rv: f32 = (0..sp_kv_len)
                            .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                            .sum();
                        assert!((got_sp[h_i * d_head + d] - rv).abs() < 5e-3);
                    }
                }
                // Also verify tiled prefill (`batch = 18`) for `d_head`
                let p_batch = 18usize;
                let p_start = sp_kv_len - p_batch;
                let q_prefill: Vec<f32> = (0..p_batch * nh_s * d_head)
                    .map(|i| ((i as f32) * 0.021).cos())
                    .collect();
                let go_pf = dev.empty_f32(p_batch * nh_s * d_head);
                attention::flash_attention_ex_with_split(
                    &dev,
                    &dev.create_f32(&q_prefill),
                    &sp_bt,
                    &dev.create_u32(&kc),
                    &dev.create_u32(&vc),
                    &go_pf,
                    None,
                    p_start,
                    p_batch,
                    nh_s,
                    nkv_s,
                    d_head,
                    sp_bs,
                    rs_u32,
                    true,
                    attention::AttnConfig {
                        scale: sc,
                        window_size: 0,
                        sinks: None,
                    },
                );
                let got_pf = dev.read_f32(&go_pf).unwrap();
                for b_i in 0..p_batch {
                    let kv_len_b = p_start + b_i + 1;
                    for h_i in 0..nh_s {
                        let kh = h_i / (nh_s / nkv_s);
                        let qh = &q_prefill
                            [(b_i * nh_s + h_i) * d_head..(b_i * nh_s + h_i + 1) * d_head];
                        let mut scores = Vec::with_capacity(kv_len_b);
                        let mut mx = f32::NEG_INFINITY;
                        for t in 0..kv_len_b {
                            let kr =
                                &k_ref[(t * nkv_s + kh) * d_head..(t * nkv_s + kh + 1) * d_head];
                            let s = qh.iter().zip(kr.iter()).map(|(a, b)| a * b).sum::<f32>() * sc;
                            mx = mx.max(s);
                            scores.push(s);
                        }
                        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                        let se: f32 = exps.iter().sum();
                        for d in 0..d_head {
                            let rv: f32 = (0..kv_len_b)
                                .map(|t| (exps[t] / se) * v_ref[(t * nkv_s + kh) * d_head + d])
                                .sum();
                            assert!(
                                (got_pf[(b_i * nh_s + h_i) * d_head + d] - rv).abs() < 5e-3,
                                "prefill d_head={d_head} b={b_i} h={h_i} d={d}"
                            );
                        }
                    }
                }
            }
        }

        // 11) Fused Q8_0 Gate+Up+GeGLU GEMV parity (batch=1)
        {
            let m_rows = 65usize;
            let k_cols = 1024usize;
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.029).cos() * 0.7)
                .collect();
            let w_gate: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.45)
                .collect();
            let w_up: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.45)
                .collect();

            let quant_mat = |w: &[f32]| -> (dubu_core::RepackedQ8_0, Vec<u8>) {
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
                (rep, raw)
            };
            let (rep_g, raw_g) = quant_mat(&w_gate);
            let (rep_u, raw_u) = quant_mat(&w_up);

            let gx_in = dev.create_f32(&x_in);
            let gout = dev.empty_f32(m_rows);
            gemv::gemv_q8_0_soa_gate_up_geglu_b1(
                &dev,
                &dev.create_u32(&rep_g.qs),
                &dev.create_u32(&rep_g.scales),
                &dev.create_u32(&rep_u.qs),
                &dev.create_u32(&rep_u.scales),
                &gx_in,
                &gout,
                m_rows,
                k_cols,
                rep_g.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_g = vec![0.0f32; k_cols];
            let mut deq_u = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g).unwrap();
                dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u).unwrap();
                let dot_g: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let dot_u: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                let s = 0.797_884_6_f32 * dot_g * (1.0 + 0.044_715_f32 * dot_g * dot_g);
                let gelu = 0.5 * dot_g * (1.0 + s.tanh());
                let cpu_val = gelu * dot_u;
                assert!(
                    (gpu[r] - cpu_val).abs() < 6e-2,
                    "q8_0 gate_up_geglu r={r} gpu={} cpu={cpu_val}",
                    gpu[r]
                );
            }
        }

        // 12) Q8_0 SoA GEMM & K-staggered GEMV parity (non-multiples of 64/128 + WMMA bf16/f16)
        for &k_cols in &[256usize, 1024usize] {
            let m_batch = 70usize;
            let n_rows = 130usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| ((i as f32) * 0.019).sin() * 0.4)
                .collect();
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.6)
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
            let gout = dev.empty_f32(m_batch * n_rows);
            gemm::gemm_q8_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &dev.create_f32(&x_in),
                &gout,
                m_batch,
                n_rows,
                k_cols,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(
                max_err < 3e-1,
                "gemm_q8_0_soa max_err={max_err} (k={k_cols}, f16={}, bf16={})",
                dev.supports_cmma_f16_f32,
                dev.supports_cmma_bf16_f32
            );
        }
        {
            let m_rows = 65usize;
            let k_cols = 8192usize;
            let w: Vec<f32> = (0..m_rows * k_cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                .collect();
            let x_in: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.5)
                .collect();
            let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
            for r in 0..m_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
            let gout = dev.empty_f32(m_rows);
            gemv::gemv_q8_0_soa(
                &dev,
                &dev.create_u32(&rep.qs),
                &dev.create_u32(&rep.scales),
                &dev.create_f32(&x_in),
                &gout,
                m_rows,
                k_cols,
                rep.scales_per_row_u32,
                1,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq = vec![0.0f32; k_cols];
            for r in 0..m_rows {
                dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                let cpu_dot: f32 = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    (gpu[r] - cpu_dot).abs() < 1e-1,
                    "q8 coalesced_pair r={r} gpu={} cpu={cpu_dot}",
                    gpu[r]
                );
            }
        }

        // 13) Q8_1 quant + dp4a GEMV (quad + K-staggered pair + GateUpGeGLU) & Split-K GEMM parity
        if dev.supports_f16 {
            for &k_cols in &[1024usize, 8192usize] {
                let m_rows = 65usize;
                let w: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.35)
                    .collect();
                let x_in: Vec<f32> = (0..k_cols)
                    .map(|i| ((i as f32) * 0.029).cos() * 0.65)
                    .collect();
                let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                for r in 0..m_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                let rep = repack_q8_0(&raw, m_rows, k_cols).unwrap();
                let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(k_cols / 32);
                let g_qs = dev.create_u32(&rep.qs);
                let g_sc = dev.create_u32(&rep.scales);
                let gx_f32 = dev.create_f32(&x_in);
                gemv::quantize_f32_to_q8_1(&dev, &gx_f32, &x_qs, &x_scales, 1, k_cols);
                let bpr = (k_cols / 32) * 34;
                let mut deq = vec![0.0f32; k_cols];
                let mut cpu_dots = vec![0.0f32; m_rows];
                for (r, slot) in cpu_dots.iter_mut().enumerate().take(m_rows) {
                    dequantize_row(DType::Q8_0, &raw[r * bpr..(r + 1) * bpr], &mut deq).unwrap();
                    *slot = deq.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                }

                for rpp in [1u32, 2, 4] {
                    let gout = dev.empty_f32(m_rows);
                    let cdim = (dev.profile.plane_dim * if rpp == 2 { 1 } else { 4 })
                        .max(dev.profile.plane_dim);
                    gemv::gemv_q8_0_q8_1_b1_with_rpp(
                        &dev,
                        &g_qs,
                        &g_sc,
                        &x_qs,
                        &x_scales,
                        &gout,
                        m_rows,
                        k_cols,
                        k_cols / 4,
                        rep.scales_per_row_u32,
                        rpp,
                        cdim,
                    );
                    let gpu = dev.read_f32(&gout).unwrap();
                    let max_err = gpu
                        .iter()
                        .zip(cpu_dots.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err < 3e-1,
                        "gemv_q8_0_q8_1_b1 rpp={rpp} k={k_cols} max_err={max_err}"
                    );

                    let gout_f16s = dev.empty_f32(m_rows);
                    gemv::gemv_q8_0_soa_f16s_b1_with_rpp(
                        &dev,
                        &g_qs,
                        &g_sc,
                        &gx_f32,
                        &gout_f16s,
                        m_rows,
                        k_cols,
                        k_cols / 4,
                        rep.scales_per_row_u32,
                        rpp,
                        cdim,
                    );
                    let gpu_f16s = dev.read_f32(&gout_f16s).unwrap();
                    let max_err_f16s = gpu_f16s
                        .iter()
                        .zip(cpu_dots.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err_f16s < 1e-1,
                        "gemv_q8_0_soa_f16s_b1 rpp={rpp} k={k_cols} max_err={max_err_f16s}"
                    );
                }
            }

            {
                let m_rows = 65usize;
                let k_cols = 1024usize;
                let x_in: Vec<f32> = (0..k_cols)
                    .map(|i| ((i as f32) * 0.031).cos() * 0.65)
                    .collect();
                let wg: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                    .collect();
                let wu: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.021).cos() * 0.4)
                    .collect();
                let quant_m = |w: &[f32]| -> (dubu_core::RepackedQ8_0, Vec<u8>) {
                    let mut raw = Vec::with_capacity(m_rows * (k_cols / 32) * 34);
                    for r in 0..m_rows {
                        raw.extend_from_slice(
                            &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                        );
                    }
                    (repack_q8_0(&raw, m_rows, k_cols).unwrap(), raw)
                };
                let (rep_g, raw_g) = quant_m(&wg);
                let (rep_u, raw_u) = quant_m(&wu);
                let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(k_cols / 32);
                gemv::quantize_f32_to_q8_1(
                    &dev,
                    &dev.create_f32(&x_in),
                    &x_qs,
                    &x_scales,
                    1,
                    k_cols,
                );
                let gout = dev.empty_f32(m_rows);
                gemv::gemv_q8_0_q8_1_gate_up_geglu_b1(
                    &dev,
                    &dev.create_u32(&rep_g.qs),
                    &dev.create_u32(&rep_g.scales),
                    &dev.create_u32(&rep_u.qs),
                    &dev.create_u32(&rep_u.scales),
                    &x_qs,
                    &x_scales,
                    &gout,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep_g.scales_per_row_u32,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let bpr = (k_cols / 32) * 34;
                let mut deq_g = vec![0.0f32; k_cols];
                let mut deq_u = vec![0.0f32; k_cols];
                let mut max_err = 0.0f32;
                for r in 0..m_rows {
                    dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g)
                        .unwrap();
                    dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u)
                        .unwrap();
                    let dg: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    let du: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                    let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                    max_err = max_err.max((gpu[r] - cpu_val).abs());
                }
                assert!(
                    max_err < 2e-1,
                    "gemv_q8_0_q8_1_gate_up_geglu_b1 max_err={max_err}"
                );
            }

            {
                // Fused Gate + Up + GeGLU emitting Q8_1 directly, chained into `gemv_q8_0_q8_1_b1`
                let m_rows = 64usize;
                let k_cols = 1024usize;
                let d_rows = 64usize;
                let x_in: Vec<f32> = (0..k_cols)
                    .map(|i| ((i as f32) * 0.031).cos() * 0.65)
                    .collect();
                let wg: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                    .collect();
                let wu: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.021).cos() * 0.4)
                    .collect();
                let wd: Vec<f32> = (0..d_rows * m_rows)
                    .map(|i| ((i as f32) * 0.019).sin() * 0.3)
                    .collect();
                let quant_m =
                    |w: &[f32], r_cnt: usize, c_cnt: usize| -> (dubu_core::RepackedQ8_0, Vec<u8>) {
                        let mut raw = Vec::with_capacity(r_cnt * (c_cnt / 32) * 34);
                        for r in 0..r_cnt {
                            raw.extend_from_slice(
                                &quantize_q8_0_row(&w[r * c_cnt..(r + 1) * c_cnt]).unwrap(),
                            );
                        }
                        (repack_q8_0(&raw, r_cnt, c_cnt).unwrap(), raw)
                    };
                let (rep_g, raw_g) = quant_m(&wg, m_rows, k_cols);
                let (rep_u, raw_u) = quant_m(&wu, m_rows, k_cols);
                let (rep_d, raw_d) = quant_m(&wd, d_rows, m_rows);
                let x_qs = dev.empty_u32((k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(k_cols / 32);
                gemv::quantize_f32_to_q8_1(
                    &dev,
                    &dev.create_f32(&x_in),
                    &x_qs,
                    &x_scales,
                    1,
                    k_cols,
                );
                let out_qs = dev.empty_u32((m_rows / 4).next_multiple_of(4));
                let out_scales = dev.empty_f32(m_rows / 32);
                let g_gqs = dev.create_u32(&rep_g.qs);
                let g_gsc = dev.create_u32(&rep_g.scales);
                let g_uqs = dev.create_u32(&rep_u.qs);
                let g_usc = dev.create_u32(&rep_u.scales);
                gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1(
                    &dev,
                    &g_gqs,
                    &g_gsc,
                    &g_uqs,
                    &g_usc,
                    &x_qs,
                    &x_scales,
                    &out_qs,
                    &out_scales,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep_g.scales_per_row_u32,
                );

                let qs_host = dev.read_u32(&out_qs).unwrap();
                let sc_host = dev.read_f32(&out_scales).unwrap();
                let mut deq_act = vec![0.0f32; m_rows];
                for blk in 0..(m_rows / 32) {
                    let d = sc_host[blk];
                    for w in 0..8 {
                        let packed = qs_host[blk * 8 + w];
                        for bi in 0..4 {
                            let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                            deq_act[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                        }
                    }
                }

                let bpr = (k_cols / 32) * 34;
                let mut deq_g = vec![0.0f32; k_cols];
                let mut deq_u = vec![0.0f32; k_cols];
                let mut cpu_act = vec![0.0f32; m_rows];
                let mut act_err = 0.0f32;
                for r in 0..m_rows {
                    dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g)
                        .unwrap();
                    dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u)
                        .unwrap();
                    let dg: f32 = deq_g.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    let du: f32 = deq_u.iter().zip(x_in.iter()).map(|(a, b)| a * b).sum();
                    let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                    let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                    cpu_act[r] = cpu_val;
                    act_err = act_err.max((deq_act[r] - cpu_val).abs());
                }
                assert!(
                    act_err < 2.5e-1,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1 act_err={act_err}"
                );

                // Chain into down projection GEMV
                let gout_down = dev.empty_f32(d_rows);
                gemv::gemv_q8_0_q8_1_b1(
                    &dev,
                    &dev.create_u32(&rep_d.qs),
                    &dev.create_u32(&rep_d.scales),
                    &out_qs,
                    &out_scales,
                    &gout_down,
                    d_rows,
                    m_rows,
                    m_rows / 4,
                    rep_d.scales_per_row_u32,
                );
                let gpu_down = dev.read_f32(&gout_down).unwrap();
                let d_bpr = (m_rows / 32) * 34;
                let mut deq_d = vec![0.0f32; m_rows];
                let mut down_err = 0.0f32;
                for r in 0..d_rows {
                    dequantize_row(DType::Q8_0, &raw_d[r * d_bpr..(r + 1) * d_bpr], &mut deq_d)
                        .unwrap();
                    let cpu_val: f32 = deq_d.iter().zip(cpu_act.iter()).map(|(a, b)| a * b).sum();
                    down_err = down_err.max((gpu_down[r] - cpu_val).abs());
                }
                assert!(
                    down_err < 5e-1,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_b1->down err={down_err}"
                );
            }

            for batch in [2usize, 4, 6, 8] {
                let m_rows = 64usize;
                let k_cols = 512usize;
                let d_rows = 64usize;
                let x_in: Vec<f32> = (0..batch * k_cols)
                    .map(|i| ((i as f32) * 0.029).cos() * 0.6)
                    .collect();
                let wg: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.35)
                    .collect();
                let wu: Vec<f32> = (0..m_rows * k_cols)
                    .map(|i| ((i as f32) * 0.021).cos() * 0.35)
                    .collect();
                let wd: Vec<f32> = (0..d_rows * m_rows)
                    .map(|i| ((i as f32) * 0.019).sin() * 0.25)
                    .collect();
                let quant_m =
                    |w: &[f32], r_cnt: usize, c_cnt: usize| -> (dubu_core::RepackedQ8_0, Vec<u8>) {
                        let mut raw = Vec::with_capacity(r_cnt * (c_cnt / 32) * 34);
                        for r in 0..r_cnt {
                            raw.extend_from_slice(
                                &quantize_q8_0_row(&w[r * c_cnt..(r + 1) * c_cnt]).unwrap(),
                            );
                        }
                        (repack_q8_0(&raw, r_cnt, c_cnt).unwrap(), raw)
                    };
                let (rep_g, raw_g) = quant_m(&wg, m_rows, k_cols);
                let (rep_u, raw_u) = quant_m(&wu, m_rows, k_cols);
                let (rep_d, raw_d) = quant_m(&wd, d_rows, m_rows);
                let x_qs = dev.empty_u32((batch * k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(batch * (k_cols / 32));
                gemv::quantize_f32_to_q8_1(
                    &dev,
                    &dev.create_f32(&x_in),
                    &x_qs,
                    &x_scales,
                    batch,
                    k_cols,
                );
                let out_qs = dev.empty_u32((batch * m_rows / 4).next_multiple_of(4));
                let out_scales = dev.empty_f32(batch * (m_rows / 32));
                gemv::gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch(
                    &dev,
                    &dev.create_u32(&rep_g.qs),
                    &dev.create_u32(&rep_g.scales),
                    &dev.create_u32(&rep_u.qs),
                    &dev.create_u32(&rep_u.scales),
                    &x_qs,
                    &x_scales,
                    &out_qs,
                    &out_scales,
                    m_rows,
                    k_cols,
                    k_cols / 4,
                    rep_g.scales_per_row_u32,
                    batch,
                );

                let qs_host = dev.read_u32(&out_qs).unwrap();
                let sc_host = dev.read_f32(&out_scales).unwrap();
                let mut deq_act = vec![0.0f32; batch * m_rows];
                let blks_per_tok = m_rows / 32;
                for t in 0..batch {
                    for blk in 0..blks_per_tok {
                        let gb = t * blks_per_tok + blk;
                        let d = sc_host[gb];
                        for w in 0..8 {
                            let packed = qs_host[gb * 8 + w];
                            for bi in 0..4 {
                                let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                                deq_act[t * m_rows + blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                            }
                        }
                    }
                }

                let bpr = (k_cols / 32) * 34;
                let mut deq_g = vec![0.0f32; k_cols];
                let mut deq_u = vec![0.0f32; k_cols];
                let mut cpu_act = vec![0.0f32; batch * m_rows];
                let mut act_err = 0.0f32;
                let mut rel_q_err = 0.0f32;
                let mut max_q8_step = 0.0f32;
                for t in 0..batch {
                    let x_tok = &x_in[t * k_cols..(t + 1) * k_cols];
                    for r in 0..m_rows {
                        dequantize_row(DType::Q8_0, &raw_g[r * bpr..(r + 1) * bpr], &mut deq_g)
                            .unwrap();
                        dequantize_row(DType::Q8_0, &raw_u[r * bpr..(r + 1) * bpr], &mut deq_u)
                            .unwrap();
                        let dg: f32 = deq_g.iter().zip(x_tok.iter()).map(|(a, b)| a * b).sum();
                        let du: f32 = deq_u.iter().zip(x_tok.iter()).map(|(a, b)| a * b).sum();
                        let s = 0.797_884_6_f32 * dg * (1.0 + 0.044_715_f32 * dg * dg);
                        let cpu_val = 0.5 * dg * (1.0 + s.tanh()) * du;
                        cpu_act[t * m_rows + r] = cpu_val;
                        act_err = act_err.max((deq_act[t * m_rows + r] - cpu_val).abs());
                    }
                    for blk in 0..blks_per_tok {
                        let base = t * m_rows + blk * 32;
                        let amax = cpu_act[base..base + 32]
                            .iter()
                            .fold(0.0f32, |m, &v| m.max(v.abs()));
                        let d = amax / 127.0;
                        max_q8_step = max_q8_step.max(d);
                        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                        for j in 0..32 {
                            let cpu_q = (cpu_act[base + j] * inv).round().clamp(-127.0, 127.0) * d;
                            rel_q_err =
                                rel_q_err.max((deq_act[base + j] - cpu_q).abs() / amax.max(1.0));
                        }
                    }
                }
                assert!(
                    act_err < max_q8_step * 0.75 + 0.25,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch b={batch} act_err={act_err} max_q8_step={max_q8_step}"
                );
                assert!(
                    rel_q_err < 1.5e-2,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch b={batch} rel_q_err={rel_q_err}"
                );

                let gout_down = dev.empty_f32(batch * d_rows);
                gemv::gemv_q8_0_q8_1_small_batch(
                    &dev,
                    &dev.create_u32(&rep_d.qs),
                    &dev.create_u32(&rep_d.scales),
                    &out_qs,
                    &out_scales,
                    &gout_down,
                    d_rows,
                    m_rows,
                    m_rows / 4,
                    rep_d.scales_per_row_u32,
                    batch,
                );
                let gpu_down = dev.read_f32(&gout_down).unwrap();
                let d_bpr = (m_rows / 32) * 34;
                let mut deq_d = vec![0.0f32; m_rows];
                let mut down_err_vs_deq = 0.0f32;
                let mut down_err_vs_cpu = 0.0f32;
                for t in 0..batch {
                    let act_deq = &deq_act[t * m_rows..(t + 1) * m_rows];
                    let act_cpu = &cpu_act[t * m_rows..(t + 1) * m_rows];
                    for r in 0..d_rows {
                        dequantize_row(DType::Q8_0, &raw_d[r * d_bpr..(r + 1) * d_bpr], &mut deq_d)
                            .unwrap();
                        let deq_val: f32 =
                            deq_d.iter().zip(act_deq.iter()).map(|(a, b)| a * b).sum();
                        let cpu_val: f32 =
                            deq_d.iter().zip(act_cpu.iter()).map(|(a, b)| a * b).sum();
                        down_err_vs_deq =
                            down_err_vs_deq.max((gpu_down[t * d_rows + r] - deq_val).abs());
                        down_err_vs_cpu =
                            down_err_vs_cpu.max((gpu_down[t * d_rows + r] - cpu_val).abs());
                    }
                }
                assert!(
                    down_err_vs_deq < 1e-2,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch->down b={batch} err_vs_deq={down_err_vs_deq}"
                );
                assert!(
                    down_err_vs_cpu < 3.5,
                    "gemv_q8_0_q8_1_gate_up_geglu_q8_1_small_batch->down b={batch} err_vs_cpu={down_err_vs_cpu}"
                );
            }

            {
                let m_batch = 70usize;
                let n_rows = 130usize;
                let k_cols = 4096usize;
                let w: Vec<f32> = (0..n_rows * k_cols)
                    .map(|i| ((i as f32) * 0.015).sin() * 0.25)
                    .collect();
                let x_in: Vec<f32> = (0..m_batch * k_cols)
                    .map(|i| ((i as f32) * 0.027).cos() * 0.45)
                    .collect();
                let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
                for r in 0..n_rows {
                    raw.extend_from_slice(
                        &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                    );
                }
                let rep = repack_q8_0(&raw, n_rows, k_cols).unwrap();
                let gout = dev.empty_f32(m_batch * n_rows);
                let scratch = dev.empty_f32(m_batch * n_rows * 4);
                let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
                gemm::gemm_q8_0_soa_with_scratch(
                    &dev,
                    &dev.create_u32(&rep.qs),
                    &dev.create_u32(&rep.scales),
                    &dev.create_f32(&x_in),
                    &gout,
                    Some(&scratch),
                    Some(&x_qs),
                    Some(&x_scales),
                    m_batch,
                    n_rows,
                    k_cols,
                    k_cols / 4,
                    rep.scales_per_row_u32,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let bpr = (k_cols / 32) * 34;
                let mut deq_w = vec![0.0f32; n_rows * k_cols];
                for r in 0..n_rows {
                    dequantize_row(
                        DType::Q8_0,
                        &raw[r * bpr..(r + 1) * bpr],
                        &mut deq_w[r * k_cols..(r + 1) * k_cols],
                    )
                    .unwrap();
                }
                let mut max_err = 0.0f32;
                for b in 0..m_batch {
                    for r in 0..n_rows {
                        let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                        let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                        let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                        max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                    }
                }
                assert!(
                    max_err < 5e-1,
                    "gemm_q8_0_soa_with_scratch split-k max_err={max_err}"
                );
            }
        }

        // Power-of-two padded repack_q8_0_bytes + large-K WMMA scale overflow guard
        {
            let k_cols = 4096usize;
            let n_rows = 66usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.3)
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
            assert_eq!(rep.qs_row_stride_u32, 1088);
            let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
            let sc_buf = dev.create_u32_from_vec_u8(rep.scales);

            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }

            let x1: Vec<f32> = (0..k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.5)
                .collect();
            let gx1 = dev.create_f32(&x1);
            let gout1 = dev.empty_f32(n_rows);
            gemv::gemv_q8_0_soa_strided(
                &dev,
                &qs_buf,
                &sc_buf,
                &gx1,
                &gout1,
                n_rows,
                k_cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
                1,
            );
            let gpu1 = dev.read_f32(&gout1).unwrap();
            for r in 0..n_rows {
                let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                let cpu_val: f32 = x1.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                assert!(
                    (gpu1[r] - cpu_val).abs() < 2e-1,
                    "padded gemv r={r} gpu={} cpu={cpu_val}",
                    gpu1[r]
                );
            }

            for &m_batch in &[9usize, 64usize, 130usize] {
                let x_in: Vec<f32> = (0..m_batch * k_cols)
                    .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                    .collect();
                let gout = dev.empty_f32(m_batch * n_rows);
                let scratch = dev.empty_f32(m_batch * n_rows * 4);
                let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
                gemm::gemm_q8_0_soa_with_scratch(
                    &dev,
                    &qs_buf,
                    &sc_buf,
                    &dev.create_f32(&x_in),
                    &gout,
                    Some(&scratch),
                    Some(&x_qs),
                    Some(&x_scales),
                    m_batch,
                    n_rows,
                    k_cols,
                    rep.qs_row_stride_u32,
                    rep.scales_per_row_u32,
                );
                let gpu = dev.read_f32(&gout).unwrap();
                let mut max_err = 0.0f32;
                for b in 0..m_batch {
                    for r in 0..n_rows {
                        let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                        let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                        let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                        max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                    }
                }
                assert!(max_err < 5e-1, "padded gemm m={m_batch} max_err={max_err}");
            }
        }
        // Batch=130, rows=140, cols=256 exercising 128x128 tile boundary + tails
        {
            let m_batch = 130usize;
            let n_rows = 140usize;
            let k_cols = 256usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| ((i as f32) * 0.029).sin() * 0.35)
                .collect();
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| ((i as f32) * 0.031).cos() * 0.45)
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
            let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
            let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &qs_buf,
                &sc_buf,
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }
            let mut max_err = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    max_err = max_err.max((gpu[b * n_rows + r] - cpu_val).abs());
                }
            }
            assert!(max_err < 2e-1, "batch=130 cols=256 gemm max_err={max_err}");
        }
        {
            let m_batch = 9usize;
            let n_rows = 32usize;
            let k_cols = 21504usize;
            let w: Vec<f32> = (0..n_rows * k_cols)
                .map(|i| (((i as f32) * 0.013).sin() + 0.5) * 0.02)
                .collect();
            let x_in: Vec<f32> = (0..m_batch * k_cols)
                .map(|i| {
                    if i % 97 == 0 {
                        40000.0
                    } else {
                        (((i as f32) * 0.019).cos() + 1.5) * 1000.0
                    }
                })
                .collect();
            let mut raw = Vec::with_capacity(n_rows * (k_cols / 32) * 34);
            for r in 0..n_rows {
                raw.extend_from_slice(
                    &quantize_q8_0_row(&w[r * k_cols..(r + 1) * k_cols]).unwrap(),
                );
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, n_rows, k_cols, true).unwrap();
            let qs_buf = dev.create_u32_from_vec_u8(rep.qs);
            let sc_buf = dev.create_u32_from_vec_u8(rep.scales);
            let gout = dev.empty_f32(m_batch * n_rows);
            let scratch = dev.empty_f32(m_batch * n_rows * 4);
            let x_qs = dev.empty_u32((m_batch * k_cols / 4).next_multiple_of(4));
            let x_scales = dev.empty_f32(m_batch * (k_cols / 32));
            gemm::gemm_q8_0_soa_with_scratch(
                &dev,
                &qs_buf,
                &sc_buf,
                &dev.create_f32(&x_in),
                &gout,
                Some(&scratch),
                Some(&x_qs),
                Some(&x_scales),
                m_batch,
                n_rows,
                k_cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            let bpr = (k_cols / 32) * 34;
            let mut deq_w = vec![0.0f32; n_rows * k_cols];
            for r in 0..n_rows {
                dequantize_row(
                    DType::Q8_0,
                    &raw[r * bpr..(r + 1) * bpr],
                    &mut deq_w[r * k_cols..(r + 1) * k_cols],
                )
                .unwrap();
            }
            let mut max_rel = 0.0f32;
            for b in 0..m_batch {
                for r in 0..n_rows {
                    let xr = &x_in[b * k_cols..(b + 1) * k_cols];
                    let wr = &deq_w[r * k_cols..(r + 1) * k_cols];
                    let cpu_val: f32 = xr.iter().zip(wr.iter()).map(|(a, b)| a * b).sum();
                    assert!(
                        gpu[b * n_rows + r].is_finite(),
                        "non-finite output at ({b},{r})"
                    );
                    let rel = (gpu[b * n_rows + r] - cpu_val).abs() / cpu_val.abs().max(1.0);
                    max_rel = max_rel.max(rel);
                }
            }
            assert!(max_rel < 2e-2, "large-K gemm max_rel={max_rel}");
        }
    }

    #[test]
    fn gpu_fwht_block32_parity() {
        let dev = test_device();
        let n = 512usize;
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.037).sin() * 2.1 + ((i as f32) * 0.11).cos() * 0.4)
            .collect();
        let mut cpu_ref = x.clone();
        dubu_core::fwht_blocks32(&mut cpu_ref).unwrap();

        let gx = dev.create_f32(&x);
        let go_shared = dev.empty_f32(n);
        uma_quant_kernels::fwht_block32_shared(&dev, &gx, &go_shared, n);
        let gpu_shared = dev.read_f32(&go_shared).unwrap();
        assert!(
            max_abs_diff(&gpu_shared, &cpu_ref) < 1e-4,
            "fwht shared diff={}",
            max_abs_diff(&gpu_shared, &cpu_ref)
        );

        let go_shuf = dev.empty_f32(n);
        uma_quant_kernels::fwht_block32_shuffle(&dev, &gx, &go_shuf, n);
        let gpu_shuf = dev.read_f32(&go_shuf).unwrap();
        assert!(
            max_abs_diff(&gpu_shuf, &cpu_ref) < 1e-4,
            "fwht shuffle diff={}",
            max_abs_diff(&gpu_shuf, &cpu_ref)
        );
    }

    #[test]
    fn gpu_uma_quant_all_formats_parity() {
        let dev = test_device();
        let rows = 13usize; // non-multiple of 4 to test Row-Quad tail bounds
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let base = ((i as f32) * 0.0173).sin() * 0.25 + ((i as f32) * 0.043).cos() * 0.15;
                if i % 89 == 5 { base * 8.0 } else { base }
            })
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.029).cos() * 0.9 + ((c as f32) * 0.07).sin() * 0.2)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut x_rot).unwrap();

        let gx = dev.create_f32(&x);
        let gx_rot = dev.create_f32(&x_rot);
        let gout = dev.empty_f32(rows);

        // 1. UQ4_BF (both scalar & vec4 128-bit load variants)
        {
            let q = dubu_core::quantize_uq4_bf(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uq4_bf_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_qs = dev.create_u32(&q.qs);
            let g_sm = dev.create_u32(&q.scales_mins);

            uma_quant_kernels::gemv_uq4_bf_rowquad(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
            let gpu_s = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_s, &cpu) < 1e-3,
                "uq4_bf scalar diff={}",
                max_abs_diff(&gpu_s, &cpu)
            );

            uma_quant_kernels::gemv_uq4_bf_vec4(&dev, &g_qs, &g_sm, &gx, &gout, rows, cols);
            let gpu_v = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_v, &cpu) < 1e-3,
                "uq4_bf vec4 diff={}",
                max_abs_diff(&gpu_v, &cpu)
            );
        }

        // 2. UMx4H (both SMEM LUT & Register-file plane_shuffle LUT)
        {
            let q = dubu_core::quantize_umx4_h(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_umx4_h_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_qs = dev.create_u32(&q.qs);
            let g_sc = dev.create_u32(&q.scales);

            uma_quant_kernels::gemv_umx4_h_rowquad(
                &dev, &g_qs, &g_sc, &gx_rot, &gout, rows, cols, false,
            );
            let gpu_sm = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_sm, &cpu) < 1e-3,
                "umx4_h smem diff={}",
                max_abs_diff(&gpu_sm, &cpu)
            );

            uma_quant_kernels::gemv_umx4_h_rowquad(
                &dev, &g_qs, &g_sc, &gx_rot, &gout, rows, cols, true,
            );
            let gpu_rg = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_rg, &cpu) < 1e-3,
                "umx4_h arith diff={}",
                max_abs_diff(&gpu_rg, &cpu)
            );
        }

        // 3A. U3_BP
        {
            let q = dubu_core::quantize_u3_bp(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u3_bp_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            uma_quant_kernels::gemv_u3_bp_rowquad(&dev, &g_bp, &g_sc, &gx_rot, &gout, rows, cols);
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u3_bp diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 3B. U3_TMAC
        {
            let q = dubu_core::quantize_u3_tmac(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u3_tmac_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.bitplanes);
            let g_sc = dev.create_u32(&q.scales);
            uma_quant_kernels::gemv_u3_tmac_rowquad(&dev, &g_bp, &g_sc, &gx_rot, &gout, rows, cols);
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u3_tmac diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 4. U4D_LAT
        {
            let q = dubu_core::quantize_u4d_lat(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u4d_lat_row(&q, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_c = dev.create_u32(&q.codes);
            let g_s = dev.create_u32(&q.scales);
            let g_cb = dev.create_f32(&dubu_core::codebook_4d_flat());
            uma_quant_kernels::gemv_u4d_lat_rowquad(
                &dev, &g_c, &g_s, &g_cb, &gx_rot, &gout, rows, cols,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "u4d_lat diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 5. U_PROG24 (Draft B=1 & Verify B=4)
        {
            let q = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
            let mut rec_d = vec![0.0f32; rows * cols];
            let mut rec_f = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(
                    &q,
                    r,
                    &mut rec_d[r * cols..(r + 1) * cols],
                    true,
                )
                .unwrap();
                dubu_core::dequantize_uprog24_row(
                    &q,
                    r,
                    &mut rec_f[r * cols..(r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            let cpu_d = dubu_core::cpu_matvec_f32(&rec_d, &x, rows, cols, 1);
            let g_hi = dev.create_u32(&q.plane_hi);
            let g_lo = dev.create_u32(&q.plane_lo);
            let g_sc = dev.create_u32(&q.scales);

            uma_quant_kernels::gemv_uprog24_draft(&dev, &g_hi, &g_sc, &gx_rot, &gout, rows, cols);
            let gpu_d = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_d, &cpu_d) < 1e-3,
                "uprog24 draft diff={}",
                max_abs_diff(&gpu_d, &cpu_d)
            );

            let batch = 4usize;
            let xb: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.031).sin())
                .collect();
            let mut xb_rot = xb.clone();
            dubu_core::fwht_blocks32(&mut xb_rot).unwrap();
            let cpu_f = dubu_core::cpu_matvec_f32(&rec_f, &xb, rows, cols, batch);
            let g_xb = dev.create_f32(&xb_rot);
            let g_outb = dev.empty_f32(batch * rows);
            uma_quant_kernels::gemv_uprog24_verify(
                &dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_outb, rows, cols, batch,
            );
            let gpu_f = dev.read_f32(&g_outb).unwrap();
            assert!(
                max_abs_diff(&gpu_f, &cpu_f) < 1e-3,
                "uprog24 verify b4 diff={}",
                max_abs_diff(&gpu_f, &cpu_f)
            );

            if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
                let cpu_f_1 = dubu_core::cpu_matvec_f32(&rec_f, &x, rows, cols, 1);
                let g_xq8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
                let g_xq8_sc = dev.empty_f32(cols / 32);
                uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &g_xq8_qs, &g_xq8_sc, cols);
                uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                    &dev, &g_hi, &g_lo, &g_sc, &g_xq8_qs, &g_xq8_sc, &gout, rows, cols,
                );
                let gpu_dp4a = dev.read_f32(&gout).unwrap();
                let diff = max_abs_diff(&gpu_dp4a, &cpu_f_1);
                assert!(diff < 0.05, "uprog24 dp4a diff={diff}");
            }
        }

        // 6. U_TQ16 (LUT & mulshift) & U_DTQ34
        {
            let lut = dubu_core::ternary_lut_256();
            let g_lut = dev.create_u32(&lut);

            let q1 = dubu_core::quantize_utq16(&w, rows, cols).unwrap();
            let mut rec1 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_utq16_row(&q1, r, &mut rec1[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu1 = dubu_core::cpu_matvec_f32(&rec1, &x, rows, cols, 1);
            let g_t = dev.create_u32(&q1.trits);
            let g_s = dev.create_u32(&q1.scales);

            uma_quant_kernels::gemv_utq16_rowquad(
                &dev,
                &g_t,
                &g_s,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q1.blocks_per_row,
                false,
            );
            let gpu1_lut = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu1_lut, &cpu1) < 1e-3,
                "utq16 lut diff={}",
                max_abs_diff(&gpu1_lut, &cpu1)
            );

            uma_quant_kernels::gemv_utq16_rowquad(
                &dev,
                &g_t,
                &g_s,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q1.blocks_per_row,
                true,
            );
            let gpu1_ms = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu1_ms, &cpu1) < 1e-3,
                "utq16 mulshift diff={}",
                max_abs_diff(&gpu1_ms, &cpu1)
            );

            let q2 = dubu_core::quantize_udtq34(&w, rows, cols).unwrap();
            let mut rec2 = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_udtq34_row(&q2, r, &mut rec2[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu2 = dubu_core::cpu_matvec_f32(&rec2, &x, rows, cols, 1);
            let g_t1 = dev.create_u32(&q2.trits1);
            let g_t2 = dev.create_u32(&q2.trits2);
            let g_s1 = dev.create_u32(&q2.scales1);
            let g_s2 = dev.create_u32(&q2.scales2);
            uma_quant_kernels::gemv_udtq34_rowquad(
                &dev,
                &g_t1,
                &g_t2,
                &g_s1,
                &g_s2,
                &g_lut,
                &gx,
                &gout,
                rows,
                cols,
                q2.blocks_per_row,
            );
            let gpu2 = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu2, &cpu2) < 1e-3,
                "udtq34 diff={}",
                max_abs_diff(&gpu2, &cpu2)
            );
        }

        // 7. U_SPQ3
        {
            let q = dubu_core::quantize_uspq3(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uspq3_row(&q, r, &mut rec[r * cols..(r + 1) * cols]).unwrap();
            }
            let cpu = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, 1);
            let g_bp = dev.create_u32(&q.dense.bitplanes);
            let g_sc = dev.create_u32(&q.dense.scales);
            let g_outl = dev.create_u32(&q.outliers);
            uma_quant_kernels::gemv_uspq3_rowquad(
                &dev, &g_bp, &g_sc, &g_outl, &gx, &gout, rows, cols,
            );
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 1e-3,
                "uspq3 diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }

        // 8. KV_Q4_H Barrier-Free FlashAttention parity vs CPU online softmax over quantized KV
        {
            let n_heads = 4usize;
            let n_kv_heads = 2usize;
            let hd = 128usize;
            let block_size = 16usize;
            let kv_len = 40usize;
            let row_stride_u32 = 17usize;
            let n_blocks = kv_len.div_ceil(block_size);

            let q_vec: Vec<f32> = (0..n_heads * hd)
                .map(|i| ((i as f32) * 0.09).sin() * 0.5)
                .collect();
            let mut q_rot = q_vec.clone();
            dubu_core::fwht_blocks32(&mut q_rot).unwrap();

            let mut k_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
            let mut v_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
            let mut k_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
            let mut v_rec = vec![0.0f32; kv_len * n_kv_heads * hd];

            for pos in 0..(n_blocks * block_size) {
                for kh in 0..n_kv_heads {
                    let kf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 13 + kh * 7 + d) as f32) * 0.05).sin() * 0.7)
                        .collect();
                    let vf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 17 + kh * 11 + d) as f32) * 0.04).cos() * 0.6)
                        .collect();
                    let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                    let vq = dubu_core::quantize_kv_q4_h_row(&vf).unwrap();
                    k_raw.extend_from_slice(&kq);
                    v_raw.extend_from_slice(&vq);
                    if pos < kv_len {
                        let base = (pos * n_kv_heads + kh) * hd;
                        dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                            .unwrap();
                        dubu_core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd])
                            .unwrap();
                    }
                }
            }

            let bt: Vec<u32> = (0..n_blocks as u32).collect();
            let g_qr = dev.create_f32(&q_rot);
            let g_bt = dev.create_u32(&bt);
            let g_kc = dev.create_u32(&k_raw);
            let g_vc = dev.create_u32(&v_raw);
            let g_or = dev.empty_f32(n_heads * hd);
            let g_o = dev.empty_f32(n_heads * hd);
            let scale = 1.0f32 / (hd as f32).sqrt();

            uma_quant_kernels::flash_attention_kv_q4h(
                &dev,
                &g_qr,
                &g_bt,
                &g_kc,
                &g_vc,
                &g_or,
                1,
                kv_len - 1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                scale,
            );
            uma_quant_kernels::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
            let gpu_fa = dev.read_f32(&g_o).unwrap();

            let mut cpu_fa = vec![0.0f32; n_heads * hd];
            for h in 0..n_heads {
                let kh = h / (n_heads / n_kv_heads);
                let mut scores = vec![0.0f32; kv_len];
                let mut mx = f32::NEG_INFINITY;
                for (pos, sc_slot) in scores.iter_mut().enumerate().take(kv_len) {
                    let kb = (pos * n_kv_heads + kh) * hd;
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q_vec[h * hd + d] * k_rec[kb + d];
                    }
                    *sc_slot = dot * scale;
                    mx = mx.max(*sc_slot);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (pos, &ev) in exps.iter().enumerate().take(kv_len) {
                    let p = ev / sum;
                    let vb = (pos * n_kv_heads + kh) * hd;
                    for d in 0..hd {
                        cpu_fa[h * hd + d] += p * v_rec[vb + d];
                    }
                }
            }
            assert!(
                max_abs_diff(&gpu_fa, &cpu_fa) < 1e-3,
                "kv_q4h fa diff={}",
                max_abs_diff(&gpu_fa, &cpu_fa)
            );

            // Split-K Flash-Decoding parity (n_splits = 4)
            let n_splits = 4usize;
            let g_pout = dev.empty_f32(n_heads * n_splits * hd);
            let g_pml = dev.empty_f32(n_heads * n_splits * 2);
            let g_or_sp = dev.empty_f32(n_heads * hd);
            let g_o_sp = dev.empty_f32(n_heads * hd);
            uma_quant_kernels::flash_attention_kv_q4h_split(
                &dev,
                &g_qr,
                &g_bt,
                &g_kc,
                &g_vc,
                &g_pout,
                &g_pml,
                &g_or_sp,
                1,
                kv_len - 1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                row_stride_u32,
                scale,
                n_splits,
            );
            uma_quant_kernels::fwht_block32_shared(&dev, &g_or_sp, &g_o_sp, n_heads * hd);
            let gpu_fa_sp = dev.read_f32(&g_o_sp).unwrap();
            assert!(
                max_abs_diff(&gpu_fa_sp, &cpu_fa) < 1e-3,
                "kv_q4h split fa diff={}",
                max_abs_diff(&gpu_fa_sp, &cpu_fa)
            );
        }
    }

    #[test]
    fn gpu_qwen4_kernels_parity() {
        let dev = test_device();

        // 1. Short-K Q8_0 x Q8_1 GEMV (cols = 256 and 512)
        if dev.supports_f16 {
            for &(rows, cols) in &[(128usize, 256usize), (96usize, 512usize)] {
                let w: Vec<f32> = (0..rows * cols)
                    .map(|i| (((i * 17) % 97) as f32 - 48.0) * 0.02)
                    .collect();
                let x: Vec<f32> = (0..cols)
                    .map(|i| (((i * 13) % 53) as f32 - 26.0) * 0.03)
                    .collect();
                let mut raw = Vec::with_capacity(rows * (cols / 32) * 34);
                let mut w_deq = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let qrow = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                    dequantize_row(DType::Q8_0, &qrow, &mut w_deq[r * cols..(r + 1) * cols])
                        .unwrap();
                    raw.extend_from_slice(&qrow);
                }
                let rep = repack_q8_0(&raw, rows, cols).unwrap();
                let g_qs = dev.create_u32(&rep.qs);
                let g_sc = dev.create_u32(&rep.scales);
                let g_x = dev.create_f32(&x);
                let g_xq = dev.empty_u32(cols / 4);
                let g_xs = dev.empty_f32(cols / 32);
                let g_out = dev.empty_f32(rows);
                gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, 1, cols);
                gemv::gemv_q8_0_q8_1_b1(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &g_xq,
                    &g_xs,
                    &g_out,
                    rows,
                    cols,
                    cols / 4,
                    rep.scales_per_row_u32,
                );
                let gpu_out = dev.read_f32(&g_out).unwrap();
                let mut cpu_out = vec![0.0f32; rows];
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for c in 0..cols {
                        acc += w_deq[r * cols + c] * x[c];
                    }
                    cpu_out[r] = acc;
                }
                assert!(
                    max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                    "shortk gemv cols={cols} diff={}",
                    max_abs_diff(&gpu_out, &cpu_out)
                );
            }
        }

        // 2. Register-resident DeltaNet dk=128 (kh = vh % nkh) + conv1d_split_l2norm
        {
            let batch = 3usize;
            let nkh = 4usize;
            let nvh = 8usize;
            let dk = 128usize;
            let dv = 128usize;
            let conv_ch = 2 * nkh * dk + nvh * dv;
            let x_stride = conv_ch + nvh * dv;
            let d_conv = 4usize;
            let eps = 1e-6f32;

            let qkv_gate: Vec<f32> = (0..batch * x_stride)
                .map(|i| ((i as f32) * 0.07).sin() * 0.4)
                .collect();
            let conv_w: Vec<f32> = (0..conv_ch * d_conv)
                .map(|i| ((i as f32) * 0.13).cos() * 0.25)
                .collect();
            let ba: Vec<f32> = (0..batch * 2 * nvh)
                .map(|i| ((i as f32) * 0.19).sin() * 0.3)
                .collect();
            let dt: Vec<f32> = (0..nvh).map(|i| 0.1 * ((i % 3) as f32)).collect();
            let sa: Vec<f32> = (0..nvh).map(|i| -0.05 * ((i % 4 + 1) as f32)).collect();
            let ssm_nw: Vec<f32> = (0..dv).map(|i| 0.9 + 0.01 * (i as f32)).collect();

            let g_qkvg = dev.create_f32(&qkv_gate);
            let g_cs = dev.zeros_f32((d_conv - 1) * conv_ch);
            let g_cw = dev.create_f32(&conv_w);
            let g_q = dev.empty_f32(batch * nkh * dk);
            let g_k = dev.empty_f32(batch * nkh * dk);
            let g_v = dev.empty_f32(batch * nvh * dv);
            let g_ba = dev.create_f32(&ba);
            let g_dt = dev.create_f32(&dt);
            let g_sa = dev.create_f32(&sa);
            let g_ss = dev.zeros_f32(nvh * dk * dv);
            let g_dno = dev.empty_f32(batch * nvh * dv);
            let g_snw = dev.create_f32(&ssm_nw);
            let g_gn_out = dev.empty_f32(batch * nvh * dv);
            let g_gn_qs = dev.empty_u32(batch * (nvh * dv / 4).next_multiple_of(4));
            let g_gn_sc = dev.empty_f32(batch * nvh * (dv / 32));

            deltanet::deltanet_conv1d_split_l2norm(
                &dev, &g_qkvg, &g_cs, &g_cw, &g_q, &g_k, &g_v, batch, x_stride, nkh, nvh, dk, dv,
                d_conv, eps,
            );
            let q_scale = 1.0f32 / (dk as f32).sqrt();
            if dev.profile.plane_dim == 64 {
                deltanet::gated_delta_rule_step_fused_gates(
                    &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &g_ss, &g_dno, batch, nkh, nvh,
                    dk, dv, q_scale,
                );
            } else {
                let beta: Vec<f32> = (0..batch * nvh)
                    .map(|idx| {
                        let t = idx / nvh;
                        let vh = idx % nvh;
                        1.0 / (1.0 + (-ba[t * 2 * nvh + vh]).exp())
                    })
                    .collect();
                let g: Vec<f32> = (0..batch * nvh)
                    .map(|idx| {
                        let t = idx / nvh;
                        let vh = idx % nvh;
                        let x = ba[t * 2 * nvh + nvh + vh] + dt[vh];
                        let sp = x.max(0.0) + (1.0 + (-x.abs()).exp()).ln();
                        sp * sa[vh]
                    })
                    .collect();
                let gb = dev.create_f32(&beta);
                let gg = dev.create_f32(&g);
                deltanet::gated_delta_rule_step(
                    &dev, &g_q, &g_k, &g_v, &gb, &gg, &g_ss, &g_dno, batch, nkh, nvh, dk, dv,
                    q_scale,
                );
            }
            norm::gated_rms_norm_sigmoid_q8_1(
                &dev,
                &g_dno,
                &g_snw,
                &g_qkvg,
                &g_gn_qs,
                &g_gn_sc,
                Some(&g_gn_out),
                batch,
                nvh,
                dv,
                conv_ch,
                x_stride,
                eps,
            );
            let gpu_gn = dev.read_f32(&g_gn_out).unwrap();

            // CPU reference (vh % nkh, sigmoid gate)
            let mut conv_out = vec![0.0f32; batch * conv_ch];
            for t in 0..batch {
                for c in 0..conv_ch {
                    let mut acc = 0.0f32;
                    for k in 0..d_conv {
                        let lag = d_conv - 1 - k;
                        let xv = if t >= lag {
                            qkv_gate[(t - lag) * x_stride + c]
                        } else {
                            0.0
                        };
                        acc += xv * conv_w[c * d_conv + k];
                    }
                    conv_out[t * conv_ch + c] = acc / (1.0 + (-acc).exp());
                }
            }
            let mut state = vec![0.0f32; nvh * dk * dv];
            let mut cpu_gn = vec![0.0f32; batch * nvh * dv];
            for t in 0..batch {
                let row = &conv_out[t * conv_ch..(t + 1) * conv_ch];
                let mut qt = vec![0.0f32; nkh * dk];
                let mut kt = vec![0.0f32; nkh * dk];
                for kh in 0..nkh {
                    let qh = &row[kh * dk..(kh + 1) * dk];
                    let invq = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    for i in 0..dk {
                        qt[kh * dk + i] = qh[i] * invq;
                    }
                    let ksl = &row[nkh * dk + kh * dk..nkh * dk + (kh + 1) * dk];
                    let invk = 1.0 / (ksl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    for i in 0..dk {
                        kt[kh * dk + i] = ksl[i] * invk;
                    }
                }
                let vt = &row[2 * nkh * dk..];
                for vh in 0..nvh {
                    let kh = vh % nkh;
                    let b_v = 1.0 / (1.0 + (-ba[t * 2 * nvh + vh]).exp());
                    let a_in = ba[t * 2 * nvh + nvh + vh] + dt[vh];
                    let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                    let decay = (sp * sa[vh]).exp();
                    let mut dno = vec![0.0f32; dv];
                    for j in 0..dv {
                        let sb = (vh * dv + j) * dk;
                        let mut pred = 0.0f32;
                        for i in 0..dk {
                            state[sb + i] *= decay;
                            pred += state[sb + i] * kt[kh * dk + i];
                        }
                        let delta = b_v * (vt[vh * dv + j] - pred);
                        let mut y = 0.0f32;
                        for i in 0..dk {
                            state[sb + i] += kt[kh * dk + i] * delta;
                            y += state[sb + i] * (qt[kh * dk + i] * q_scale);
                        }
                        dno[j] = y;
                    }
                    let inv_r =
                        1.0 / (dno.iter().map(|v| v * v).sum::<f32>() / (dv as f32) + eps).sqrt();
                    for j in 0..dv {
                        let zv = qkv_gate[t * x_stride + conv_ch + vh * dv + j];
                        let sig_z = 1.0 / (1.0 + (-zv).exp());
                        cpu_gn[(t * nvh + vh) * dv + j] = dno[j] * inv_r * ssm_nw[j] * sig_z;
                    }
                }
            }
            assert!(
                max_abs_diff(&gpu_gn, &cpu_gn) < 2e-4,
                "qwen4 deltanet+gated_norm diff={}",
                max_abs_diff(&gpu_gn, &cpu_gn)
            );
        }

        // 3. GPU MoE Q8_0 direct (batch=1) and bucket-sorted grouped (batch=20)
        if dev.supports_f16 {
            for &(h, d_ff) in &[(128usize, 64usize), (256usize, 512usize)] {
                let n_exp = 8usize;
                let k_used = 3usize;

                let pack_exp = |rows_exp: usize, cols: usize, seed: f32| {
                    let mut raw = Vec::new();
                    let mut deq = vec![0.0f32; n_exp * rows_exp * cols];
                    for er in 0..n_exp * rows_exp {
                        let vals: Vec<f32> = (0..cols)
                            .map(|c| (((er * 31 + c * 7) as f32) * seed).sin() * 0.25)
                            .collect();
                        let qr = quantize_q8_0_row(&vals).unwrap();
                        dequantize_row(DType::Q8_0, &qr, &mut deq[er * cols..(er + 1) * cols])
                            .unwrap();
                        raw.extend_from_slice(&qr);
                    }
                    let rep = dubu_core::repack::repack_q8_0_multi_into(
                        &[(raw.as_slice(), n_exp * rows_exp)],
                        cols,
                        false,
                        Vec::new(),
                        Vec::new(),
                    )
                    .unwrap();
                    let g_qs = dev.create_u32_from_vec_u8(rep.qs);
                    let g_sc = dev.create_u32_from_vec_u8(rep.scales);
                    (
                        g_qs,
                        g_sc,
                        rep.qs_row_stride_u32,
                        rep.scales_per_row_u32,
                        deq,
                    )
                };

                let (g_qs, g_sc, gu_qstride, gu_sstride, gate_deq) = pack_exp(d_ff, h, 0.11);
                let (u_qs, u_sc, _, _, up_deq) = pack_exp(d_ff, h, 0.17);
                let (d_qs, d_sc, dn_qstride, dn_sstride, down_deq) = pack_exp(h, d_ff, 0.23);

                for &batch in &[1usize, 20usize, 48usize] {
                    let x: Vec<f32> = (0..batch * h)
                        .map(|i| ((i as f32) * 0.09).cos() * 0.6)
                        .collect();
                    let logits: Vec<f32> = (0..batch * n_exp)
                        .map(|i| ((i as f32) * 0.37).sin() * 2.0)
                        .collect();
                    let g_x = dev.create_f32(&x);
                    let g_xq = dev.empty_u32((batch * h / 4).next_multiple_of(4));
                    let g_xs = dev.empty_f32(batch * (h / 32));
                    gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, batch, h);

                    let g_rl = dev.create_f32(&logits);
                    let g_ti = dev.empty_u32(batch * k_used);
                    let g_tw = dev.empty_f32(batch * k_used);
                    moe::moe_topk_softmax(
                        &dev, &g_rl, &g_ti, &g_tw, batch, n_exp, k_used, true, 1.0,
                    );

                    let g_act_qs = dev.empty_u32((batch * k_used * (d_ff / 4)).next_multiple_of(4));
                    let g_act_sc = dev.empty_f32(batch * k_used * (d_ff / 32));
                    let g_out = dev.empty_f32(batch * h);

                    if batch <= 16 {
                        moe::moe_forward_q8_0_direct(
                            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti,
                            &g_tw, &g_act_qs, &g_act_sc, None, &g_out, batch, h, d_ff, k_used,
                            gu_qstride, gu_sstride, dn_qstride, dn_sstride,
                        );
                    } else {
                        let g_off = dev.empty_u32(n_exp + 1);
                        let g_st = dev.empty_u32(batch * k_used);
                        let g_sw = dev.empty_f32(batch * k_used);
                        let g_sts = dev.empty_u32(batch * k_used);
                        let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
                        let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
                        let g_go = dev.empty_f32(batch * k_used * h);
                        moe::moe_forward_q8_0_grouped(
                            &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti,
                            &g_tw, &g_off, &g_st, &g_sw, &g_sts, &g_gxq, &g_gxs, &g_act_qs,
                            &g_act_sc, &g_go, None, &g_out, batch, n_exp, h, d_ff, k_used,
                            gu_qstride, gu_sstride, dn_qstride, dn_sstride,
                        );
                    }
                    let gpu_out = dev.read_f32(&g_out).unwrap();

                    let mut cpu_out = vec![0.0f32; batch * h];
                    for t in 0..batch {
                        let row_l = &logits[t * n_exp..(t + 1) * n_exp];
                        let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = row_l.iter().map(|&v| (v - mx).exp()).collect();
                        let sm: f32 = exps.iter().sum();
                        let probs: Vec<f32> = exps.iter().map(|&e| e / sm).collect();
                        let mut scored: Vec<(usize, f32)> =
                            probs.iter().copied().enumerate().collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let wsum: f32 = scored[..k_used].iter().map(|&(_, w)| w).sum();
                        for &(ex, w) in &scored[..k_used] {
                            let ew = w / wsum;
                            let mut act = vec![0.0f32; d_ff];
                            for r in 0..d_ff {
                                let mut sg = 0.0f32;
                                let mut su = 0.0f32;
                                for c in 0..h {
                                    let xv = x[t * h + c];
                                    sg += gate_deq[(ex * d_ff + r) * h + c] * xv;
                                    su += up_deq[(ex * d_ff + r) * h + c] * xv;
                                }
                                act[r] = (sg / (1.0 + (-sg).exp())) * su;
                            }
                            for r in 0..h {
                                let mut acc = 0.0f32;
                                for c in 0..d_ff {
                                    acc += down_deq[(ex * h + r) * d_ff + c] * act[c];
                                }
                                cpu_out[t * h + r] += ew * acc;
                            }
                        }
                    }
                    assert!(
                        max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                        "gpu moe batch={batch} diff={}",
                        max_abs_diff(&gpu_out, &cpu_out)
                    );
                }

                // SiTU (`act_kind=2`) Q8_0 SoA MoE parity for direct (`batch=2`) and grouped (`batch=20`) paths.
                let situ_beta = 1.5f32;
                let situ_linear_beta = 0.25f32;
                for &batch in &[2usize, 20usize] {
                    let x: Vec<f32> = (0..batch * h)
                        .map(|i| ((i as f32) * 0.09).cos() * 0.6)
                        .collect();
                    let logits: Vec<f32> = (0..batch * n_exp)
                        .map(|i| ((i as f32) * 0.37).sin() * 2.0)
                        .collect();
                    let g_x = dev.create_f32(&x);
                    let g_xq = dev.empty_u32((batch * h / 4).next_multiple_of(4));
                    let g_xs = dev.empty_f32(batch * (h / 32));
                    gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, batch, h);

                    let g_rl = dev.create_f32(&logits);
                    let g_ti = dev.empty_u32(batch * k_used);
                    let g_tw = dev.empty_f32(batch * k_used);
                    moe::moe_topk_softmax(
                        &dev, &g_rl, &g_ti, &g_tw, batch, n_exp, k_used, true, 1.0,
                    );

                    let g_act_qs = dev.empty_u32((batch * k_used * (d_ff / 4)).next_multiple_of(4));
                    let g_act_sc = dev.empty_f32(batch * k_used * (d_ff / 32));
                    let g_out = dev.empty_f32(batch * h);

                    if batch <= 16 {
                        moe::moe_forward_q8_0_direct_act(
                            &dev,
                            &g_qs,
                            &g_sc,
                            &u_qs,
                            &u_sc,
                            &d_qs,
                            &d_sc,
                            &g_xq,
                            &g_xs,
                            &g_ti,
                            &g_tw,
                            &g_act_qs,
                            &g_act_sc,
                            None,
                            &g_out,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            gu_qstride,
                            gu_sstride,
                            dn_qstride,
                            dn_sstride,
                            2,
                            situ_beta,
                            situ_linear_beta,
                        );
                    } else {
                        let g_off = dev.empty_u32(n_exp + 1);
                        let g_st = dev.empty_u32(batch * k_used);
                        let g_sw = dev.empty_f32(batch * k_used);
                        let g_sts = dev.empty_u32(batch * k_used);
                        let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
                        let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
                        let g_go = dev.empty_f32(batch * k_used * h);
                        moe::moe_forward_q8_0_grouped_act(
                            &dev,
                            &g_qs,
                            &g_sc,
                            &u_qs,
                            &u_sc,
                            &d_qs,
                            &d_sc,
                            &g_xq,
                            &g_xs,
                            &g_ti,
                            &g_tw,
                            &g_off,
                            &g_st,
                            &g_sw,
                            &g_sts,
                            &g_gxq,
                            &g_gxs,
                            &g_act_qs,
                            &g_act_sc,
                            &g_go,
                            None,
                            &g_out,
                            batch,
                            n_exp,
                            h,
                            d_ff,
                            k_used,
                            gu_qstride,
                            gu_sstride,
                            dn_qstride,
                            dn_sstride,
                            2,
                            situ_beta,
                            situ_linear_beta,
                        );
                    }
                    let gpu_out = dev.read_f32(&g_out).unwrap();

                    let mut cpu_out = vec![0.0f32; batch * h];
                    for t in 0..batch {
                        let row_l = &logits[t * n_exp..(t + 1) * n_exp];
                        let mx = row_l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let exps: Vec<f32> = row_l.iter().map(|&v| (v - mx).exp()).collect();
                        let sm: f32 = exps.iter().sum();
                        let probs: Vec<f32> = exps.iter().map(|&e| e / sm).collect();
                        let mut scored: Vec<(usize, f32)> =
                            probs.iter().copied().enumerate().collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                        let wsum: f32 = scored[..k_used].iter().map(|&(_, w)| w).sum();
                        for &(ex, w) in &scored[..k_used] {
                            let ew = w / wsum;
                            let mut act = vec![0.0f32; d_ff];
                            for r in 0..d_ff {
                                let mut sg = 0.0f32;
                                let mut su = 0.0f32;
                                for c in 0..h {
                                    let xv = x[t * h + c];
                                    sg += gate_deq[(ex * d_ff + r) * h + c] * xv;
                                    su += up_deq[(ex * d_ff + r) * h + c] * xv;
                                }
                                let sig = 1.0f32 / (1.0f32 + (-sg).exp());
                                let gated = (situ_beta * (sg / situ_beta).tanh()) * sig;
                                let lin = situ_linear_beta * (su / situ_linear_beta).tanh();
                                act[r] = gated * lin;
                            }
                            for r in 0..h {
                                let mut acc = 0.0f32;
                                for c in 0..d_ff {
                                    acc += down_deq[(ex * h + r) * d_ff + c] * act[c];
                                }
                                cpu_out[t * h + r] += ew * acc;
                            }
                        }
                    }
                    assert!(
                        max_abs_diff(&gpu_out, &cpu_out) < 5e-2,
                        "gpu moe situ batch={batch} diff={}",
                        max_abs_diff(&gpu_out, &cpu_out)
                    );
                }
            }
        }

        // 4. Qwen4 HC kernels + GPU MoE F32 + QSA rope split
        {
            let batch = 2usize;
            let hc = 4usize;
            let h = 64usize;
            let eps = 1e-6f32;
            let streams: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.13).sin())
                .collect();
            let norm_w: Vec<f32> = (0..hc * h)
                .map(|i| 0.8 + 0.3 * ((i as f32) * 0.05).cos())
                .collect();
            let gate: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.19).cos() * 0.5)
                .collect();
            let inj: Vec<f32> = (0..batch * hc)
                .map(|i| ((i as f32) * 0.27).sin() * 0.4)
                .collect();
            let bout: Vec<f32> = (0..batch * h)
                .map(|i| ((i as f32) * 0.11).sin() * 0.3)
                .collect();

            let g_st = dev.create_f32(&streams);
            let g_nw = dev.create_f32(&norm_w);
            let g_xn = dev.empty_f32(batch * hc * h);
            let g_gate = dev.create_f32(&gate);
            let g_cur = dev.empty_f32(batch * h);
            let g_inj = dev.create_f32(&inj);
            let g_bout = dev.create_f32(&bout);
            let g_xn2 = dev.empty_f32(batch * hc * h);

            hyperconn::grouped_rms_norm_q8_1(
                &dev,
                &g_st,
                &g_nw,
                Some(&g_xn),
                None,
                None,
                batch,
                hc,
                h,
                eps,
            );
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                &dev,
                &g_xn,
                &g_gate,
                Some(&g_cur),
                None,
                None,
                batch,
                hc,
                h,
                true,
            );
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                &dev,
                &g_st,
                &g_bout,
                &g_inj,
                &g_nw,
                Some(&g_xn2),
                None,
                None,
                batch,
                hc,
                h,
                eps,
            );
            let gpu_cur = dev.read_f32(&g_cur).unwrap();
            let gpu_xn2 = dev.read_f32(&g_xn2).unwrap();

            let mut cpu_xn = vec![0.0f32; batch * hc * h];
            for r in 0..batch * hc {
                let s = r % hc;
                let row = &streams[r * h..(r + 1) * h];
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
                for c in 0..h {
                    cpu_xn[r * h + c] = row[c] * inv * norm_w[s * h + c];
                }
            }
            let mut cpu_cur = vec![0.0f32; batch * h];
            for t in 0..batch {
                for c in 0..h {
                    let mut acc = 0.0f32;
                    for s in 0..hc {
                        let g = gate[(t * hc + s) * h + c];
                        let sig = 1.0 / (1.0 + (-g).exp());
                        acc += cpu_xn[(t * hc + s) * h + c] * sig;
                    }
                    cpu_cur[t * h + c] = acc / (hc as f32);
                }
            }
            assert!(
                max_abs_diff(&gpu_cur, &cpu_cur) < 1e-5,
                "hc collapse diff={}",
                max_abs_diff(&gpu_cur, &cpu_cur)
            );

            let mut cpu_st = streams.clone();
            let mut cpu_xn2 = vec![0.0f32; batch * hc * h];
            for r in 0..batch * hc {
                let t = r / hc;
                let s = r % hc;
                let iw = 2.0 / (1.0 + (-inj[r]).exp());
                for c in 0..h {
                    cpu_st[r * h + c] += bout[t * h + c] * iw;
                }
                let row = &cpu_st[r * h..(r + 1) * h];
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
                for c in 0..h {
                    cpu_xn2[r * h + c] = row[c] * inv * norm_w[s * h + c];
                }
            }
            assert!(
                max_abs_diff(&gpu_xn2, &cpu_xn2) < 1e-5,
                "hc inject+norm diff={}",
                max_abs_diff(&gpu_xn2, &cpu_xn2)
            );
        }
    }

    #[test]
    fn gpu_gemm_f32_vec4_and_deltanet_4col_parity() {
        let dev = test_device();

        for &(batch, rows, cols) in &[(64usize, 256usize, 2048usize), (17usize, 33usize, 64usize)] {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.011).sin() * 0.25)
                .collect();
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.017).cos() * 0.35)
                .collect();
            let mut cpu_out = vec![0.0f32; batch * rows];
            for t in 0..batch {
                for r in 0..rows {
                    cpu_out[t * rows + r] = w[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x[t * cols..(t + 1) * cols].iter())
                        .map(|(a, b)| a * b)
                        .sum();
                }
            }
            let gw = dev.create_f32(&w);
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            gemm::gemm_f32(&dev, &gw, &gx, &gout, batch, rows, cols);
            let gpu_out = dev.read_f32(&gout).unwrap();
            let diff = max_abs_diff(&gpu_out, &cpu_out);
            assert!(diff < 1e-3, "gemm_f32 ({batch},{rows},{cols}) diff={diff}");
        }

        if dev.profile.plane_dim == 64 {
            for &batch in &[24usize, 48usize, 53usize] {
                let nkh = 2usize;
                let nvh = 4usize;
                let dk = 128usize;
                let dv = 32usize;
                let q_scale = 1.0f32 / (dk as f32).sqrt();
                let q: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.2)
                    .collect();
                let k: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.019).cos() * 0.2)
                    .collect();
                let v: Vec<f32> = (0..batch * nvh * dv)
                    .map(|i| ((i as f32) * 0.023).sin() * 0.4)
                    .collect();
                let ba: Vec<f32> = (0..batch * 2 * nvh)
                    .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                    .collect();
                let dt: Vec<f32> = (0..nvh).map(|i| (i as f32) * 0.1 - 0.2).collect();
                let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 - (i as f32) * 0.02).collect();

                let g_q = dev.create_f32(&q);
                let g_k = dev.create_f32(&k);
                let g_v = dev.create_f32(&v);
                let g_ba = dev.create_f32(&ba);
                let g_dt = dev.create_f32(&dt);
                let g_sa = dev.create_f32(&ssm_a);
                let g_b_tmp = dev.empty_f32(batch * nvh);
                let g_g_tmp = dev.empty_f32(batch * nvh);
                let s_ref = dev.zeros_f32(nvh * dk * dv);
                let o_ref = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_step_fused_gates(
                    &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &s_ref, &o_ref, batch, nkh, nvh,
                    dk, dv, q_scale,
                );

                let s_new = dev.zeros_f32(nvh * dk * dv);
                let o_new = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_prefill_4col(
                    &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &g_b_tmp, &g_g_tmp, &s_new,
                    &o_new, batch, nkh, nvh, dk, dv, q_scale,
                );
                let r_out = dev.read_f32(&o_ref).unwrap();
                let n_out = dev.read_f32(&o_new).unwrap();
                let r_st = dev.read_f32(&s_ref).unwrap();
                let n_st = dev.read_f32(&s_new).unwrap();
                assert!(
                    max_abs_diff(&n_out, &r_out) < 1e-4,
                    "deltanet chunk/4col batch={batch} out diff={}",
                    max_abs_diff(&n_out, &r_out)
                );
                assert!(
                    max_abs_diff(&n_st, &r_st) < 1e-4,
                    "deltanet chunk/4col batch={batch} state diff={}",
                    max_abs_diff(&n_st, &r_st)
                );
            }
        }
    }

    #[test]
    fn gpu_wave3_qwen4_optimizations_parity() {
        let dev = test_device();

        // 1. Fused QSA indexer pool + optional RMSNorm + RoPE vs reference sequence
        {
            let start_block = 2usize;
            let n_new = 8usize;
            let ratio = 4usize;
            let idx_dim = 128usize;
            let rot_dim = 64usize;
            let total_tok = (start_block + n_new) * ratio;
            let raw: Vec<f32> = (0..total_tok * idx_dim)
                .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                .collect();
            let norm_w: Vec<f32> = (0..idx_dim)
                .map(|i| 0.7 + 0.3 * ((i as f32) * 0.07).cos())
                .collect();
            let g_raw = dev.create_f32(&raw);
            let g_nw = dev.create_f32(&norm_w);

            for has_norm in [true, false] {
                let g_ref = dev.zeros_f32((start_block + n_new) * idx_dim);
                indexer::qsa_pool_keys(&dev, &g_raw, &g_ref, start_block, n_new, ratio, idx_dim);
                let ref_tmp = dev.empty_f32(n_new * idx_dim);
                let mut ref_host = dev.read_f32(&g_ref).unwrap();
                let mut slice_host =
                    ref_host[start_block * idx_dim..(start_block + n_new) * idx_dim].to_vec();
                if has_norm {
                    let g_sl = dev.create_f32(&slice_host);
                    norm::rms_norm(&dev, &g_sl, &g_nw, &ref_tmp, n_new, idx_dim, 1e-6);
                    slice_host = dev.read_f32(&ref_tmp).unwrap();
                }
                for blk_off in 0..n_new {
                    let g_one =
                        dev.create_f32(&slice_host[blk_off * idx_dim..(blk_off + 1) * idx_dim]);
                    rope::rope_apply_inplace(
                        &dev,
                        &g_one,
                        (start_block + blk_off) * ratio,
                        1,
                        1,
                        idx_dim,
                        rope::RopeConfig::standard(rot_dim, 10000.0, true),
                    );
                    let rot = dev.read_f32(&g_one).unwrap();
                    ref_host
                        [(start_block + blk_off) * idx_dim..(start_block + blk_off + 1) * idx_dim]
                        .copy_from_slice(&rot);
                }

                let g_fused = dev.zeros_f32((start_block + n_new) * idx_dim);
                indexer::qsa_pool_norm_rope_keys(
                    &dev,
                    &g_raw,
                    if has_norm { Some(&g_nw) } else { None },
                    &g_fused,
                    start_block,
                    n_new,
                    ratio,
                    idx_dim,
                    rot_dim,
                    10000.0,
                    1e-6,
                    true,
                );
                let fused_host = dev.read_f32(&g_fused).unwrap();
                let diff = max_abs_diff(&fused_host, &ref_host);
                assert!(
                    diff < 1e-5,
                    "qsa_pool_norm_rope_keys has_norm={has_norm} diff={diff}"
                );
            }
        }

        // 2. Single-pass MoE grouped fast paths (h=2048, d_ff=512) vs direct reference
        if dev.supports_f16 && dev.profile.plane_dim == 64 {
            let h = 2048usize;
            let d_ff = 512usize;
            let n_exp = 8usize;
            let k_used = 2usize;
            let batch = 20usize;

            let pack_exp = |rows_exp: usize, cols: usize, seed: f32| {
                let mut raw = Vec::new();
                for er in 0..n_exp * rows_exp {
                    let vals: Vec<f32> = (0..cols)
                        .map(|c| (((er * 17 + c * 5) as f32) * seed).sin() * 0.2)
                        .collect();
                    let qr = quantize_q8_0_row(&vals).unwrap();
                    raw.extend_from_slice(&qr);
                }
                let rep = dubu_core::repack::repack_q8_0_multi_into(
                    &[(raw.as_slice(), n_exp * rows_exp)],
                    cols,
                    false,
                    Vec::new(),
                    Vec::new(),
                )
                .unwrap();
                (
                    dev.create_u32_from_vec_u8(rep.qs),
                    dev.create_u32_from_vec_u8(rep.scales),
                    rep.qs_row_stride_u32,
                    rep.scales_per_row_u32,
                )
            };

            let (g_qs, g_sc, gu_qstride, gu_sstride) = pack_exp(d_ff, h, 0.013);
            let (u_qs, u_sc, _, _) = pack_exp(d_ff, h, 0.019);
            let (d_qs, d_sc, dn_qstride, dn_sstride) = pack_exp(h, d_ff, 0.023);

            let x: Vec<f32> = (0..batch * h)
                .map(|i| ((i as f32) * 0.017).cos() * 0.5)
                .collect();
            let logits: Vec<f32> = (0..batch * n_exp)
                .map(|i| ((i as f32) * 0.29).sin() * 1.5)
                .collect();
            let g_x = dev.create_f32(&x);
            let g_xq = dev.empty_u32((batch * h / 4).next_multiple_of(4));
            let g_xs = dev.empty_f32(batch * (h / 32));
            gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_xq, &g_xs, batch, h);

            let g_rl = dev.create_f32(&logits);
            let g_ti = dev.empty_u32(batch * k_used);
            let g_tw = dev.empty_f32(batch * k_used);
            moe::moe_topk_softmax(&dev, &g_rl, &g_ti, &g_tw, batch, n_exp, k_used, true, 1.0);

            let g_act_qs = dev.empty_u32((batch * k_used * (d_ff / 4)).next_multiple_of(4));
            let g_act_sc = dev.empty_f32(batch * k_used * (d_ff / 32));
            let g_out_ref = dev.empty_f32(batch * h);
            moe::moe_forward_q8_0_direct(
                &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw,
                &g_act_qs, &g_act_sc, None, &g_out_ref, batch, h, d_ff, k_used, gu_qstride,
                gu_sstride, dn_qstride, dn_sstride,
            );

            let g_off = dev.empty_u32(n_exp + 1);
            let g_st = dev.empty_u32(batch * k_used);
            let g_sw = dev.empty_f32(batch * k_used);
            let g_sts = dev.empty_u32(batch * k_used);
            let g_gxq = dev.empty_u32((batch * k_used * (h / 4)).next_multiple_of(4));
            let g_gxs = dev.empty_f32(batch * k_used * (h / 32));
            let g_go = dev.empty_f32(batch * k_used * h);
            let g_out_grp = dev.empty_f32(batch * h);
            moe::moe_forward_q8_0_grouped(
                &dev, &g_qs, &g_sc, &u_qs, &u_sc, &d_qs, &d_sc, &g_xq, &g_xs, &g_ti, &g_tw, &g_off,
                &g_st, &g_sw, &g_sts, &g_gxq, &g_gxs, &g_act_qs, &g_act_sc, &g_go, None,
                &g_out_grp, batch, n_exp, h, d_ff, k_used, gu_qstride, gu_sstride, dn_qstride,
                dn_sstride,
            );

            let ref_out = dev.read_f32(&g_out_ref).unwrap();
            let grp_out = dev.read_f32(&g_out_grp).unwrap();
            let diff = max_abs_diff(&grp_out, &ref_out);
            assert!(
                diff < 2e-3,
                "moe_forward_q8_0_grouped h=2048 d_ff=512 vs direct diff={diff}"
            );
        }

        // 3. Parallel Conv1D split + L2Norm (t_chunk=32, ksize=4) vs CPU reference
        {
            let batch = 40usize;
            let nkh = 2usize;
            let nvh = 4usize;
            let dk = 128usize;
            let dv = 128usize;
            let ksize = 4usize;
            let hist = ksize - 1usize;
            let conv_ch = 2 * nkh * dk + nvh * dv;
            let x_stride = conv_ch + 64;
            let eps = 1e-6f32;

            let x: Vec<f32> = (0..batch * x_stride)
                .map(|i| ((i as f32) * 0.013).sin() * 0.4)
                .collect();
            let init_state: Vec<f32> = (0..hist * conv_ch)
                .map(|i| ((i as f32) * 0.029).cos() * 0.25)
                .collect();
            let conv_w: Vec<f32> = (0..conv_ch * ksize)
                .map(|i| ((i as f32) * 0.041).sin() * 0.3)
                .collect();

            let g_x = dev.create_f32(&x);
            let g_st = dev.create_f32(&init_state);
            let g_cw = dev.create_f32(&conv_w);
            let g_q = dev.empty_f32(batch * nkh * dk);
            let g_k = dev.empty_f32(batch * nkh * dk);
            let g_v = dev.empty_f32(batch * nvh * dv);

            deltanet::deltanet_conv1d_split_l2norm(
                &dev, &g_x, &g_st, &g_cw, &g_q, &g_k, &g_v, batch, x_stride, nkh, nvh, dk, dv,
                ksize, eps,
            );

            let gpu_q = dev.read_f32(&g_q).unwrap();
            let gpu_k = dev.read_f32(&g_k).unwrap();
            let gpu_v = dev.read_f32(&g_v).unwrap();
            let gpu_st = dev.read_f32(&g_st).unwrap();

            let mut cpu_q = vec![0.0f32; batch * nkh * dk];
            let mut cpu_k = vec![0.0f32; batch * nkh * dk];
            let mut cpu_v = vec![0.0f32; batch * nvh * dv];
            let mut cpu_st = vec![0.0f32; hist * conv_ch];
            for t in 0..batch {
                let mut conv_row = vec![0.0f32; conv_ch];
                for c in 0..conv_ch {
                    let mut acc = 0.0f32;
                    for k in 0..ksize {
                        let sp = t + k;
                        let xv = if sp < hist {
                            init_state[sp * conv_ch + c]
                        } else {
                            x[(sp - hist) * x_stride + c]
                        };
                        acc += xv * conv_w[c * ksize + k];
                    }
                    conv_row[c] = acc / (1.0 + (-acc).exp());
                }
                for kh in 0..nkh {
                    let qh = &conv_row[kh * dk..(kh + 1) * dk];
                    let invq = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    for i in 0..dk {
                        cpu_q[(t * nkh + kh) * dk + i] = qh[i] * invq;
                    }
                    let ksl = &conv_row[nkh * dk + kh * dk..nkh * dk + (kh + 1) * dk];
                    let invk = 1.0 / (ksl.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
                    for i in 0..dk {
                        cpu_k[(t * nkh + kh) * dk + i] = ksl[i] * invk;
                    }
                }
                for c in 0..nvh * dv {
                    cpu_v[t * nvh * dv + c] = conv_row[2 * nkh * dk + c];
                }
            }
            for s in 0..hist {
                for c in 0..conv_ch {
                    cpu_st[s * conv_ch + c] = x[(s + batch - hist) * x_stride + c];
                }
            }
            assert!(max_abs_diff(&gpu_q, &cpu_q) < 1e-4);
            assert!(max_abs_diff(&gpu_k, &cpu_k) < 1e-4);
            assert!(max_abs_diff(&gpu_v, &cpu_v) < 1e-4);
            assert!(max_abs_diff(&gpu_st, &cpu_st) < 1e-5);
        }

        // 4. HC register-cached inject+norm (h=2048) & fused hc_up_collapse_q8_1
        {
            let batch = 2usize;
            let hc = 4usize;
            let h = 2048usize;
            let eps = 1e-6f32;
            let streams: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.017).sin() * 0.7)
                .collect();
            let bout: Vec<f32> = (0..batch * h)
                .map(|i| ((i as f32) * 0.023).cos() * 0.3)
                .collect();
            let inj: Vec<f32> = (0..batch * hc)
                .map(|i| ((i as f32) * 0.19).sin() * 0.4)
                .collect();
            let norm_w: Vec<f32> = (0..hc * h)
                .map(|i| 0.8 + 0.25 * ((i as f32) * 0.011).cos())
                .collect();

            let g_st = dev.create_f32(&streams);
            let g_bo = dev.create_f32(&bout);
            let g_in = dev.create_f32(&inj);
            let g_nw = dev.create_f32(&norm_w);
            let g_xn = dev.empty_f32(batch * hc * h);
            let g_qs = dev.empty_u32(batch * hc * (h / 4));
            let g_sc = dev.empty_f32(batch * hc * (h / 32));
            hyperconn::qwen4_hc_inject_and_grouped_rms_norm_q8_1(
                &dev,
                &g_st,
                &g_bo,
                &g_in,
                &g_nw,
                Some(&g_xn),
                Some(&g_qs),
                Some(&g_sc),
                batch,
                hc,
                h,
                eps,
            );
            let gpu_xn = dev.read_f32(&g_xn).unwrap();
            let qs_h = dev.read_u32(&g_qs).unwrap();
            let sc_h = dev.read_f32(&g_sc).unwrap();

            let mut cpu_st = streams.clone();
            let mut cpu_xn = vec![0.0f32; batch * hc * h];
            for r in 0..batch * hc {
                let t = r / hc;
                let s = r % hc;
                let iw = 2.0 / (1.0 + (-inj[r]).exp());
                for c in 0..h {
                    cpu_st[r * h + c] += bout[t * h + c] * iw;
                }
                let row = &cpu_st[r * h..(r + 1) * h];
                let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / (h as f32) + eps).sqrt();
                for c in 0..h {
                    cpu_xn[r * h + c] = row[c] * inv * norm_w[s * h + c];
                }
            }
            assert!(
                max_abs_diff(&gpu_xn, &cpu_xn) < 1e-5,
                "hc h=2048 reg-cached norm diff={}",
                max_abs_diff(&gpu_xn, &cpu_xn)
            );
            let mut deq_xn = vec![0.0f32; batch * hc * h];
            for blk in 0..(batch * hc * (h / 32)) {
                let d = sc_h[blk];
                for w in 0..8 {
                    let p = qs_h[blk * 8 + w];
                    for bi in 0..4 {
                        deq_xn[blk * 32 + w * 4 + bi] =
                            (((p >> (bi * 8)) & 0xFF) as u8 as i8 as f32) * d;
                    }
                }
            }
            assert!(
                max_abs_diff(&deq_xn, &cpu_xn) < 2.5e-2,
                "hc h=2048 q8_1 diff={}",
                max_abs_diff(&deq_xn, &cpu_xn)
            );
        }

        if dev.supports_cmma_i8_i32
            && dev.profile.plane_dim == 64
            && dev.profile.family == dubu_core::TargetFamily::AmdRdnaUma
        {
            let batch = 68usize;
            let hc = 4usize;
            let h = 256usize;
            let hc_lr = 128usize;
            let rows = hc * h;

            let mut raw = Vec::new();
            for r in 0..rows {
                let vals: Vec<f32> = (0..hc_lr)
                    .map(|c| (((r * 13 + c * 7) as f32) * 0.031).sin() * 0.25)
                    .collect();
                raw.extend_from_slice(&quantize_q8_0_row(&vals).unwrap());
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, rows, hc_lr, true).unwrap();
            let g_uqs = dev.create_u32_from_vec_u8(rep.qs);
            let g_usc = dev.create_u32_from_vec_u8(rep.scales);

            let lo: Vec<f32> = (0..batch * hc_lr)
                .map(|i| ((i as f32) * 0.019).cos() * 0.5)
                .collect();
            let xn: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.011).sin() * 0.6)
                .collect();
            let g_lo = dev.create_f32(&lo);
            let g_lqs = dev.empty_u32((batch * hc_lr / 4).next_multiple_of(4));
            let g_lsc = dev.empty_f32(batch * (hc_lr / 32));
            gemv::quantize_f32_to_q8_1(&dev, &g_lo, &g_lqs, &g_lsc, batch, hc_lr);
            let g_xn = dev.create_f32(&xn);

            // Reference unfused
            let g_gate_ref = dev.empty_f32(batch * rows);
            gemm::gemm_q8_0_soa_with_prequantized_scratch(
                &dev,
                &g_uqs,
                &g_usc,
                &g_lo,
                &g_gate_ref,
                None,
                Some(&g_lqs),
                Some(&g_lsc),
                batch,
                rows,
                hc_lr,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let g_cur_ref = dev.empty_f32(batch * h);
            let g_oqs_ref = dev.empty_u32(batch * (h / 4));
            let g_osc_ref = dev.empty_f32(batch * (h / 32));
            hyperconn::qwen4_hc_collapse_gated_q8_1(
                &dev,
                &g_xn,
                &g_gate_ref,
                Some(&g_cur_ref),
                Some(&g_oqs_ref),
                Some(&g_osc_ref),
                batch,
                hc,
                h,
                true,
            );

            // Fused CMMA HC up + collapse
            let g_cur_fus = dev.empty_f32(batch * h);
            let g_oqs_fus = dev.empty_u32(batch * (h / 4));
            let g_osc_fus = dev.empty_f32(batch * (h / 32));
            gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
                &dev,
                &g_uqs,
                &g_usc,
                &g_lqs,
                &g_lsc,
                &g_xn,
                Some(&g_cur_fus),
                Some(&g_oqs_fus),
                Some(&g_osc_fus),
                batch,
                hc,
                h,
                hc_lr,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );

            let ref_cur = dev.read_f32(&g_cur_ref).unwrap();
            let fus_cur = dev.read_f32(&g_cur_fus).unwrap();
            let f32_diff = max_abs_diff(&fus_cur, &ref_cur);
            assert!(f32_diff < 2e-3, "hc_up_collapse f32 diff={f32_diff}");

            let r_qs = dev.read_u32(&g_oqs_ref).unwrap();
            let r_sc = dev.read_f32(&g_osc_ref).unwrap();
            let f_qs = dev.read_u32(&g_oqs_fus).unwrap();
            let f_sc = dev.read_f32(&g_osc_fus).unwrap();
            let deq_vec = |qs: &[u32], sc: &[f32]| -> Vec<f32> {
                let mut out = vec![0.0f32; batch * h];
                for blk in 0..(batch * (h / 32)) {
                    let d = sc[blk];
                    for w in 0..8 {
                        let p = qs[blk * 8 + w];
                        for bi in 0..4 {
                            out[blk * 32 + w * 4 + bi] =
                                (((p >> (bi * 8)) & 0xFF) as u8 as i8 as f32) * d;
                        }
                    }
                }
                out
            };
            let q8_diff = max_abs_diff(&deq_vec(&f_qs, &f_sc), &deq_vec(&r_qs, &r_sc));
            assert!(q8_diff < 2e-2, "hc_up_collapse q8_1 diff={q8_diff}");
        }
    }

    #[test]
    fn gpu_step4_minimax_kernels_parity() {
        let dev = test_device();

        // 1. Batched BF16, U3_TMAC_64, U2_TMAC, U_PROG24_full, UQ4_BF prefill GEMMs (batch=6 > 4)
        let batch = 6usize;
        let rows = 68usize; // tests Row-Quad partial last quad (68 = 17*4; also try non-mult-of-4 via 66)
        let rows_odd = 66usize;
        let cols = 128usize;

        let mk_w = |r: usize, c: usize, seed: usize| -> Vec<f32> {
            (0..r * c)
                .map(|i| (((i * seed + 7) % 101) as f32 - 50.0) * 0.015)
                .collect()
        };
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 19 + 3) % 73) as f32 - 36.0) * 0.02)
            .collect();
        let g_x = dev.create_f32(&x);
        let g_x_rot = dev.empty_f32(batch * cols);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_x, &g_x_rot, batch * cols);

        // Compare FWHT rows parity against CPU
        let gpu_x_rot = dev.read_f32(&g_x_rot).unwrap();
        let mut cpu_x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut cpu_x_rot).unwrap();
        assert!(max_abs_diff(&gpu_x_rot, &cpu_x_rot) < 1e-4);

        // 1a. BF16 packed GEMM (non-multiple-of-4 rows=66)
        let w_bf = mk_w(rows_odd, cols, 13);
        let mut bf_words = Vec::with_capacity(rows_odd * cols / 2);
        let mut w_bf_rec = Vec::with_capacity(rows_odd * cols);
        for pair in w_bf.as_chunks::<2>().0 {
            let b0 = half::bf16::from_f32(pair[0]);
            let b1 = half::bf16::from_f32(pair[1]);
            bf_words.push((b0.to_bits() as u32) | ((b1.to_bits() as u32) << 16));
            w_bf_rec.push(b0.to_f32());
            w_bf_rec.push(b1.to_f32());
        }
        let g_wbf = dev.create_u32(&bf_words);
        let g_obf = dev.empty_f32(batch * rows_odd);
        uma_quant_kernels::gemm_bf16(&dev, &g_wbf, &g_x, &g_obf, batch, rows_odd, cols);
        let gpu_obf = dev.read_f32(&g_obf).unwrap();
        let cpu_obf = dubu_core::cpu_matvec_f32(&w_bf_rec, &x, rows_odd, cols, batch);
        assert!(
            max_abs_diff(&gpu_obf, &cpu_obf) < 5e-4,
            "gemm_bf16 mismatch"
        );

        // 1b. embedding_bf16_sharded
        let g_toks = dev.create_u32(&[1u32, 33u32, 66u32]); // rank 1 owns [33..66) -> only 33 nonzero!
        let g_emb_out = dev.empty_f32(3 * cols);
        embedding::embedding_bf16_sharded(&dev, &g_wbf, &g_toks, &g_emb_out, 3, cols, 33, 33);
        let emb_out = dev.read_f32(&g_emb_out).unwrap();
        assert!(emb_out[..cols].iter().all(|&v| v == 0.0));
        assert!(max_abs_diff(&emb_out[cols..2 * cols], &w_bf_rec[0..cols]) < 1e-5);
        assert!(emb_out[2 * cols..3 * cols].iter().all(|&v| v == 0.0));

        // 1c. U3_TMAC_64 GEMM
        let w_u364 = mk_w(rows, cols, 23);
        let rep64 = dubu_core::quantize_u3_tmac_64(&w_u364, rows, cols).unwrap();
        let mut deq64 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_u3_tmac_64_row(&rep64, r, &mut deq64[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let g_bp64 = dev.create_u32(&rep64.bitplanes);
        let g_sc64 = dev.create_u32(&rep64.scales);
        let g_o64 = dev.empty_f32(batch * rows);
        uma_quant_kernels::gemm_u3_tmac_64(
            &dev, &g_bp64, &g_sc64, &g_x_rot, &g_o64, batch, rows, cols,
        );
        let gpu_o64 = dev.read_f32(&g_o64).unwrap();
        let cpu_o64 = dubu_core::cpu_matvec_f32(&deq64, &x, rows, cols, batch);
        assert!(
            max_abs_diff(&gpu_o64, &cpu_o64) < 5e-4,
            "gemm_u3_tmac_64 mismatch"
        );

        // 1d. U2_TMAC GEMM
        let rep2 = dubu_core::quantize_u2_tmac(&w_u364, rows, cols).unwrap();
        let mut deq2 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_u2_tmac_row(&rep2, r, &mut deq2[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let g_bp2 = dev.create_u32(&rep2.bitplanes);
        let g_sc2 = dev.create_u32(&rep2.scales);
        let g_o2 = dev.empty_f32(batch * rows);
        uma_quant_kernels::gemm_u2_tmac(&dev, &g_bp2, &g_sc2, &g_x_rot, &g_o2, batch, rows, cols);
        let gpu_o2 = dev.read_f32(&g_o2).unwrap();
        let cpu_o2 = dubu_core::cpu_matvec_f32(&deq2, &x, rows, cols, batch);
        assert!(
            max_abs_diff(&gpu_o2, &cpu_o2) < 5e-4,
            "gemm_u2_tmac mismatch"
        );

        // 1e. U_PROG24_full GEMM (batch=6 > MAX_VERIFY_BATCH)
        let rep_up = dubu_core::quantize_uprog24(&w_u364, rows, cols).unwrap();
        let mut deq_up = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_uprog24_row(
                &rep_up,
                r,
                &mut deq_up[r * cols..(r + 1) * cols],
                false,
            )
            .unwrap();
        }
        let g_up_hi = dev.create_u32(&rep_up.plane_hi);
        let g_up_lo = dev.create_u32(&rep_up.plane_lo);
        let g_up_sc = dev.create_u32(&rep_up.scales);
        let g_oup = dev.empty_f32(batch * rows);
        uma_quant_kernels::gemm_uprog24_full(
            &dev, &g_up_hi, &g_up_lo, &g_up_sc, &g_x_rot, &g_oup, batch, rows, cols,
        );
        let gpu_oup = dev.read_f32(&g_oup).unwrap();
        let cpu_oup = dubu_core::cpu_matvec_f32(&deq_up, &x, rows, cols, batch);
        assert!(
            max_abs_diff(&gpu_oup, &cpu_oup) < 5e-4,
            "gemm_uprog24_full mismatch"
        );

        // 1f. UQ4_BF GEMM (batch=6)
        let rep_uq = dubu_core::quantize_uq4_bf(&w_u364, rows, cols).unwrap();
        let mut deq_uq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dubu_core::dequantize_uq4_bf_row(&rep_uq, r, &mut deq_uq[r * cols..(r + 1) * cols])
                .unwrap();
        }
        let g_uqs = dev.create_u32(&rep_uq.qs);
        let g_usm = dev.create_u32(&rep_uq.scales_mins);
        let g_ouq = dev.empty_f32(batch * rows);
        uma_quant_kernels::gemm_uq4_bf(&dev, &g_uqs, &g_usm, &g_x, &g_ouq, batch, rows, cols);
        let gpu_ouq = dev.read_f32(&g_ouq).unwrap();
        let cpu_ouq = dubu_core::cpu_matvec_f32(&deq_uq, &x, rows, cols, batch);
        assert!(
            max_abs_diff(&gpu_ouq, &cpu_ouq) < 5e-4,
            "gemm_uq4_bf mismatch"
        );

        // 2. fused_add_rms_norm_fwht parity
        let res_in: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.03).sin()).collect();
        let delta: Vec<f32> = (0..batch * cols).map(|i| (i as f32 * 0.05).cos()).collect();
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i as f32) * 0.002).collect();
        let g_res = dev.create_f32(&res_in);
        let g_del = dev.create_f32(&delta);
        let g_nw = dev.create_f32(&norm_w);
        let g_nrm = dev.empty_f32(batch * cols);
        let g_nrm_fwht = dev.empty_f32(batch * cols);
        norm::fused_add_rms_norm_fwht(
            &dev,
            &g_res,
            &g_del,
            &g_nw,
            &g_nrm,
            &g_nrm_fwht,
            batch,
            cols,
            1e-6,
        );
        let cpu_res: Vec<f32> = res_in.iter().zip(&delta).map(|(a, b)| a + b).collect();
        let mut cpu_nrm = vec![0.0f32; batch * cols];
        for t in 0..batch {
            let s = &cpu_res[t * cols..(t + 1) * cols];
            let ss: f32 = s.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ss + 1e-6).sqrt();
            for c in 0..cols {
                cpu_nrm[t * cols + c] = s[c] * inv * norm_w[c];
            }
        }
        let mut cpu_nrm_fwht = cpu_nrm.clone();
        dubu_core::fwht_blocks32(&mut cpu_nrm_fwht).unwrap();
        assert!(max_abs_diff(&dev.read_f32(&g_nrm).unwrap(), &cpu_nrm) < 1e-4);
        assert!(max_abs_diff(&dev.read_f32(&g_nrm_fwht).unwrap(), &cpu_nrm_fwht) < 1e-4);

        // 3. End-to-end MiniMax Attention + MSA Q4H Parity:
        // fused_rope_fwht_kv_q4h_write + fused_msa_ik_norm_rope_q4h_write +
        // msa_score_blocks_q4h + msa_topk_blocks_gpu + sparse_flash_attention_kv_q4h_split
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 64usize;
        let rot_dim = 32usize;
        let seq_len = 8usize;
        let msa_bs = 4usize;
        let n_msa_blk = seq_len / msa_bs; // 2 blocks
        let k_sel = 2usize;
        let kv_bs = 4usize;
        let row_stride_u32 = 9usize; // 64/32=2 subblocks -> 1 scale word + 8 q words = 9 u32
        let ik_dim = 64usize;
        let ik_heads = 2usize;

        let q_in: Vec<f32> = (0..seq_len * nh * hd)
            .map(|i| ((i as f32) * 0.07).sin() * 0.6)
            .collect();
        let k_in: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.11).cos() * 0.6)
            .collect();
        let v_in: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.13).sin() * 0.5)
            .collect();
        let qn_w = vec![1.1f32; hd];
        let kn_w = vec![0.9f32; hd];
        let bt: Vec<u32> = vec![0, 1];

        let g_qi = dev.create_f32(&q_in);
        let g_ki = dev.create_f32(&k_in);
        let g_vi = dev.create_f32(&v_in);
        let g_qnw = dev.create_f32(&qn_w);
        let g_knw = dev.create_f32(&kn_w);
        let g_qo_rot = dev.empty_f32(seq_len * nh * hd);
        let g_bt = dev.create_u32(&bt);
        let g_kc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);
        let g_vc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);

        rope::fused_rope_fwht_kv_q4h_write(
            &dev,
            &g_qi,
            &g_ki,
            &g_vi,
            Some(&g_qnw),
            Some(&g_knw),
            &g_qo_rot,
            &g_bt,
            &g_kc,
            &g_vc,
            0,
            seq_len,
            nh,
            nkv,
            hd,
            rot_dim,
            kv_bs,
            row_stride_u32,
            10_000.0,
            1e-6,
            true,
        );

        let iq_in: Vec<f32> = (0..seq_len * ik_heads * ik_dim)
            .map(|i| ((i as f32) * 0.09).sin())
            .collect();
        let ik_in: Vec<f32> = (0..seq_len * ik_dim)
            .map(|i| ((i as f32) * 0.17).cos())
            .collect();
        let g_iqi = dev.create_f32(&iq_in);
        let g_iki = dev.create_f32(&ik_in);
        let g_iqo_rot = dev.empty_f32(seq_len * ik_heads * ik_dim);
        let g_ikc = dev.empty_u32(bt.len() * kv_bs * row_stride_u32);
        rope::fused_msa_ik_norm_rope_q4h_write(
            &dev,
            &g_iqi,
            &g_iki,
            &g_qnw,
            &g_knw,
            &g_iqo_rot,
            &g_bt,
            &g_ikc,
            0,
            seq_len,
            ik_heads,
            ik_dim,
            rot_dim,
            kv_bs,
            row_stride_u32,
            10_000.0,
            1e-6,
            true,
        );

        let g_scores = dev.empty_f32(seq_len * nkv * n_msa_blk);
        indexer::msa_score_blocks_q4h(
            &dev,
            &g_iqo_rot,
            &g_bt,
            &g_ikc,
            &g_scores,
            seq_len,
            0,
            ik_heads,
            0,
            nkv,
            ik_dim,
            kv_bs,
            row_stride_u32,
            msa_bs,
            n_msa_blk,
            1,
        );
        let g_sel = dev.empty_u32(seq_len * nkv * k_sel);
        indexer::msa_topk_blocks_gpu(&dev, &g_scores, &g_sel, seq_len, nkv, n_msa_blk, k_sel);

        let scale = 1.0f32 / (hd as f32).sqrt();
        let g_pout = dev.empty_f32(seq_len * nh * 2 * hd);
        let g_pml = dev.empty_f32(seq_len * nh * 4);
        let g_aout_rot = dev.empty_f32(seq_len * nh * hd);
        uma_quant_kernels::sparse_flash_attention_kv_q4h_split(
            &dev,
            &g_qo_rot,
            &g_sel,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_pout,
            &g_pml,
            &g_aout_rot,
            seq_len,
            0,
            nh,
            nkv,
            hd,
            kv_bs,
            msa_bs,
            k_sel,
            row_stride_u32,
            scale,
            2,
        );
        // Compare against dense flash_attention_kv_q4h_split on full seq (since k_sel covers all 2 blocks!)
        let g_aout_dense = dev.empty_f32(seq_len * nh * hd);
        uma_quant_kernels::flash_attention_kv_q4h_split(
            &dev,
            &g_qo_rot,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_pout,
            &g_pml,
            &g_aout_dense,
            seq_len,
            0,
            nh,
            nkv,
            hd,
            kv_bs,
            row_stride_u32,
            scale,
            2,
        );
        let sparse_v = dev.read_f32(&g_aout_rot).unwrap();
        let dense_v = dev.read_f32(&g_aout_dense).unwrap();
        assert!(
            max_abs_diff(&sparse_v, &dense_v) < 1e-4,
            "sparse_flash_attention_kv_q4h_split vs dense mismatch"
        );

        // 4. moe_topk_sigmoid_bias + moe_forward_u3_tmac_64 + moe_forward_u2_tmac parity
        let m_batch = 2usize;
        let m_exp = 8usize;
        let m_k = 3usize;
        let m_h = 64usize;
        let m_dff = 64usize;
        let logits: Vec<f32> = (0..m_batch * m_exp)
            .map(|i| (i as f32 * 0.4).sin())
            .collect();
        let bias: Vec<f32> = (0..m_exp).map(|i| (i as f32 - 3.5) * 0.05).collect();
        let g_log = dev.create_f32(&logits);
        let g_bias = dev.create_f32(&bias);
        let g_tidx = dev.empty_u32(m_batch * m_k);
        let g_tw = dev.empty_f32(m_batch * m_k);
        moe::moe_topk_sigmoid_bias(
            &dev,
            &g_log,
            Some(&g_bias),
            &g_tidx,
            &g_tw,
            m_batch,
            m_exp,
            m_k,
            true,
            2.0,
        );
        let gpu_tidx = dev.read_u32(&g_tidx).unwrap();
        let gpu_tw = dev.read_f32(&g_tw).unwrap();

        // CPU reference sigmoid + bias gating
        let mut cpu_idx = vec![0u32; m_batch * m_k];
        let mut cpu_w = vec![0.0f32; m_batch * m_k];
        for t in 0..m_batch {
            let probs: Vec<f32> = (0..m_exp)
                .map(|e| 1.0 / (1.0 + (-logits[t * m_exp + e]).exp()))
                .collect();
            let mut scored: Vec<(usize, f32)> =
                (0..m_exp).map(|e| (e, probs[e] + bias[e])).collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            scored.truncate(m_k);
            let sum_p: f32 = scored.iter().map(|&(e, _)| probs[e]).sum();
            for s in 0..m_k {
                let e = scored[s].0;
                cpu_idx[t * m_k + s] = e as u32;
                cpu_w[t * m_k + s] = probs[e] * (2.0 / sum_p);
            }
        }
        assert_eq!(gpu_tidx, cpu_idx);
        assert!(max_abs_diff(&gpu_tw, &cpu_w) < 1e-5);

        // Quantize 8 synthetic experts into stacked U3_TMAC_64 & U2_TMAC
        let mut g64_bp = Vec::new();
        let mut g64_sc = Vec::new();
        let mut u64_bp = Vec::new();
        let mut u64_sc = Vec::new();
        let mut d64_bp = Vec::new();
        let mut d64_sc = Vec::new();
        let mut g2_bp = Vec::new();
        let mut g2_sc = Vec::new();
        let mut u2_bp = Vec::new();
        let mut u2_sc = Vec::new();
        let mut d2_bp = Vec::new();
        let mut d2_sc = Vec::new();

        let mut g64_deq = Vec::new();
        let mut u64_deq = Vec::new();
        let mut d64_deq = Vec::new();
        for e in 0..m_exp {
            let wg = mk_w(m_dff, m_h, 31 + e);
            let wu = mk_w(m_dff, m_h, 41 + e);
            let wd = mk_w(m_h, m_dff, 51 + e);

            let rg64 = dubu_core::quantize_u3_tmac_64(&wg, m_dff, m_h).unwrap();
            let ru64 = dubu_core::quantize_u3_tmac_64(&wu, m_dff, m_h).unwrap();
            let rd64 = dubu_core::quantize_u3_tmac_64(&wd, m_h, m_dff).unwrap();
            g64_bp.extend_from_slice(&rg64.bitplanes);
            g64_sc.extend_from_slice(&rg64.scales);
            u64_bp.extend_from_slice(&ru64.bitplanes);
            u64_sc.extend_from_slice(&ru64.scales);
            d64_bp.extend_from_slice(&rd64.bitplanes);
            d64_sc.extend_from_slice(&rd64.scales);

            let mut dg = vec![0.0f32; m_dff * m_h];
            let mut du = vec![0.0f32; m_dff * m_h];
            let mut dd = vec![0.0f32; m_h * m_dff];
            for r in 0..m_dff {
                dubu_core::dequantize_u3_tmac_64_row(&rg64, r, &mut dg[r * m_h..(r + 1) * m_h])
                    .unwrap();
                dubu_core::dequantize_u3_tmac_64_row(&ru64, r, &mut du[r * m_h..(r + 1) * m_h])
                    .unwrap();
            }
            for r in 0..m_h {
                dubu_core::dequantize_u3_tmac_64_row(&rd64, r, &mut dd[r * m_dff..(r + 1) * m_dff])
                    .unwrap();
            }
            g64_deq.push(dg);
            u64_deq.push(du);
            d64_deq.push(dd);

            let rg2 = dubu_core::quantize_u2_tmac(&wg, m_dff, m_h).unwrap();
            let ru2 = dubu_core::quantize_u2_tmac(&wu, m_dff, m_h).unwrap();
            let rd2 = dubu_core::quantize_u2_tmac(&wd, m_h, m_dff).unwrap();
            g2_bp.extend_from_slice(&rg2.bitplanes);
            g2_sc.extend_from_slice(&rg2.scales);
            u2_bp.extend_from_slice(&ru2.bitplanes);
            u2_sc.extend_from_slice(&ru2.scales);
            d2_bp.extend_from_slice(&rd2.bitplanes);
            d2_sc.extend_from_slice(&rd2.scales);
        }

        let mx: Vec<f32> = (0..m_batch * m_h)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let g_mx = dev.create_f32(&mx);
        let g_mx_rot = dev.empty_f32(m_batch * m_h);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, m_batch * m_h);
        let g_act = dev.empty_f32(m_batch * m_k * m_dff);
        let g_act_rot = dev.empty_f32(m_batch * m_k * m_dff);
        let g_sh = dev.create_f32(&vec![0.1f32; m_batch * m_h]);
        let g_mout = dev.empty_f32(m_batch * m_h);

        let gg64_bp = dev.create_u32(&g64_bp);
        let gg64_sc = dev.create_u32(&g64_sc);
        let gu64_bp = dev.create_u32(&u64_bp);
        let gu64_sc = dev.create_u32(&u64_sc);
        let gd64_bp = dev.create_u32(&d64_bp);
        let gd64_sc = dev.create_u32(&d64_sc);

        moe::moe_forward_u3_tmac_64(
            &dev,
            &gg64_bp,
            &gg64_sc,
            &gu64_bp,
            &gu64_sc,
            &gd64_bp,
            &gd64_sc,
            &g_mx_rot,
            &g_tidx,
            &g_tw,
            &g_act,
            &g_act_rot,
            Some(&g_sh),
            &g_mout,
            m_batch,
            m_h,
            m_dff,
            m_k,
            1.702,
            7.0,
        );
        let gpu_mout = dev.read_f32(&g_mout).unwrap();
        for t in 0..m_batch {
            let xr = &mx[t * m_h..(t + 1) * m_h];
            let mut acc = vec![0.1f32; m_h];
            for s in 0..m_k {
                let e = cpu_idx[t * m_k + s] as usize;
                let w = cpu_w[t * m_k + s];
                let gv = dubu_core::cpu_matvec_f32(&g64_deq[e], xr, m_dff, m_h, 1);
                let uv = dubu_core::cpu_matvec_f32(&u64_deq[e], xr, m_dff, m_h, 1);
                let mut act = vec![0.0f32; m_dff];
                for i in 0..m_dff {
                    let gc = gv[i].min(7.0);
                    let uc = uv[i].clamp(-7.0, 7.0);
                    act[i] = (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()));
                }
                let dv = dubu_core::cpu_matvec_f32(&d64_deq[e], &act, m_h, m_dff, 1);
                for r in 0..m_h {
                    acc[r] += w * dv[r];
                }
            }
            assert!(
                max_abs_diff(&gpu_mout[t * m_h..(t + 1) * m_h], &acc) < 1e-3,
                "moe_forward_u3_tmac_64 mismatch"
            );
        }

        // Verify expert-grouped WMMA tile16 MoE prefill path (batch = 70 >= 64)
        let p_batch = 70usize;
        let mut ptids = Vec::with_capacity(p_batch * m_k);
        let mut ptw = Vec::with_capacity(p_batch * m_k);
        for t in 0..p_batch {
            for s in 0..m_k {
                ptids.push(((t * 3 + s * 2) % m_exp) as u32);
                ptw.push(0.25 + 0.1 * (s as f32));
            }
        }
        let px: Vec<f32> = (0..p_batch * m_h)
            .map(|i| (i as f32 * 0.03).cos())
            .collect();
        let g_px = dev.create_f32(&px);
        let g_px_rot = dev.empty_f32(p_batch * m_h);
        uma_quant_kernels::fwht_rows_block32(&dev, &g_px, &g_px_rot, p_batch * m_h);
        let g_ptidx = dev.create_u32(&ptids);
        let g_ptw = dev.create_f32(&ptw);
        let g_pact = dev.empty_f32(p_batch * m_k * m_dff);
        let g_pact_rot = dev.empty_f32(p_batch * m_k * m_dff);
        let g_psh = dev.create_f32(&vec![0.1f32; p_batch * m_h]);
        let g_pout = dev.empty_f32(p_batch * m_h);
        moe::moe_forward_u3_tmac_64(
            &dev,
            &gg64_bp,
            &gg64_sc,
            &gu64_bp,
            &gu64_sc,
            &gd64_bp,
            &gd64_sc,
            &g_px_rot,
            &g_ptidx,
            &g_ptw,
            &g_pact,
            &g_pact_rot,
            Some(&g_psh),
            &g_pout,
            p_batch,
            m_h,
            m_dff,
            m_k,
            1.702,
            7.0,
        );
        let gpu_pout = dev.read_f32(&g_pout).unwrap();
        for t in 0..p_batch {
            let xr = &px[t * m_h..(t + 1) * m_h];
            let mut acc = vec![0.1f32; m_h];
            for s in 0..m_k {
                let e = ptids[t * m_k + s] as usize;
                let w = ptw[t * m_k + s];
                let gv = dubu_core::cpu_matvec_f32(&g64_deq[e], xr, m_dff, m_h, 1);
                let uv = dubu_core::cpu_matvec_f32(&u64_deq[e], xr, m_dff, m_h, 1);
                let mut act = vec![0.0f32; m_dff];
                for i in 0..m_dff {
                    let gc = gv[i].min(7.0);
                    let uc = uv[i].clamp(-7.0, 7.0);
                    act[i] = (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()));
                }
                let dv = dubu_core::cpu_matvec_f32(&d64_deq[e], &act, m_h, m_dff, 1);
                for r in 0..m_h {
                    acc[r] += w * dv[r];
                }
            }
            let got = &gpu_pout[t * m_h..(t + 1) * m_h];
            let mad = max_abs_diff(got, &acc);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&g, &a) in got.iter().zip(acc.iter()) {
                dot += (g as f64) * (a as f64);
                na += (g as f64) * (g as f64);
                nb += (a as f64) * (a as f64);
            }
            let cos = if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                1.0
            };
            assert!(
                mad < 2e-2 && cos > 0.999,
                "moe_forward_u3_tmac_64 grouped batch={p_batch} mismatch at t={t}: max_abs_diff={mad}, cos={cos}"
            );
        }

        // Verify gemm_uprog24_full parity at batch = 1 (vec4 GEMV), batch = 70 (WMMA tile32_k64),
        // and batch = 512, 512x128 (WMMA tile64_k64, wgs_64 = 64).
        let up_rows = 128usize;
        let up_cols = 256usize;
        let w_up = mk_w(up_rows, up_cols, 77);
        let rep_up = dubu_core::quantize_uprog24(&w_up, up_rows, up_cols).unwrap();
        let mut deq_up = vec![0.0f32; up_rows * up_cols];
        for r in 0..up_rows {
            dubu_core::dequantize_uprog24_row(
                &rep_up,
                r,
                &mut deq_up[r * up_cols..(r + 1) * up_cols],
                false,
            )
            .unwrap();
        }
        let g_hi = dev.create_u32(&rep_up.plane_hi);
        let g_lo = dev.create_u32(&rep_up.plane_lo);
        let g_sc = dev.create_u32(&rep_up.scales);
        for &ubatch in &[1usize, 70usize] {
            let ux: Vec<f32> = (0..ubatch * up_cols)
                .map(|i| (i as f32 * 0.041).sin())
                .collect();
            let g_ux = dev.create_f32(&ux);
            let g_ux_rot = dev.empty_f32(ubatch * up_cols);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_ux, &g_ux_rot, ubatch * up_cols);
            let g_uout = dev.empty_f32(ubatch * up_rows);
            uma_quant_kernels::gemm_uprog24_full(
                &dev, &g_hi, &g_lo, &g_sc, &g_ux_rot, &g_uout, ubatch, up_rows, up_cols,
            );
            let got = dev.read_f32(&g_uout).unwrap();
            let cpu = dubu_core::cpu_matvec_f32(&deq_up, &ux, up_rows, up_cols, ubatch);
            let mad = max_abs_diff(&got, &cpu);
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&g, &a) in got.iter().zip(cpu.iter()) {
                dot += (g as f64) * (a as f64);
                na += (g as f64) * (g as f64);
                nb += (a as f64) * (a as f64);
            }
            let cos = if na > 0.0 && nb > 0.0 {
                dot / (na.sqrt() * nb.sqrt())
            } else {
                1.0
            };
            assert!(
                mad < 2e-2 && cos > 0.999,
                "gemm_uprog24_full batch={ubatch} mismatch: mad={mad}, cos={cos}"
            );
        }
        {
            let t64_rows = 512usize;
            let t64_cols = 128usize;
            let t64_batch = 512usize;
            let w_t64 = mk_w(t64_rows, t64_cols, 83);
            let rep_t64 = dubu_core::quantize_uprog24(&w_t64, t64_rows, t64_cols).unwrap();
            let mut deq_t64 = vec![0.0f32; t64_rows * t64_cols];
            for r in 0..t64_rows {
                dubu_core::dequantize_uprog24_row(
                    &rep_t64,
                    r,
                    &mut deq_t64[r * t64_cols..(r + 1) * t64_cols],
                    false,
                )
                .unwrap();
            }
            let ux64: Vec<f32> = (0..t64_batch * t64_cols)
                .map(|i| (i as f32 * 0.029).cos() * 0.5)
                .collect();
            let g_t64_hi = dev.create_u32(&rep_t64.plane_hi);
            let g_t64_lo = dev.create_u32(&rep_t64.plane_lo);
            let g_t64_sc = dev.create_u32(&rep_t64.scales);
            let g_ux64 = dev.create_f32(&ux64);
            let g_ux64_rot = dev.empty_f32(t64_batch * t64_cols);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_ux64, &g_ux64_rot, t64_batch * t64_cols);
            let g_out64 = dev.empty_f32(t64_batch * t64_rows);
            uma_quant_kernels::gemm_uprog24_full(
                &dev,
                &g_t64_hi,
                &g_t64_lo,
                &g_t64_sc,
                &g_ux64_rot,
                &g_out64,
                t64_batch,
                t64_rows,
                t64_cols,
            );
            let got64 = dev.read_f32(&g_out64).unwrap();
            let cpu64 = dubu_core::cpu_matvec_f32(&deq_t64, &ux64, t64_rows, t64_cols, t64_batch);
            let mad64 = max_abs_diff(&got64, &cpu64);
            let mut dot64 = 0.0f64;
            let mut na64 = 0.0f64;
            let mut nb64 = 0.0f64;
            for (&g, &a) in got64.iter().zip(cpu64.iter()) {
                dot64 += (g as f64) * (a as f64);
                na64 += (g as f64) * (g as f64);
                nb64 += (a as f64) * (a as f64);
            }
            let cos64 = dot64 / (na64.sqrt() * nb64.sqrt());
            assert!(
                mad64 < 5e-2 && cos64 > 0.9999,
                "gemm_uprog24_full tile64_k64 mismatch: mad={mad64}, cos={cos64}"
            );
        }

        // Verify moe_forward_uprog24 (both SwiGLU-OAI and standard SwiGLU) + add_sigmoid_gated_inplace
        {
            let mut gp_hi = Vec::new();
            let mut gp_lo = Vec::new();
            let mut gp_sc = Vec::new();
            let mut up_hi_v = Vec::new();
            let mut up_lo_v = Vec::new();
            let mut up_sc_v = Vec::new();
            let mut dp_hi = Vec::new();
            let mut dp_lo = Vec::new();
            let mut dp_sc = Vec::new();
            let mut gp_deq = Vec::new();
            let mut up_deq = Vec::new();
            let mut dp_deq = Vec::new();
            for e in 0..m_exp {
                let wg = mk_w(m_dff, m_h, 131 + e);
                let wu = mk_w(m_dff, m_h, 141 + e);
                let wd = mk_w(m_h, m_dff, 151 + e);
                let rg = dubu_core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
                let ru = dubu_core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
                let rd = dubu_core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
                gp_hi.extend_from_slice(&rg.plane_hi);
                gp_lo.extend_from_slice(&rg.plane_lo);
                gp_sc.extend_from_slice(&rg.scales);
                up_hi_v.extend_from_slice(&ru.plane_hi);
                up_lo_v.extend_from_slice(&ru.plane_lo);
                up_sc_v.extend_from_slice(&ru.scales);
                dp_hi.extend_from_slice(&rd.plane_hi);
                dp_lo.extend_from_slice(&rd.plane_lo);
                dp_sc.extend_from_slice(&rd.scales);
                let mut dg = vec![0.0f32; m_dff * m_h];
                let mut du = vec![0.0f32; m_dff * m_h];
                let mut dd = vec![0.0f32; m_h * m_dff];
                for r in 0..m_dff {
                    dubu_core::dequantize_uprog24_row(
                        &rg,
                        r,
                        &mut dg[r * m_h..(r + 1) * m_h],
                        false,
                    )
                    .unwrap();
                    dubu_core::dequantize_uprog24_row(
                        &ru,
                        r,
                        &mut du[r * m_h..(r + 1) * m_h],
                        false,
                    )
                    .unwrap();
                }
                for r in 0..m_h {
                    dubu_core::dequantize_uprog24_row(
                        &rd,
                        r,
                        &mut dd[r * m_dff..(r + 1) * m_dff],
                        false,
                    )
                    .unwrap();
                }
                gp_deq.push(dg);
                up_deq.push(du);
                dp_deq.push(dd);
            }
            let gg_hi = dev.create_u32(&gp_hi);
            let gg_lo = dev.create_u32(&gp_lo);
            let gg_sc = dev.create_u32(&gp_sc);
            let gu_hi = dev.create_u32(&up_hi_v);
            let gu_lo = dev.create_u32(&up_lo_v);
            let gu_sc = dev.create_u32(&up_sc_v);
            let gd_hi = dev.create_u32(&dp_hi);
            let gd_lo = dev.create_u32(&dp_lo);
            let gd_sc = dev.create_u32(&dp_sc);

            for &use_oai in &[true, false] {
                let g_uout = dev.empty_f32(m_batch * m_h);
                moe::moe_forward_uprog24(
                    &dev,
                    &gg_hi,
                    &gg_lo,
                    &gg_sc,
                    &gu_hi,
                    &gu_lo,
                    &gu_sc,
                    &gd_hi,
                    &gd_lo,
                    &gd_sc,
                    &g_mx_rot,
                    &g_tidx,
                    &g_tw,
                    &g_act,
                    &g_act_rot,
                    if use_oai { Some(&g_sh) } else { None },
                    &g_uout,
                    m_batch,
                    m_h,
                    m_dff,
                    m_k,
                    use_oai,
                    1.702,
                    7.0,
                );
                if !use_oai {
                    let sh_logits = vec![0.4f32, -0.7f32];
                    let g_sh_log = dev.create_f32(&sh_logits);
                    moe::add_sigmoid_gated_inplace(&dev, &g_uout, &g_sh, &g_sh_log, m_batch, m_h);
                }
                let got = dev.read_f32(&g_uout).unwrap();
                for t in 0..m_batch {
                    let xr = &mx[t * m_h..(t + 1) * m_h];
                    let sh_mul = if use_oai {
                        1.0
                    } else {
                        let l = if t == 0 { 0.4f32 } else { -0.7f32 };
                        1.0 / (1.0 + (-l).exp())
                    };
                    let mut acc = vec![0.1f32 * sh_mul; m_h];
                    for s in 0..m_k {
                        let e = cpu_idx[t * m_k + s] as usize;
                        let w = cpu_w[t * m_k + s];
                        let gv = dubu_core::cpu_matvec_f32(&gp_deq[e], xr, m_dff, m_h, 1);
                        let uv = dubu_core::cpu_matvec_f32(&up_deq[e], xr, m_dff, m_h, 1);
                        let mut act = vec![0.0f32; m_dff];
                        for i in 0..m_dff {
                            act[i] = if use_oai {
                                let gc = gv[i].min(7.0);
                                let uc = uv[i].clamp(-7.0, 7.0);
                                (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()))
                            } else {
                                uv[i] * (gv[i] / (1.0 + (-gv[i]).exp()))
                            };
                        }
                        let dv = dubu_core::cpu_matvec_f32(&dp_deq[e], &act, m_h, m_dff, 1);
                        for r in 0..m_h {
                            acc[r] += w * dv[r];
                        }
                    }
                    assert!(
                        max_abs_diff(&got[t * m_h..(t + 1) * m_h], &acc) < 2e-2,
                        "moe_forward_uprog24 use_oai={use_oai} mismatch at t={t}"
                    );
                }
            }
        }

        // Verify BF16 vec4 GEMV (batch=1) + WMMA 64x64 (batch=50), F32 vec4 GEMV (batch=1), and GPU BF16 pack/add
        let bf_rows = 128usize;
        let bf_cols = 128usize;
        let w_f32 = mk_w(bf_rows, bf_cols, 91);
        let w_bf16_u32: Vec<u32> = w_f32
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| {
                let lo = half::bf16::from_f32(c[0]).to_bits() as u32;
                let hi = half::bf16::from_f32(c[1]).to_bits() as u32;
                lo | (hi << 16)
            })
            .collect();
        let w_bf16_deq: Vec<f32> = w_f32
            .iter()
            .map(|&v| half::bf16::from_f32(v).to_f32())
            .collect();
        let g_wbf = dev.create_u32(&w_bf16_u32);
        let g_wf32 = dev.create_f32(&w_f32);
        for &bbatch in &[1usize, 50usize] {
            let bx: Vec<f32> = (0..bbatch * bf_cols)
                .map(|i| (i as f32 * 0.037).cos())
                .collect();
            let g_bx = dev.create_f32(&bx);
            let g_bout = dev.empty_f32(bbatch * bf_rows);
            uma_quant_kernels::gemm_bf16(&dev, &g_wbf, &g_bx, &g_bout, bbatch, bf_rows, bf_cols);
            let got = dev.read_f32(&g_bout).unwrap();
            let cpu = dubu_core::cpu_matvec_f32(&w_bf16_deq, &bx, bf_rows, bf_cols, bbatch);
            let mad = max_abs_diff(&got, &cpu);
            assert!(mad < 2e-2, "gemm_bf16 batch={bbatch} mismatch: mad={mad}");
            if bbatch == 1 {
                let g_fout = dev.empty_f32(bf_rows);
                gemm::gemm_f32(&dev, &g_wf32, &g_bx, &g_fout, 1, bf_rows, bf_cols);
                let fgot = dev.read_f32(&g_fout).unwrap();
                let fcpu = dubu_core::cpu_matvec_f32(&w_f32, &bx, bf_rows, bf_cols, 1);
                assert!(
                    max_abs_diff(&fgot, &fcpu) < 1e-4,
                    "gemm_f32 batch=1 vec4 mismatch"
                );
            }
        }

        // Verify Step 5F-2/5F-4 kernels: gemm_f32 tile16_k128 at (64, 128, 4096),
        // gemm_bf16 tile16_k128 at (64, 128, 1024),
        // and hybrid MoE tiles_32 + tiles_16 with skewed routing (hot expert >= 20 tokens + cold <= 16).
        {
            let kbatch = 64usize;
            let krows = 128usize;
            let kcols_f32 = 4096usize;
            let kw_f32 = mk_w(krows, kcols_f32, 107);
            let kx_f32: Vec<f32> = (0..kbatch * kcols_f32)
                .map(|i| (i as f32 * 0.021).sin() * 0.25)
                .collect();
            let g_kw_f32 = dev.create_f32(&kw_f32);
            let g_kx_f32 = dev.create_f32(&kx_f32);
            let g_kf_out = dev.empty_f32(kbatch * krows);
            gemm::gemm_f32(
                &dev, &g_kw_f32, &g_kx_f32, &g_kf_out, kbatch, krows, kcols_f32,
            );
            let kf_got = dev.read_f32(&g_kf_out).unwrap();
            let kf_cpu = dubu_core::cpu_matvec_f32(&kw_f32, &kx_f32, krows, kcols_f32, kbatch);
            let kf_mad = max_abs_diff(&kf_got, &kf_cpu);
            assert!(kf_mad < 5e-2, "gemm_f32 tile16_k128 mismatch: mad={kf_mad}");

            let kcols = 1024usize;
            let kw_bf_f32 = mk_w(krows, kcols, 113);
            let kw_bf_u32: Vec<u32> = kw_bf_f32
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    let lo = half::bf16::from_f32(c[0]).to_bits() as u32;
                    let hi = half::bf16::from_f32(c[1]).to_bits() as u32;
                    lo | (hi << 16)
                })
                .collect();
            let kw_bf_deq: Vec<f32> = kw_bf_f32
                .iter()
                .map(|&v| half::bf16::from_f32(v).to_f32())
                .collect();
            let kx: Vec<f32> = (0..kbatch * kcols)
                .map(|i| (i as f32 * 0.021).sin() * 0.4)
                .collect();
            let g_kw_bf = dev.create_u32(&kw_bf_u32);
            let g_kx = dev.create_f32(&kx);

            let g_kb_out = dev.empty_f32(kbatch * krows);
            uma_quant_kernels::gemm_bf16(&dev, &g_kw_bf, &g_kx, &g_kb_out, kbatch, krows, kcols);
            let kb_got = dev.read_f32(&g_kb_out).unwrap();
            let kb_cpu = dubu_core::cpu_matvec_f32(&kw_bf_deq, &kx, krows, kcols, kbatch);
            let kb_mad = max_abs_diff(&kb_got, &kb_cpu);
            assert!(
                kb_mad < 2e-2,
                "gemm_bf16 tile16_k128 mismatch: mad={kb_mad}"
            );

            // Hybrid MoE: expert 0 gets >=64 tokens (tile32) while experts 1..m_exp-1 get <=16 or remainder (tile16)
            let h_batch = 64usize;
            let mut htids = Vec::with_capacity(h_batch * m_k);
            let mut htw = Vec::with_capacity(h_batch * m_k);
            for t in 0..h_batch {
                for s in 0..m_k {
                    if s == 0 {
                        htids.push(0u32);
                    } else {
                        htids.push((1 + (t + s) % (m_exp - 1)) as u32);
                    }
                    htw.push(0.2 + 0.05 * (s as f32));
                }
            }
            let hx: Vec<f32> = (0..h_batch * m_h)
                .map(|i| (i as f32 * 0.017).cos() * 0.6)
                .collect();
            let g_hx = dev.create_f32(&hx);
            let g_hx_rot = dev.empty_f32(h_batch * m_h);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_hx, &g_hx_rot, h_batch * m_h);
            let g_htidx = dev.create_u32(&htids);
            let g_htw = dev.create_f32(&htw);
            let g_hact = dev.empty_f32(h_batch * m_k * m_dff);
            let g_hact_rot = dev.empty_f32(h_batch * m_k * m_dff);
            let g_hsh = dev.create_f32(&vec![0.05f32; h_batch * m_h]);
            let g_hslot = dev.empty_f32(h_batch * m_k * m_h);
            let g_hout = dev.empty_f32(h_batch * m_h);
            moe::moe_forward_u3_tmac_64_with_scratch(
                &dev,
                &gg64_bp,
                &gg64_sc,
                &gu64_bp,
                &gu64_sc,
                &gd64_bp,
                &gd64_sc,
                &g_hx_rot,
                &g_htidx,
                &g_htw,
                &g_hact,
                &g_hact_rot,
                Some(&g_hsh),
                Some(&g_hslot),
                &g_hout,
                h_batch,
                m_h,
                m_dff,
                m_k,
                1.702,
                7.0,
            );
            let hgot_all = dev.read_f32(&g_hout).unwrap();
            for t in 0..h_batch {
                let xr = &hx[t * m_h..(t + 1) * m_h];
                let mut acc = vec![0.05f32; m_h];
                for s in 0..m_k {
                    let e = htids[t * m_k + s] as usize;
                    let w = htw[t * m_k + s];
                    let gv = dubu_core::cpu_matvec_f32(&g64_deq[e], xr, m_dff, m_h, 1);
                    let uv = dubu_core::cpu_matvec_f32(&u64_deq[e], xr, m_dff, m_h, 1);
                    let mut act = vec![0.0f32; m_dff];
                    for i in 0..m_dff {
                        let gc = gv[i].min(7.0);
                        let uc = uv[i].clamp(-7.0, 7.0);
                        act[i] = (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()));
                    }
                    let dv = dubu_core::cpu_matvec_f32(&d64_deq[e], &act, m_h, m_dff, 1);
                    for r in 0..m_h {
                        acc[r] += w * dv[r];
                    }
                }
                let got = &hgot_all[t * m_h..(t + 1) * m_h];
                let mad = max_abs_diff(got, &acc);
                assert!(
                    mad < 2e-2,
                    "moe_forward_u3_tmac_64 hybrid mismatch at t={t}: mad={mad}"
                );
            }
        }
        let loc: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) * 0.13).collect();
        let peer: Vec<f32> = (0..128).map(|i| (i as f32 - 20.0) * -0.09).collect();
        let g_loc = dev.create_f32(&loc);
        let g_peer = dev.create_f32(&peer);
        let g_pack = dev.empty_u32(64);
        let g_sum = dev.empty_f32(128);
        uma_quant_kernels::pack_f32_to_bf16_u32(&dev, &g_peer, &g_pack, 128);
        uma_quant_kernels::add_f32_with_bf16_u32(&dev, &g_loc, &g_pack, &g_sum, 128);
        let got_sum = dev.read_f32(&g_sum).unwrap();
        let cpu_sum: Vec<f32> = loc
            .iter()
            .zip(peer.iter())
            .map(|(&l, &p)| l + half::bf16::from_f32(p).to_f32())
            .collect();
        assert!(
            max_abs_diff(&got_sum, &cpu_sum) < 1e-5,
            "pack_f32_to_bf16_u32 + add_f32_with_bf16_u32 mismatch"
        );

        // Verify Step 5I-1 fused add_residual_comm_bf16_u32 and fused_add_comm_bf16_rms_norm_fwht
        {
            let f_res: Vec<f32> = (0..128).map(|i| (i as f32 * 0.07).sin() * 0.8).collect();
            let f_wt: Vec<f32> = (0..64).map(|i| 0.8 + 0.005 * (i as f32)).collect();
            let g_fres = dev.create_f32(&f_res);
            let g_fwt = dev.create_f32(&f_wt);
            let g_fnorm = dev.empty_f32(128);
            let g_ffwht = dev.empty_f32(128);
            norm::fused_add_comm_bf16_rms_norm_fwht(
                &dev, &g_fres, &g_loc, &g_pack, &g_fwt, &g_fnorm, &g_ffwht, 2, 64, 1e-5,
            );
            let got_fres = dev.read_f32(&g_fres).unwrap();
            let got_fnorm = dev.read_f32(&g_fnorm).unwrap();
            let got_ffwht = dev.read_f32(&g_ffwht).unwrap();
            let mut cpu_fres: Vec<f32> = f_res
                .iter()
                .zip(cpu_sum.iter())
                .map(|(&r, &s)| r + s)
                .collect();
            assert!(
                max_abs_diff(&got_fres, &cpu_fres) < 1e-5,
                "fused_add_comm_bf16 residual mismatch"
            );
            let mut cpu_fnorm = vec![0.0f32; 128];
            for r in 0..2usize {
                let row = &cpu_fres[r * 64..(r + 1) * 64];
                let ss: f32 = row.iter().map(|&v| v * v).sum();
                let inv = 1.0 / (ss / 64.0 + 1e-5).sqrt();
                for c in 0..64usize {
                    cpu_fnorm[r * 64 + c] = row[c] * inv * f_wt[c];
                }
            }
            assert!(
                max_abs_diff(&got_fnorm, &cpu_fnorm) < 1e-4,
                "fused_add_comm_bf16_rms_norm mismatch"
            );
            let mut cpu_ffwht = cpu_fnorm.clone();
            dubu_core::fwht_blocks32(&mut cpu_ffwht).unwrap();
            assert!(
                max_abs_diff(&got_ffwht, &cpu_ffwht) < 1e-4,
                "fused_add_comm_bf16_rms_norm_fwht mismatch"
            );

            uma_quant_kernels::add_residual_comm_bf16_u32(&dev, &g_fres, &g_loc, &g_pack, 128);
            let got_fres2 = dev.read_f32(&g_fres).unwrap();
            for (r, &s) in cpu_fres.iter_mut().zip(cpu_sum.iter()) {
                *r += s;
            }
            assert!(
                max_abs_diff(&got_fres2, &cpu_fres) < 1e-5,
                "add_residual_comm_bf16_u32 mismatch"
            );
        }

        // Smoke + finiteness check on moe_forward_u2_tmac
        let gg2_bp = dev.create_u32(&g2_bp);
        let gg2_sc = dev.create_u32(&g2_sc);
        let gu2_bp = dev.create_u32(&u2_bp);
        let gu2_sc = dev.create_u32(&u2_sc);
        let gd2_bp = dev.create_u32(&d2_bp);
        let gd2_sc = dev.create_u32(&d2_sc);
        moe::moe_forward_u2_tmac(
            &dev,
            &gg2_bp,
            &gg2_sc,
            &gu2_bp,
            &gu2_sc,
            &gd2_bp,
            &gd2_sc,
            &g_mx_rot,
            &g_tidx,
            &g_tw,
            &g_act,
            &g_act_rot,
            Some(&g_sh),
            &g_mout,
            m_batch,
            m_h,
            m_dff,
            m_k,
            1.702,
            7.0,
        );
        let gpu_u2_out = dev.read_f32(&g_mout).unwrap();
        assert!(gpu_u2_out.iter().all(|v| v.is_finite()));

        // Verify Step 5D.1 FlashAttention-2 WMMA prefill (batch=70, start_pos=17, hd=128)
        {
            let fa_batch = 70usize;
            let fa_start = 17usize;
            let fa_nh = 4usize;
            let fa_nkv = 2usize;
            let fa_hd = 128usize;
            let fa_bs = 16usize;
            let fa_kv_len = fa_start + fa_batch;
            let fa_nblocks = fa_kv_len.div_ceil(fa_bs);
            let fa_stride = 17usize;

            let q_plain: Vec<f32> = (0..fa_batch * fa_nh * fa_hd)
                .map(|i| ((i as f32) * 0.051).sin() * 0.4)
                .collect();
            let mut q_rot = q_plain.clone();
            dubu_core::fwht_blocks32(&mut q_rot).unwrap();

            let mut k_raw = Vec::with_capacity(fa_nblocks * fa_bs * fa_nkv * fa_stride);
            let mut v_raw = Vec::with_capacity(fa_nblocks * fa_bs * fa_nkv * fa_stride);
            let mut k_rec = vec![0.0f32; fa_kv_len * fa_nkv * fa_hd];
            let mut v_rec = vec![0.0f32; fa_kv_len * fa_nkv * fa_hd];
            for pos in 0..(fa_nblocks * fa_bs) {
                for kh in 0..fa_nkv {
                    let kf: Vec<f32> = (0..fa_hd)
                        .map(|d| (((pos * 11 + kh * 7 + d) as f32) * 0.043).sin() * 0.6)
                        .collect();
                    let vf: Vec<f32> = (0..fa_hd)
                        .map(|d| (((pos * 19 + kh * 5 + d) as f32) * 0.037).cos() * 0.5)
                        .collect();
                    let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                    let vq = dubu_core::quantize_kv_q4_h_row(&vf).unwrap();
                    k_raw.extend_from_slice(&kq);
                    v_raw.extend_from_slice(&vq);
                    if pos < fa_kv_len {
                        let base = (pos * fa_nkv + kh) * fa_hd;
                        dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + fa_hd])
                            .unwrap();
                        dubu_core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + fa_hd])
                            .unwrap();
                    }
                }
            }
            let bt: Vec<u32> = (0..fa_nblocks as u32).collect();
            let g_qr = dev.create_f32(&q_rot);
            let g_bt = dev.create_u32(&bt);
            let g_kc = dev.create_u32(&k_raw);
            let g_vc = dev.create_u32(&v_raw);
            let g_or = dev.empty_f32(fa_batch * fa_nh * fa_hd);
            let g_o = dev.empty_f32(fa_batch * fa_nh * fa_hd);
            let fa_scale = 1.0f32 / (fa_hd as f32).sqrt();
            uma_quant_kernels::flash_attention_kv_q4h(
                &dev, &g_qr, &g_bt, &g_kc, &g_vc, &g_or, fa_batch, fa_start, fa_nh, fa_nkv, fa_hd,
                fa_bs, fa_stride, fa_scale,
            );
            uma_quant_kernels::fwht_rows_block32(&dev, &g_or, &g_o, fa_batch * fa_nh * fa_hd);
            let got_fa = dev.read_f32(&g_o).unwrap();

            let mut cpu_fa = vec![0.0f32; fa_batch * fa_nh * fa_hd];
            for b in 0..fa_batch {
                let q_pos = fa_start + b;
                let klen = q_pos + 1;
                for h in 0..fa_nh {
                    let kh = h / (fa_nh / fa_nkv);
                    let qb = (b * fa_nh + h) * fa_hd;
                    let mut scores = vec![0.0f32; klen];
                    let mut mx = f32::NEG_INFINITY;
                    for (t, slot) in scores.iter_mut().enumerate().take(klen) {
                        let kb = (t * fa_nkv + kh) * fa_hd;
                        let mut dot = 0.0f32;
                        for d in 0..fa_hd {
                            dot += q_plain[qb + d] * k_rec[kb + d];
                        }
                        let sc = dot * fa_scale;
                        *slot = sc;
                        mx = mx.max(sc);
                    }
                    let mut sum_e = 0.0f32;
                    for slot in scores.iter_mut().take(klen) {
                        let e = (*slot - mx).exp();
                        *slot = e;
                        sum_e += e;
                    }
                    for (t, &score) in scores.iter().enumerate().take(klen) {
                        let p = score / sum_e;
                        let vb = (t * fa_nkv + kh) * fa_hd;
                        for d in 0..fa_hd {
                            cpu_fa[qb + d] += p * v_rec[vb + d];
                        }
                    }
                }
            }
            let fa_mad = max_abs_diff(&got_fa, &cpu_fa);
            assert!(
                fa_mad < 5e-2,
                "flash_attention_kv_q4h prefill WMMA mismatch: max_abs_diff={fa_mad}"
            );
        }

        // Verify Step 5D.3 moe_forward_u3_tmac_64_with_scratch (tile32_k128, h=128, d_ff=128, batch=70)
        // exercising both cnt <= 16 and cnt = 25 expert tiles.
        {
            let m3_batch = 70usize;
            let m3_exp = 6usize;
            let m3_k = 2usize;
            let m3_h = 128usize;
            let m3_dff = 128usize;

            let mut mg = Vec::new();
            let mut mgs = Vec::new();
            let mut mu = Vec::new();
            let mut mus = Vec::new();
            let mut md = Vec::new();
            let mut mds = Vec::new();
            let mut g_deq = Vec::new();
            let mut u_deq = Vec::new();
            let mut d_deq = Vec::new();
            for e in 0..m3_exp {
                let wg = mk_w(m3_dff, m3_h, 300 + e);
                let wu = mk_w(m3_dff, m3_h, 400 + e);
                let wd = mk_w(m3_h, m3_dff, 500 + e);
                let rg = dubu_core::quantize_u3_tmac_64(&wg, m3_dff, m3_h).unwrap();
                let ru = dubu_core::quantize_u3_tmac_64(&wu, m3_dff, m3_h).unwrap();
                let rd = dubu_core::quantize_u3_tmac_64(&wd, m3_h, m3_dff).unwrap();
                mg.extend_from_slice(&rg.bitplanes);
                mgs.extend_from_slice(&rg.scales);
                mu.extend_from_slice(&ru.bitplanes);
                mus.extend_from_slice(&ru.scales);
                md.extend_from_slice(&rd.bitplanes);
                mds.extend_from_slice(&rd.scales);
                let mut dg = vec![0.0f32; m3_dff * m3_h];
                let mut du = vec![0.0f32; m3_dff * m3_h];
                for r in 0..m3_dff {
                    dubu_core::dequantize_u3_tmac_64_row(&rg, r, &mut dg[r * m3_h..(r + 1) * m3_h])
                        .unwrap();
                    dubu_core::dequantize_u3_tmac_64_row(&ru, r, &mut du[r * m3_h..(r + 1) * m3_h])
                        .unwrap();
                }
                let mut dd = vec![0.0f32; m3_h * m3_dff];
                for r in 0..m3_h {
                    dubu_core::dequantize_u3_tmac_64_row(
                        &rd,
                        r,
                        &mut dd[r * m3_dff..(r + 1) * m3_dff],
                    )
                    .unwrap();
                }
                g_deq.push(dg);
                u_deq.push(du);
                d_deq.push(dd);
            }

            let mut tids = Vec::with_capacity(m3_batch * m3_k);
            let mut tws = Vec::with_capacity(m3_batch * m3_k);
            for t in 0..m3_batch {
                // First 25 tokens use expert 0 (cnt=25 > 16), remainder rotate through experts 1..5 (cnt <= 16)
                let e0 = if t < 25 { 0u32 } else { (1 + (t % 5)) as u32 };
                let e1 = (1 + ((t + 2) % 5)) as u32;
                tids.push(e0);
                tids.push(e1);
                tws.push(0.65);
                tws.push(0.35);
            }
            let mx: Vec<f32> = (0..m3_batch * m3_h)
                .map(|i| ((i as f32) * 0.031).sin() * 0.5)
                .collect();
            let g_mx = dev.create_f32(&mx);
            let g_mx_rot = dev.empty_f32(m3_batch * m3_h);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, m3_batch * m3_h);
            let g_tidx = dev.create_u32(&tids);
            let g_tw = dev.create_f32(&tws);
            let g_act = dev.empty_f32(m3_batch * m3_k * m3_dff);
            let g_act_rot = dev.empty_f32(m3_batch * m3_k * m3_dff);
            let g_slot = dev.empty_f32(m3_batch * m3_k * m3_h);
            let g_out = dev.empty_f32(m3_batch * m3_h);

            let gg = dev.create_u32(&mg);
            let ggs = dev.create_u32(&mgs);
            let gu = dev.create_u32(&mu);
            let gus = dev.create_u32(&mus);
            let gd = dev.create_u32(&md);
            let gds = dev.create_u32(&mds);
            moe::moe_forward_u3_tmac_64_with_scratch(
                &dev,
                &gg,
                &ggs,
                &gu,
                &gus,
                &gd,
                &gds,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                None,
                Some(&g_slot),
                &g_out,
                m3_batch,
                m3_h,
                m3_dff,
                m3_k,
                1.702,
                7.0,
            );
            let got_m3 = dev.read_f32(&g_out).unwrap();
            for t in 0..m3_batch {
                let xr = &mx[t * m3_h..(t + 1) * m3_h];
                let mut acc = vec![0.0f32; m3_h];
                for s in 0..m3_k {
                    let e = tids[t * m3_k + s] as usize;
                    let w = tws[t * m3_k + s];
                    let gv = dubu_core::cpu_matvec_f32(&g_deq[e], xr, m3_dff, m3_h, 1);
                    let uv = dubu_core::cpu_matvec_f32(&u_deq[e], xr, m3_dff, m3_h, 1);
                    let mut act = vec![0.0f32; m3_dff];
                    for i in 0..m3_dff {
                        let gc = gv[i].min(7.0);
                        let uc = uv[i].clamp(-7.0, 7.0);
                        act[i] = (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()));
                    }
                    let dv = dubu_core::cpu_matvec_f32(&d_deq[e], &act, m3_h, m3_dff, 1);
                    for r in 0..m3_h {
                        acc[r] += w * dv[r];
                    }
                }
                let got = &got_m3[t * m3_h..(t + 1) * m3_h];
                let mad = max_abs_diff(got, &acc);
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&g, &a) in got.iter().zip(acc.iter()) {
                    dot += (g as f64) * (a as f64);
                    na += (g as f64) * (g as f64);
                    nb += (a as f64) * (a as f64);
                }
                let cos = if na > 0.0 && nb > 0.0 {
                    dot / (na.sqrt() * nb.sqrt())
                } else {
                    1.0
                };
                assert!(
                    mad < 1.5e-1 && cos > 0.9999,
                    "moe_forward_u3_tmac_64 tile32_k128 mismatch at t={t}: mad={mad}, cos={cos}"
                );
            }

            // Also verify w256 tile32_k128 path (batch = 310 > 300, h=128, d_ff=128)
            let m4_batch = 310usize;
            let mut tids4 = Vec::with_capacity(m4_batch * m3_k);
            let mut tws4 = Vec::with_capacity(m4_batch * m3_k);
            for t in 0..m4_batch {
                let e0 = if t < 25 { 0u32 } else { (1 + (t % 5)) as u32 };
                let e1 = (1 + ((t + 2) % 5)) as u32;
                tids4.push(e0);
                tids4.push(e1);
                tws4.push(0.65);
                tws4.push(0.35);
            }
            let mx4: Vec<f32> = (0..m4_batch * m3_h)
                .map(|i| ((i as f32) * 0.019).sin() * 0.5)
                .collect();
            let g_mx4 = dev.create_f32(&mx4);
            let g_mx4_rot = dev.empty_f32(m4_batch * m3_h);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_mx4, &g_mx4_rot, m4_batch * m3_h);
            let g_tidx4 = dev.create_u32(&tids4);
            let g_tw4 = dev.create_f32(&tws4);
            let g_act4 = dev.empty_f32(m4_batch * m3_k * m3_dff);
            let g_act4_rot = dev.empty_f32(m4_batch * m3_k * m3_dff);
            let g_slot4 = dev.empty_f32(m4_batch * m3_k * m3_h);
            let g_out4 = dev.empty_f32(m4_batch * m3_h);
            moe::moe_forward_u3_tmac_64_with_scratch(
                &dev,
                &gg,
                &ggs,
                &gu,
                &gus,
                &gd,
                &gds,
                &g_mx4_rot,
                &g_tidx4,
                &g_tw4,
                &g_act4,
                &g_act4_rot,
                None,
                Some(&g_slot4),
                &g_out4,
                m4_batch,
                m3_h,
                m3_dff,
                m3_k,
                1.702,
                7.0,
            );
            let got_m4 = dev.read_f32(&g_out4).unwrap();
            for &t in &[0usize, 15, 16, 24, 294, 309] {
                let xr = &mx4[t * m3_h..(t + 1) * m3_h];
                let mut acc = vec![0.0f32; m3_h];
                for s in 0..m3_k {
                    let e = tids4[t * m3_k + s] as usize;
                    let w = tws4[t * m3_k + s];
                    let gv = dubu_core::cpu_matvec_f32(&g_deq[e], xr, m3_dff, m3_h, 1);
                    let uv = dubu_core::cpu_matvec_f32(&u_deq[e], xr, m3_dff, m3_h, 1);
                    let mut act = vec![0.0f32; m3_dff];
                    for i in 0..m3_dff {
                        let gc = gv[i].min(7.0);
                        let uc = uv[i].clamp(-7.0, 7.0);
                        act[i] = (uc + 1.0) * (gc / (1.0 + (-gc * 1.702).exp()));
                    }
                    let dv = dubu_core::cpu_matvec_f32(&d_deq[e], &act, m3_h, m3_dff, 1);
                    for r in 0..m3_h {
                        acc[r] += w * dv[r];
                    }
                }
                let got = &got_m4[t * m3_h..(t + 1) * m3_h];
                let mad = max_abs_diff(got, &acc);
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&g, &a) in got.iter().zip(acc.iter()) {
                    dot += (g as f64) * (a as f64);
                    na += (g as f64) * (g as f64);
                    nb += (a as f64) * (a as f64);
                }
                let cos = if na > 0.0 && nb > 0.0 {
                    dot / (na.sqrt() * nb.sqrt())
                } else {
                    1.0
                };
                assert!(
                    mad < 1e-1 && cos > 0.9999,
                    "moe_forward_u3_tmac_64 tile32_k128 w256 mismatch at t={t}: mad={mad}, cos={cos}"
                );
            }
        }

        // Strata MoE route tail skipping parity: ratio=0.0 matches base, ratio=0.5 zeroes low tail & renormalizes
        let ts_logits = vec![3.0f32, 2.5, 0.1, -1.0, -2.0, -3.0];
        let g_ts_logits = dev.create_f32(&ts_logits);
        let g_ts_idx0 = dev.empty_u32(4);
        let g_ts_w0 = dev.empty_f32(4);
        moe::moe_topk_softmax(&dev, &g_ts_logits, &g_ts_idx0, &g_ts_w0, 1, 6, 4, true, 1.0);
        let g_ts_idx_s0 = dev.empty_u32(4);
        let g_ts_w_s0 = dev.empty_f32(4);
        moe::moe_topk_softmax_with_skip(
            &dev,
            &g_ts_logits,
            &g_ts_idx_s0,
            &g_ts_w_s0,
            1,
            6,
            4,
            true,
            1.0,
            0.0,
        );
        assert_eq!(
            dev.read_u32(&g_ts_idx0).unwrap(),
            dev.read_u32(&g_ts_idx_s0).unwrap()
        );
        assert_eq!(
            dev.read_f32(&g_ts_w0).unwrap(),
            dev.read_f32(&g_ts_w_s0).unwrap()
        );

        let g_ts_idx_s5 = dev.empty_u32(4);
        let g_ts_w_s5 = dev.empty_f32(4);
        moe::moe_topk_softmax_with_skip(
            &dev,
            &g_ts_logits,
            &g_ts_idx_s5,
            &g_ts_w_s5,
            1,
            6,
            4,
            true,
            1.0,
            0.5,
        );
        let skipped_w = dev.read_f32(&g_ts_w_s5).unwrap();
        assert!(skipped_w[0] > 0.0 && skipped_w[1] > 0.0);
        assert_eq!(skipped_w[2], 0.0);
        assert_eq!(skipped_w[3], 0.0);
        let sum_w: f32 = skipped_w.iter().sum();
        assert!(
            (sum_w - 1.0).abs() < 1e-4,
            "renormalized weights sum={sum_w}"
        );

        // Portable Q8_0SoA f32 MoE Stage1+Stage2 parity + tail-skip zero check
        let q8_h = 256usize;
        let q8_dff = 256usize;
        let q8_exp = 3usize;
        let q8_k = 2usize;
        let q8_b = 2usize;
        let make_q8_proj = |rows_per_exp: usize, cols: usize, seed: usize| {
            let mut raw = Vec::with_capacity(q8_exp * rows_per_exp * (cols / 32) * 34);
            let mut f32_all = vec![0.0f32; q8_exp * rows_per_exp * cols];
            for e in 0..q8_exp {
                for r in 0..rows_per_exp {
                    let row_vals: Vec<f32> = (0..cols)
                        .map(|c| (((e * 17 + r * 5 + c + seed) % 19) as f32 - 9.0) * 0.04)
                        .collect();
                    let qb = dubu_core::quantize_q8_0_row(&row_vals).unwrap();
                    let base = (e * rows_per_exp + r) * cols;
                    dubu_core::dequantize_row(
                        dubu_core::DType::Q8_0,
                        &qb,
                        &mut f32_all[base..base + cols],
                    )
                    .unwrap();
                    raw.extend_from_slice(&qb);
                }
            }
            let rep = dubu_core::repack_q8_0_multi_into(
                &[(&raw, q8_exp * rows_per_exp)],
                cols,
                false,
                Vec::new(),
                Vec::new(),
            )
            .unwrap();
            (
                dev.create_u32_from_vec_u8(rep.qs),
                dev.create_u32_from_vec_u8(rep.scales),
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
                f32_all,
            )
        };
        let (gq, gs, gqs, gss, gf) = make_q8_proj(q8_dff, q8_h, 1);
        let (uq, us, _, _, uf) = make_q8_proj(q8_dff, q8_h, 2);
        let (dq, ds, dqs, dss, df) = make_q8_proj(q8_h, q8_dff, 3);
        let m_x: Vec<f32> = (0..q8_b * q8_h)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let m_idx = vec![0u32, 2u32, 1u32, 0u32];
        let m_w = vec![0.75f32, 0.25, 1.0, 0.0];
        let g_mx = dev.create_f32(&m_x);
        let g_midx = dev.create_u32(&m_idx);
        let g_mw = dev.create_f32(&m_w);
        let g_mact = dev.empty_f32(q8_b * q8_k * q8_dff);
        let g_mout = dev.empty_f32(q8_b * q8_h);
        moe::moe_stage1_q8_0_soa_f32(
            &dev, &gq, &gs, &uq, &us, &g_mx, &g_midx, &g_mact, q8_b, q8_h, q8_dff, q8_k, gqs, gss,
        );
        moe::moe_stage2_q8_0_soa_f32(
            &dev, &dq, &ds, &g_mact, &g_midx, &g_mw, &g_mout, q8_b, q8_h, q8_dff, q8_k, dqs, dss,
        );
        let got_q8 = dev.read_f32(&g_mout).unwrap();
        for t in 0..q8_b {
            let xr = &m_x[t * q8_h..(t + 1) * q8_h];
            let mut ref_out = vec![0.0f32; q8_h];
            for s in 0..q8_k {
                let w = m_w[t * q8_k + s];
                if w == 0.0 {
                    continue;
                }
                let e = m_idx[t * q8_k + s] as usize;
                let gv = dubu_core::cpu_matvec_f32(
                    &gf[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let uv = dubu_core::cpu_matvec_f32(
                    &uf[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                    xr,
                    q8_dff,
                    q8_h,
                    1,
                );
                let act: Vec<f32> = gv
                    .iter()
                    .zip(uv.iter())
                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                    .collect();
                let dv = dubu_core::cpu_matvec_f32(
                    &df[e * q8_h * q8_dff..(e + 1) * q8_h * q8_dff],
                    &act,
                    q8_h,
                    q8_dff,
                    1,
                );
                for r in 0..q8_h {
                    ref_out[r] += w * dv[r];
                }
            }
            let mad = max_abs_diff(&got_q8[t * q8_h..(t + 1) * q8_h], &ref_out);
            assert!(mad < 1e-2, "moe_q8_0_soa_f32 mismatch at t={t}: mad={mad}");
        }

        // Direct GGML Q4_K / Q5_K / Q6_K / Q5_0 MoE Stage1+Stage2 parity
        for (gate_dt, up_dt, down_dt) in [
            (
                dubu_core::DType::Q4_K,
                dubu_core::DType::Q4_K,
                dubu_core::DType::Q4_K,
            ),
            (
                dubu_core::DType::Q5_K,
                dubu_core::DType::Q5_K,
                dubu_core::DType::Q5_0,
            ),
            (
                dubu_core::DType::Q4_K,
                dubu_core::DType::Q4_K,
                dubu_core::DType::Q6_K,
            ),
        ] {
            let make_raw_proj =
                |dt: dubu_core::DType, rows_per_exp: usize, cols: usize, seed: u8| {
                    let row_b = dt.row_bytes(cols).unwrap();
                    let total_rows = q8_exp * rows_per_exp;
                    let mut raw = vec![0u8; total_rows * row_b];
                    let mut f32_all = vec![0.0f32; total_rows * cols];
                    let bs = dt.block_bytes();
                    let nb = cols / dt.block_size();
                    for r in 0..total_rows {
                        for b in 0..nb {
                            let off = r * row_b + b * bs;
                            for k in 0..bs {
                                raw[off + k] = ((r as u8).wrapping_mul(13)
                                    ^ (b as u8).wrapping_mul(7)
                                    ^ (k as u8).wrapping_mul(3)
                                    ^ seed)
                                    | 0x01;
                            }
                            let s_bits =
                                half::f16::from_f32(0.002 + (((r + b) % 5) as f32) * 0.0005)
                                    .to_le_bytes();
                            match dt {
                                dubu_core::DType::Q6_K => {
                                    raw[off + 208] = s_bits[0];
                                    raw[off + 209] = s_bits[1];
                                }
                                dubu_core::DType::Q4_K | dubu_core::DType::Q5_K => {
                                    raw[off] = s_bits[0];
                                    raw[off + 1] = s_bits[1];
                                    raw[off + 2] = s_bits[0];
                                    raw[off + 3] = s_bits[1];
                                }
                                dubu_core::DType::Q5_0 => {
                                    raw[off] = s_bits[0];
                                    raw[off + 1] = s_bits[1];
                                }
                                _ => {}
                            }
                        }
                        dubu_core::dequantize_row(
                            dt,
                            &raw[r * row_b..(r + 1) * row_b],
                            &mut f32_all[r * cols..(r + 1) * cols],
                        )
                        .unwrap();
                    }
                    (dev.create_u32_from_bytes(&raw), f32_all)
                };
            let (gg, gf2) = make_raw_proj(gate_dt, q8_dff, q8_h, 11);
            let (ug, uf2) = make_raw_proj(up_dt, q8_dff, q8_h, 23);
            let (dg, df2) = make_raw_proj(down_dt, q8_h, q8_dff, 37);
            moe::moe_stage1_ggml_raw(
                &dev, &gg, gate_dt, &ug, up_dt, &g_mx, &g_midx, &g_mact, q8_b, q8_h, q8_dff, q8_k,
            );
            let got_act = dev.read_f32(&g_mact).unwrap();
            for t in 0..q8_b {
                let xr = &m_x[t * q8_h..(t + 1) * q8_h];
                for s in 0..q8_k {
                    let e = m_idx[t * q8_k + s] as usize;
                    let gv = dubu_core::cpu_matvec_f32(
                        &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                        xr,
                        q8_dff,
                        q8_h,
                        1,
                    );
                    let uv = dubu_core::cpu_matvec_f32(
                        &uf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                        xr,
                        q8_dff,
                        q8_h,
                        1,
                    );
                    let ref_act: Vec<f32> = gv
                        .iter()
                        .zip(uv.iter())
                        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                        .collect();
                    let off = (t * q8_k + s) * q8_dff;
                    let mad = max_abs_diff(&got_act[off..off + q8_dff], &ref_act);
                    assert!(
                        mad < 5e-2,
                        "stage1 ({gate_dt:?}/{up_dt:?}) mismatch at t={t} s={s}: mad={mad} got0={} ref0={}",
                        got_act[off],
                        ref_act[0]
                    );
                }
            }
            moe::moe_stage2_ggml_raw(
                &dev, &dg, down_dt, &g_mact, &g_midx, &g_mw, &g_mout, q8_b, q8_h, q8_dff, q8_k,
            );
            let got_raw = dev.read_f32(&g_mout).unwrap();
            for t in 0..q8_b {
                let xr = &m_x[t * q8_h..(t + 1) * q8_h];
                let mut ref_out = vec![0.0f32; q8_h];
                for s in 0..q8_k {
                    let w = m_w[t * q8_k + s];
                    if w == 0.0 {
                        continue;
                    }
                    let e = m_idx[t * q8_k + s] as usize;
                    let gv = dubu_core::cpu_matvec_f32(
                        &gf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                        xr,
                        q8_dff,
                        q8_h,
                        1,
                    );
                    let uv = dubu_core::cpu_matvec_f32(
                        &uf2[e * q8_dff * q8_h..(e + 1) * q8_dff * q8_h],
                        xr,
                        q8_dff,
                        q8_h,
                        1,
                    );
                    let act: Vec<f32> = gv
                        .iter()
                        .zip(uv.iter())
                        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                        .collect();
                    let dv = dubu_core::cpu_matvec_f32(
                        &df2[e * q8_h * q8_dff..(e + 1) * q8_h * q8_dff],
                        &act,
                        q8_h,
                        q8_dff,
                        1,
                    );
                    for r in 0..q8_h {
                        ref_out[r] += w * dv[r];
                    }
                }
                let mad = max_abs_diff(&got_raw[t * q8_h..(t + 1) * q8_h], &ref_out);
                let (worst_r, _) = got_raw[t * q8_h..(t + 1) * q8_h]
                    .iter()
                    .zip(ref_out.iter())
                    .enumerate()
                    .max_by(|(_, (a, b)), (_, (c, d))| (*a - *b).abs().total_cmp(&(*c - *d).abs()))
                    .unwrap();
                assert!(
                    mad < 5e-2,
                    "moe_ggml_raw ({gate_dt:?}/{up_dt:?}/{down_dt:?}) mismatch at t={t}: mad={mad} worst_r={worst_r} got={} ref={} | r0=({},{}) r1=({},{}) r2=({},{})",
                    got_raw[t * q8_h + worst_r],
                    ref_out[worst_r],
                    got_raw[t * q8_h],
                    ref_out[0],
                    got_raw[t * q8_h + 1],
                    ref_out[1],
                    got_raw[t * q8_h + 2],
                    ref_out[2],
                );
            }
        }
    }

    #[test]
    fn gpu_wave1_strix_uma_kernels_parity() {
        let dev = test_device();

        // 1. Gated DeltaNet step + fused_gates parity (Wave32 vec4 / Wave64 / fallback)
        {
            let nkh = 2usize;
            let nvh = 4usize;
            let dk = 128usize;
            let dv = 64usize;
            for &batch in &[1usize, 3usize] {
                let q: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03)
                    .collect();
                let k: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.03)
                    .collect();
                let v: Vec<f32> = (0..batch * nvh * dv)
                    .map(|i| (((i * 13 + 7) % 37) as f32 - 18.0) * 0.04)
                    .collect();
                let ba: Vec<f32> = (0..batch * 2 * nvh)
                    .map(|i| (((i * 11 + 1) % 29) as f32 - 14.0) * 0.08)
                    .collect();
                let dt_bias: Vec<f32> = (0..nvh).map(|i| -0.2 + 0.1 * i as f32).collect();
                let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 * (1.0 + i as f32)).collect();
                let init_s: Vec<f32> = (0..nvh * dv * dk)
                    .map(|i| (((i * 7 + 9) % 31) as f32 - 15.0) * 0.01)
                    .collect();
                let q_scale = 1.0f32 / (dk as f32).sqrt();

                let mut cpu_s = init_s.clone();
                let mut cpu_out = vec![0.0f32; batch * nvh * dv];
                for t in 0..batch {
                    for vh in 0..nvh {
                        let kh = vh % nkh;
                        let b_raw = ba[t * 2 * nvh + vh];
                        let b_val = 1.0f32 / (1.0f32 + (-b_raw).exp());
                        let a_in = ba[t * 2 * nvh + nvh + vh] + dt_bias[vh];
                        let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                        let g_val = (sp * ssm_a[vh]).exp();

                        let q_off = (t * nkh + kh) * dk;
                        let k_off = (t * nkh + kh) * dk;
                        let v_off = (t * nvh + vh) * dv;
                        for j in 0..dv {
                            let st_off = (vh * dv + j) * dk;
                            let mut pred = 0.0f32;
                            for i in 0..dk {
                                cpu_s[st_off + i] *= g_val;
                                pred += cpu_s[st_off + i] * k[k_off + i];
                            }
                            let delta = b_val * (v[v_off + j] - pred);
                            let mut y = 0.0f32;
                            for i in 0..dk {
                                cpu_s[st_off + i] += k[k_off + i] * delta;
                                y += cpu_s[st_off + i] * q[q_off + i];
                            }
                            cpu_out[v_off + j] = y * q_scale;
                        }
                    }
                }

                if dev.profile.plane_dim == 64 || dev.profile.plane_dim == 32 {
                    let gq = dev.create_f32(&q);
                    let gk = dev.create_f32(&k);
                    let gv = dev.create_f32(&v);
                    let gba = dev.create_f32(&ba);
                    let gdt = dev.create_f32(&dt_bias);
                    let gsa = dev.create_f32(&ssm_a);
                    let gs = dev.create_f32(&init_s);
                    let gout = dev.empty_f32(batch * nvh * dv);
                    deltanet::gated_delta_rule_step_fused_gates(
                        &dev, &gq, &gk, &gv, &gba, &gdt, &gsa, &gs, &gout, batch, nkh, nvh, dk, dv,
                        q_scale,
                    );
                    let got = dev.read_f32(&gout).unwrap();
                    let got_s = dev.read_f32(&gs).unwrap();
                    let err_o = max_abs_diff(&got, &cpu_out);
                    let err_s = max_abs_diff(&got_s, &cpu_s);
                    assert!(
                        err_o < 5e-4 && err_s < 5e-4,
                        "deltanet fused_gates batch={batch} err_o={err_o} err_s={err_s}"
                    );
                }
            }
        }

        // 2. MoE topk_softmax (256 experts, top-8)
        {
            let batch = 3usize;
            let n_exp = 256usize;
            let k_used = 8usize;
            let logits: Vec<f32> = (0..batch * n_exp)
                .map(|i| (((i * 29 + 11) % 257) as f32 - 128.0) * 0.05)
                .collect();
            let g_logits = dev.create_f32(&logits);
            let g_idx = dev.empty_u32(batch * k_used);
            let g_w = dev.empty_f32(batch * k_used);
            moe::moe_topk_softmax(
                &dev, &g_logits, &g_idx, &g_w, batch, n_exp, k_used, true, 1.5,
            );
            let got_idx = dev.read_u32(&g_idx).unwrap();
            let got_w = dev.read_f32(&g_w).unwrap();
            for t in 0..batch {
                let row = &logits[t * n_exp..(t + 1) * n_exp];
                let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|v| (v - rmax).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let mut pairs: Vec<(usize, f32)> = exps
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (i, *p / sum))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                pairs.truncate(k_used);
                let wsum: f32 = pairs.iter().map(|(_, p)| *p).sum();
                for (s, (ei, ew)) in pairs.iter().enumerate() {
                    assert_eq!(got_idx[t * k_used + s], *ei as u32);
                    assert!((got_w[t * k_used + s] - (*ew / wsum * 1.5)).abs() < 1e-4);
                }
            }
        }

        // 3. Wave32/64 Short-K GEMV (cols=256 and cols=512) & grouped MoE h=2048, d_ff=512
        if dev.supports_f16 {
            let cols = 512usize;
            let rows = 96usize;
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + 5) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 13 + 7) % 53) as f32 - 26.0) * 0.03)
                .collect();
            let mut q8_rows = Vec::new();
            let mut deq_w = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let row_b = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &row_b, &mut deq_w[r * cols..(r + 1) * cols]).unwrap();
                q8_rows.extend_from_slice(&row_b);
            }
            let rep = dubu_core::repack_q8_0_bytes(&q8_rows, rows, cols, true).unwrap();
            let g_qs = dev.create_u32_from_vec_u8(rep.qs);
            let g_sc = dev.create_u32_from_vec_u8(rep.scales);
            let g_x = dev.create_f32(&x);
            let g_x_qs = dev.empty_u32(cols / 4);
            let g_x_sc = dev.empty_f32(cols / 32);
            let g_out = dev.empty_f32(rows);
            gemv::quantize_f32_to_q8_1(&dev, &g_x, &g_x_qs, &g_x_sc, 1, cols);
            gemv::gemv_q8_0_q8_1_b1(
                &dev,
                &g_qs,
                &g_sc,
                &g_x_qs,
                &g_x_sc,
                &g_out,
                rows,
                cols,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let got = dev.read_f32(&g_out).unwrap();
            let cpu_ref = dubu_core::cpu_matvec_f32(&deq_w, &x, rows, cols, 1);
            let err = max_abs_diff(&got, &cpu_ref);
            assert!(err < 1e-1, "shortk gemv cols=512 err={err}");

            // 3b. Fused hc_up_collapse_q8_1_b1
            let hc = 4usize;
            let h = 128usize;
            let up_rows = hc * h;
            let wu: Vec<f32> = (0..up_rows * cols)
                .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.015)
                .collect();
            let xn: Vec<f32> = (0..hc * h)
                .map(|i| (((i * 31 + 1) % 67) as f32 - 33.0) * 0.03)
                .collect();
            let mut u_q8 = Vec::new();
            let mut u_deq = vec![0.0f32; up_rows * cols];
            for r in 0..up_rows {
                let rb = quantize_q8_0_row(&wu[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut u_deq[r * cols..(r + 1) * cols]).unwrap();
                u_q8.extend_from_slice(&rb);
            }
            let u_rep = dubu_core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
            let gu_qs = dev.create_u32_from_vec_u8(u_rep.qs);
            let gu_sc = dev.create_u32_from_vec_u8(u_rep.scales);
            let g_xn = dev.create_f32(&xn);
            let g_cur = dev.empty_f32(h);
            let g_oqs = dev.empty_u32(h / 4);
            let g_osc = dev.empty_f32(h / 32);
            if dev.profile.plane_dim >= 32 {
                gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
                    &dev,
                    &gu_qs,
                    &gu_sc,
                    &g_x_qs,
                    &g_x_sc,
                    &g_xn,
                    Some(&g_cur),
                    Some(&g_oqs),
                    Some(&g_osc),
                    hc,
                    h,
                    cols,
                    u_rep.qs_row_stride_u32,
                    u_rep.scales_per_row_u32,
                );
                let got_cur = dev.read_f32(&g_cur).unwrap();
                let gate_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x, up_rows, cols, 1);
                let mut cur_cpu = vec![0.0f32; h];
                for d in 0..h {
                    let mut acc = 0.0f32;
                    for s in 0..hc {
                        let gl = gate_cpu[s * h + d];
                        let sig = 1.0 / (1.0 + (-gl).exp());
                        acc += xn[s * h + d] * sig;
                    }
                    cur_cpu[d] = acc / (hc as f32);
                }
                let err_cur = max_abs_diff(&got_cur, &cur_cpu);
                assert!(err_cur < 8e-2, "hc_up_collapse err={err_cur}");

                if dev.plane_size_min >= 16 {
                    let g_fw_qs = dev.empty_u32(h / 4);
                    let g_fw_sc = dev.empty_f32(h / 32);
                    gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
                        &dev,
                        &gu_qs,
                        &gu_sc,
                        &g_x_qs,
                        &g_x_sc,
                        &g_xn,
                        None,
                        Some(&g_oqs),
                        Some(&g_osc),
                        Some((&g_fw_qs, &g_fw_sc)),
                        hc,
                        h,
                        cols,
                        u_rep.qs_row_stride_u32,
                        u_rep.scales_per_row_u32,
                    );
                    let mut ref_fw = got_cur.clone();
                    dubu_core::fwht_blocks32(&mut ref_fw).unwrap();
                    let fw_qs_h = dev.read_u32(&g_fw_qs).unwrap();
                    let fw_sc_h = dev.read_f32(&g_fw_sc).unwrap();
                    let mut dec_fw = vec![0.0f32; h];
                    for b in 0..(h / 32) {
                        let d = fw_sc_h[b];
                        for i in 0..32 {
                            let w = fw_qs_h[b * 8 + i / 4];
                            let byte = ((w >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                            dec_fw[b * 32 + i] = d * (byte as f32);
                        }
                    }
                    let err_fw = max_abs_diff(&dec_fw, &ref_fw);
                    assert!(err_fw < 5e-2, "hc_up_collapse fwht_q8_1 err={err_fw}");
                    if dev.profile.plane_dim >= 32 {
                        let g_fw_sm = dev.empty_u32(h / 32);
                        gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_blocksum_b1(
                            &dev,
                            &gu_qs,
                            &gu_sc,
                            &g_x_qs,
                            &g_x_sc,
                            &g_xn,
                            None,
                            None,
                            None,
                            Some((&g_fw_qs, &g_fw_sc, Some(&g_fw_sm))),
                            hc,
                            h,
                            cols,
                            u_rep.qs_row_stride_u32,
                            u_rep.scales_per_row_u32,
                        );
                        let qs_b = dev.read_u32(&g_fw_qs).unwrap();
                        let sm_b = dev.read_u32(&g_fw_sm).unwrap();
                        for b in 0..(h / 32) {
                            let mut s = 0i32;
                            for w_idx in 0..8 {
                                let w = qs_b[b * 8 + w_idx];
                                for k in 0..4 {
                                    s += ((w >> (k * 8)) & 0xFF) as u8 as i8 as i32;
                                }
                            }
                            assert_eq!(sm_b[b] as i32, s, "hc_up_collapse blocksum blk={b}");
                        }
                    }
                }
            }
        }

        // 4. QSA GPU block selector vs CPU reference
        {
            let batch = 2usize;
            let ratio = 4usize;
            let pos_start = 17usize;
            let total_len = pos_start + batch;
            let n_pools = total_len / ratio;
            let n_top_pools = 2usize;
            let max_sel = (n_top_pools * ratio + ratio).min(total_len);
            let mut scores = vec![0.0f32; batch * n_pools];
            for t in 0..batch {
                let pos_q = pos_start + t;
                for p in 0..n_pools {
                    let blk_end = (p + 1) * ratio - 1;
                    scores[t * n_pools + p] = if blk_end <= pos_q {
                        ((p * 7 + t * 3) % 13) as f32
                    } else {
                        -1.0e30_f32
                    };
                }
            }
            let gs = dev.create_f32(&scores);
            let g_pos = dev.empty_u32(batch * max_sel);
            let g_cnt = dev.empty_u32(batch);
            indexer::qsa_select_topk_blocks(
                &dev,
                &gs,
                &g_pos,
                &g_cnt,
                batch,
                pos_start,
                n_pools,
                n_top_pools,
                ratio,
                max_sel,
            );
            let got_pos = dev.read_u32(&g_pos).unwrap();
            let got_cnt = dev.read_u32(&g_cnt).unwrap();
            let tail_start = n_pools * ratio;
            for t in 0..batch {
                let pos_q = pos_start + t;
                let mut expected = Vec::new();
                for p in indexer::select_top_k_indices(
                    &scores[t * n_pools..(t + 1) * n_pools],
                    n_top_pools,
                ) {
                    for r in 0..ratio {
                        let idx = p * ratio + r;
                        if idx <= pos_q {
                            expected.push(idx as u32);
                        }
                    }
                }
                for idx in tail_start..=pos_q {
                    expected.push(idx as u32);
                }
                expected.sort_unstable();
                expected.dedup();
                assert_eq!(got_cnt[t] as usize, expected.len());
                let mut got_row = got_pos[t * max_sel..t * max_sel + expected.len()].to_vec();
                got_row.sort_unstable();
                assert_eq!(got_row, expected);
            }
        }

        // 5. 2-stage batched argmax & single-token embedding parity
        {
            let batch = 3usize;
            let vocab = 12345usize;
            let mut logits = vec![-5.0f32; batch * vocab];
            logits[9876] = 12.5;
            logits[vocab + 123] = 7.0;
            logits[vocab + 9999] = 7.0; // tie: 123 must win
            logits[2 * vocab + 12344] = 9.25;
            let gl = dev.create_f32(&logits);
            let go = dev.empty_u32(batch * 2);
            let pv = dev.empty_f32(batch * 256);
            let pi = dev.empty_u32(batch * 256);
            sampling::argmax_f32_batch_with_scratch(&dev, &gl, &pv, &pi, &go, batch, vocab);
            let got = dev.read_u32(&go).unwrap();
            assert_eq!(&got[..3], &[9876u32, 123u32, 12344u32]);

            let h = 128usize;
            let table: Vec<f32> = (0..4 * h).map(|i| i as f32 * 0.25).collect();
            let gt = dev.create_f32(&table);
            let gemb = dev.empty_f32(h);
            embedding::embedding_f32_single(&dev, &gt, 2, &gemb, h);
            let got_emb = dev.read_f32(&gemb).unwrap();
            assert!(max_abs_diff(&got_emb, &table[2 * h..3 * h]) < 1e-6);
        }
    }

    #[test]
    fn gpu_wave2_strix_uma_kernels_parity() {
        let dev = test_device();

        // 1. FlashAttention WMMA prefill (F16/Q8_0, hd=128/256/512, SWA window, sinks) & Split-K GQA4/hd=512
        {
            for &hd in &[128usize, 256, 512] {
                let batch = 35usize;
                let n_heads = 8usize;
                let n_kv_heads = 2usize;
                let block_size = 16usize;
                let n_blocks = batch.div_ceil(block_size);
                let kv_q8 = hd == 256;
                let window_size = if hd == 256 { 17usize } else { 0usize };
                let use_sinks = hd == 128;

                let q_all: Vec<f32> = (0..batch * n_heads * hd)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                    .collect();
                let k_all: Vec<f32> = (0..batch * n_kv_heads * hd)
                    .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                    .collect();
                let v_all: Vec<f32> = (0..batch * n_kv_heads * hd)
                    .map(|i| ((i as f32) * 0.019).sin() * 0.4)
                    .collect();
                let sinks: Vec<f32> = (0..n_heads).map(|h| -0.5 + (h as f32) * 0.25).collect();

                let row_stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
                let row_words = row_stride_u32;
                let total_words = n_blocks * block_size * n_kv_heads * row_words;
                let gq = dev.create_f32(&q_all);
                let gk = dev.create_f32(&k_all);
                let gv = dev.create_f32(&v_all);
                let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
                let kc = dev.empty_u32(total_words);
                let vc = dev.empty_u32(total_words);
                let qs_dummy = dev.create_f32(&vec![1.0f32; hd]);
                rope::fused_rope_kv_write_ex(
                    &dev,
                    &gq,
                    &gk,
                    &gv,
                    None,
                    None,
                    &gbt,
                    &kc,
                    &vc,
                    0,
                    batch,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    1e-5,
                    kv_q8,
                    rope::RopeConfig {
                        rot_dim: 0,
                        rope_offset: 0,
                        theta: 10000.0,
                        neox: true,
                        inverse: false,
                        custom_freqs: None,
                        v_rms_norm: false,
                        tie_k_v: false,
                        write_kv: true,
                    },
                );
                let _ = &qs_dummy;
                let gsinks = dev.create_f32(&sinks);
                let gout = dev.empty_f32(batch * n_heads * hd);
                let split_buf = dev.empty_f32(8 * n_heads * (hd + 2));
                let scale = 1.0f32 / (hd as f32).sqrt();
                attention::flash_attention_ex_with_split(
                    &dev,
                    &gq,
                    &gbt,
                    &kc,
                    &vc,
                    &gout,
                    Some(&split_buf),
                    0,
                    batch,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    kv_q8,
                    attention::AttnConfig {
                        scale,
                        window_size,
                        sinks: if use_sinks { Some(&gsinks) } else { None },
                    },
                );
                let gpu_out = dev.read_f32(&gout).unwrap();

                let gqa = n_heads / n_kv_heads;
                let mut cpu_out = vec![0.0f32; batch * n_heads * hd];
                for t in 0..batch {
                    let lo = if window_size > 0 && t + 1 > window_size {
                        t + 1 - window_size
                    } else {
                        0
                    };
                    for h in 0..n_heads {
                        let kvh = h / gqa;
                        let q_t = &q_all[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                        let mut scores = Vec::with_capacity(t + 1 - lo);
                        let mut mx = if use_sinks {
                            sinks[h]
                        } else {
                            f32::NEG_INFINITY
                        };
                        for tk in lo..=t {
                            let kt = &k_all
                                [(tk * n_kv_heads + kvh) * hd..(tk * n_kv_heads + kvh + 1) * hd];
                            let sc =
                                q_t.iter().zip(kt.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                            mx = mx.max(sc);
                            scores.push(sc);
                        }
                        let mut denom = if use_sinks {
                            (sinks[h] - mx).exp()
                        } else {
                            0.0f32
                        };
                        let exps: Vec<f32> = scores
                            .iter()
                            .map(|s| {
                                let e = (s - mx).exp();
                                denom += e;
                                e
                            })
                            .collect();
                        for d in 0..hd {
                            let mut acc = 0.0f32;
                            for (i, &e) in exps.iter().enumerate() {
                                let tk = lo + i;
                                acc += (e / denom) * v_all[(tk * n_kv_heads + kvh) * hd + d];
                            }
                            cpu_out[(t * n_heads + h) * hd + d] = acc;
                        }
                    }
                }
                let diff = max_abs_diff(&gpu_out, &cpu_out);
                let tol = if kv_q8 { 2.5e-2 } else { 1e-2 };
                assert!(diff < tol, "flash_attn prefill wmma hd={hd} diff={diff}");
            }

            // Decode Split-K GQA4 (hd=128) & Pair (hd=512)
            for &(n_heads, n_kv_heads, hd) in
                &[(16usize, 4usize, 128usize), (4usize, 2usize, 512usize)]
            {
                let kv_len = 280usize;
                let block_size = 16usize;
                let n_blocks = kv_len.div_ceil(block_size);
                let row_stride_u32 = hd / 2;
                let k_all: Vec<f32> = (0..kv_len * n_kv_heads * hd)
                    .map(|i| ((i as f32) * 0.013).sin() * 0.45)
                    .collect();
                let v_all: Vec<f32> = (0..kv_len * n_kv_heads * hd)
                    .map(|i| ((i as f32) * 0.017).cos() * 0.45)
                    .collect();
                let q_last: Vec<f32> = (0..n_heads * hd)
                    .map(|i| ((i as f32) * 0.029).sin() * 0.5)
                    .collect();
                let gk = dev.create_f32(&k_all);
                let gv = dev.create_f32(&v_all);
                let gq_all = dev.create_f32(&vec![0.0f32; kv_len * n_heads * hd]);
                let gbt = dev.create_u32(&(0..n_blocks as u32).collect::<Vec<_>>());
                let kc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
                let vc = dev.empty_u32(n_blocks * block_size * n_kv_heads * row_stride_u32);
                rope::fused_rope_kv_write_ex(
                    &dev,
                    &gq_all,
                    &gk,
                    &gv,
                    None,
                    None,
                    &gbt,
                    &kc,
                    &vc,
                    0,
                    kv_len,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    1e-5,
                    false,
                    rope::RopeConfig::standard(0, 10000.0, true),
                );
                let gq = dev.create_f32(&q_last);
                let gout = dev.empty_f32(n_heads * hd);
                let split_buf = dev.empty_f32(16 * n_heads * (hd + 2));
                let scale = 1.0f32 / (hd as f32).sqrt();
                attention::flash_attention_ex_with_split(
                    &dev,
                    &gq,
                    &gbt,
                    &kc,
                    &vc,
                    &gout,
                    Some(&split_buf),
                    kv_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    false,
                    attention::AttnConfig {
                        scale,
                        window_size: 0,
                        sinks: None,
                    },
                );
                let gpu_out = dev.read_f32(&gout).unwrap();
                let gqa = n_heads / n_kv_heads;
                let mut cpu_out = vec![0.0f32; n_heads * hd];
                for h in 0..n_heads {
                    let kvh = h / gqa;
                    let qh = &q_last[h * hd..(h + 1) * hd];
                    let mut scores = Vec::with_capacity(kv_len);
                    let mut mx = f32::NEG_INFINITY;
                    for tk in 0..kv_len {
                        let kt =
                            &k_all[(tk * n_kv_heads + kvh) * hd..(tk * n_kv_heads + kvh + 1) * hd];
                        let sc = qh.iter().zip(kt.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let sum: f32 = exps.iter().sum();
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (tk, &e) in exps.iter().enumerate() {
                            acc += (e / sum) * v_all[(tk * n_kv_heads + kvh) * hd + d];
                        }
                        cpu_out[h * hd + d] = acc;
                    }
                }
                let diff = max_abs_diff(&gpu_out, &cpu_out);
                assert!(diff < 5e-3, "split-K decode hd={hd} diff={diff}");
            }
        }

        // 2. General KV_Q4_H (hd=256/512, window_size, sinks, split-K) + fused_rope_fwht_kv_q4h_write_ex
        {
            for &hd in &[128usize, 256, 512] {
                let n_heads = 4usize;
                let n_kv_heads = 2usize;
                let block_size = 16usize;
                let kv_len = 160usize;
                let window_size = if hd == 256 { 48usize } else { 0usize };
                let use_sinks = hd == 512;
                let n_blocks = kv_len.div_ceil(block_size);
                let n_sub = hd / 32;
                let row_stride_u32 = n_sub.div_ceil(4) + n_sub * 4;

                let q_vec: Vec<f32> = (0..n_heads * hd)
                    .map(|i| ((i as f32) * 0.05).sin() * 0.5)
                    .collect();
                let mut q_rot = q_vec.clone();
                dubu_core::fwht_blocks32(&mut q_rot).unwrap();
                let sinks: Vec<f32> = (0..n_heads).map(|h| -0.4 + 0.2 * (h as f32)).collect();

                let mut k_raw =
                    Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
                let mut v_raw =
                    Vec::with_capacity(n_blocks * block_size * n_kv_heads * row_stride_u32);
                let mut k_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
                let mut v_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
                for pos in 0..(n_blocks * block_size) {
                    for kh in 0..n_kv_heads {
                        let kf: Vec<f32> = (0..hd)
                            .map(|d| (((pos * 13 + kh * 7 + d) as f32) * 0.04).sin() * 0.6)
                            .collect();
                        let vf: Vec<f32> = (0..hd)
                            .map(|d| (((pos * 17 + kh * 11 + d) as f32) * 0.03).cos() * 0.6)
                            .collect();
                        let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                        let vq = dubu_core::quantize_kv_q4_h_row(&vf).unwrap();
                        k_raw.extend_from_slice(&kq);
                        v_raw.extend_from_slice(&vq);
                        if pos < kv_len {
                            let base = (pos * n_kv_heads + kh) * hd;
                            dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                                .unwrap();
                            dubu_core::dequantize_kv_q4_h_row(&vq, &mut v_rec[base..base + hd])
                                .unwrap();
                        }
                    }
                }

                let bt: Vec<u32> = (0..n_blocks as u32).collect();
                let g_qr = dev.create_f32(&q_rot);
                let g_bt = dev.create_u32(&bt);
                let g_kc = dev.create_u32(&k_raw);
                let g_vc = dev.create_u32(&v_raw);
                let g_sinks = dev.create_f32(&sinks);
                let g_or = dev.empty_f32(n_heads * hd);
                let g_pout = dev.empty_f32(16 * n_heads * hd);
                let g_pml = dev.empty_f32(16 * n_heads * 2);
                let g_o = dev.empty_f32(n_heads * hd);
                let scale = 1.0f32 / (hd as f32).sqrt();
                uma_quant_kernels::flash_attention_kv_q4h_ex(
                    &dev,
                    &g_qr,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_or,
                    Some(&g_pout),
                    Some(&g_pml),
                    1,
                    kv_len - 1,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    row_stride_u32,
                    scale,
                    window_size,
                    if use_sinks { Some(&g_sinks) } else { None },
                );
                uma_quant_kernels::fwht_rows_block32(&dev, &g_or, &g_o, n_heads * hd);
                let gpu_out = dev.read_f32(&g_o).unwrap();

                let mut cpu_out = vec![0.0f32; n_heads * hd];
                let lo = if window_size > 0 && kv_len > window_size {
                    kv_len - window_size
                } else {
                    0
                };
                for h in 0..n_heads {
                    let kh = h / (n_heads / n_kv_heads);
                    let mut scores = Vec::new();
                    let mut mx = if use_sinks {
                        sinks[h]
                    } else {
                        f32::NEG_INFINITY
                    };
                    for pos in lo..kv_len {
                        let kb = (pos * n_kv_heads + kh) * hd;
                        let dot: f32 = (0..hd).map(|d| q_vec[h * hd + d] * k_rec[kb + d]).sum();
                        let sc = dot * scale;
                        mx = mx.max(sc);
                        scores.push(sc);
                    }
                    let mut sum_e = if use_sinks {
                        (sinks[h] - mx).exp()
                    } else {
                        0.0f32
                    };
                    let exps: Vec<f32> = scores
                        .iter()
                        .map(|s| {
                            let e = (s - mx).exp();
                            sum_e += e;
                            e
                        })
                        .collect();
                    for d in 0..hd {
                        let mut acc = 0.0f32;
                        for (i, &e) in exps.iter().enumerate() {
                            let vb = ((lo + i) * n_kv_heads + kh) * hd;
                            acc += (e / sum_e) * v_rec[vb + d];
                        }
                        cpu_out[h * hd + d] = acc;
                    }
                }
                let diff = max_abs_diff(&gpu_out, &cpu_out);
                assert!(diff < 2e-3, "KV_Q4_H ex hd={hd} diff={diff}");
            }

            // fused_rope_fwht_kv_q4h_write_ex parity vs F16 + FWHT (tie_k_v + v_rms_norm, hd=512)
            let batch = 2usize;
            let n_heads = 4usize;
            let n_kv_heads = 2usize;
            let hd = 512usize;
            let bs = 16usize;
            let stride_q4h = KvDType_Q4H_words(hd);
            let q: Vec<f32> = (0..batch * n_heads * hd)
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();
            let k: Vec<f32> = (0..batch * n_kv_heads * hd)
                .map(|i| ((i as f32) * 0.02).cos())
                .collect();
            let qnw = vec![1.1f32; hd];
            let knw = vec![0.9f32; hd];
            let bt = dev.create_u32(&[0u32]);
            let kc_f16 = dev.empty_u32(bs * n_kv_heads * (hd / 2));
            let vc_f16 = dev.empty_u32(bs * n_kv_heads * (hd / 2));
            let kc_q4h = dev.empty_u32(bs * n_kv_heads * stride_q4h);
            let vc_q4h = dev.empty_u32(bs * n_kv_heads * stride_q4h);
            let gq1 = dev.create_f32(&q);
            let gq2 = dev.create_f32(&q);
            let gk1 = dev.create_f32(&k);
            let gk2 = dev.create_f32(&k);
            let gqn = dev.create_f32(&qnw);
            let gkn = dev.create_f32(&knw);
            let rcfg = rope::RopeConfig {
                rot_dim: hd,
                rope_offset: 0,
                theta: 1_000_000.0,
                neox: true,
                inverse: false,
                custom_freqs: None,
                v_rms_norm: true,
                tie_k_v: true,
                write_kv: true,
            };
            rope::fused_rope_kv_write_ex(
                &dev,
                &gq1,
                &gk1,
                &gk1,
                Some(&gqn),
                Some(&gkn),
                &bt,
                &kc_f16,
                &vc_f16,
                1,
                batch,
                n_heads,
                n_kv_heads,
                hd,
                bs,
                hd / 2,
                1e-6,
                false,
                rcfg,
            );
            rope::fused_rope_fwht_kv_q4h_write_ex(
                &dev,
                &gq2,
                &gk2,
                &gk2,
                Some(&gqn),
                Some(&gkn),
                &bt,
                &kc_q4h,
                &vc_q4h,
                1,
                batch,
                n_heads,
                n_kv_heads,
                hd,
                bs,
                stride_q4h,
                1e-6,
                rcfg,
            );
            let mut q1_rot = dev.read_f32(&gq1).unwrap();
            dubu_core::fwht_blocks32(&mut q1_rot).unwrap();
            let q2_rot = dev.read_f32(&gq2).unwrap();
            assert!(max_abs_diff(&q1_rot, &q2_rot) < 1e-4);
        }

        // 3. WMMA prefill GEMMs: Q4_0 SoA, Q4_K SoA, UQ4_BF (batch=35)
        {
            let batch = 35usize;
            let rows = 133usize;
            let cols = 256usize;
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.6)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);

            // Q4_K
            let mut raw_q4k = Vec::new();
            for r in 0..rows {
                raw_q4k
                    .extend_from_slice(&quantize_q4_k_row(&w[r * cols..(r + 1) * cols]).unwrap());
            }
            let mut deq_q4k = vec![0.0f32; rows * cols];
            let rb_k = DType::Q4_K.row_bytes(cols).unwrap();
            for r in 0..rows {
                dequantize_row(
                    DType::Q4_K,
                    &raw_q4k[r * rb_k..(r + 1) * rb_k],
                    &mut deq_q4k[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            let cpu_q4k = dubu_core::cpu_matvec_f32(&deq_q4k, &x, rows, cols, batch);
            let rep_k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
            let gqk = dev.create_u32(&rep_k.qs);
            let gsmk = dev.create_u32(&rep_k.scales_mins);
            gemm::gemm_q4k_soa(&dev, &gqk, &gsmk, &gx, &gout, batch, rows, cols);
            let gpu_q4k = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_q4k, &cpu_q4k) < 5e-2,
                "gemm_q4k_wmma diff={}",
                max_abs_diff(&gpu_q4k, &cpu_q4k)
            );

            // Q4_0
            let mut raw_q4 = Vec::new();
            for r in 0..rows {
                raw_q4.extend_from_slice(&quantize_q4_0_row(&w[r * cols..(r + 1) * cols]).unwrap());
            }
            let mut deq_q4 = vec![0.0f32; rows * cols];
            let rb4 = DType::Q4_0.row_bytes(cols).unwrap();
            for r in 0..rows {
                dequantize_row(
                    DType::Q4_0,
                    &raw_q4[r * rb4..(r + 1) * rb4],
                    &mut deq_q4[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            let cpu_q4 = dubu_core::cpu_matvec_f32(&deq_q4, &x, rows, cols, batch);
            let rep4 = repack_q4_0(&raw_q4, rows, cols).unwrap();
            let gq4 = dev.create_u32(&rep4.qs);
            let gsc4 = dev.create_u32(&rep4.scales);
            gemm::gemm_q4_0_soa(
                &dev,
                &gq4,
                &gsc4,
                &gx,
                &gout,
                batch,
                rows,
                cols,
                rep4.scales_per_row_u32,
            );
            let gpu_q4 = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_q4, &cpu_q4) < 5e-2,
                "gemm_q4_0_wmma diff={}",
                max_abs_diff(&gpu_q4, &cpu_q4)
            );

            // UQ4_BF
            let qbf = dubu_core::quantize_uq4_bf(&w, rows, cols).unwrap();
            let mut deq_bf = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uq4_bf_row(&qbf, r, &mut deq_bf[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let cpu_bf = dubu_core::cpu_matvec_f32(&deq_bf, &x, rows, cols, batch);
            let gqbf = dev.create_u32(&qbf.qs);
            let gsmbf = dev.create_u32(&qbf.scales_mins);
            uma_quant_kernels::gemm_uq4_bf(&dev, &gqbf, &gsmbf, &gx, &gout, batch, rows, cols);
            let gpu_bf = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu_bf, &cpu_bf) < 5e-2,
                "gemm_uq4_bf_wmma diff={}",
                max_abs_diff(&gpu_bf, &cpu_bf)
            );
        }

        // 4. Register-only U_PROG24 verify batch = 2, 3, 4 parity
        {
            let rows = 64usize;
            let cols = 256usize;
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| ((i as f32) * 0.021).sin() * 0.4)
                .collect();
            let up = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(
                    &up,
                    r,
                    &mut rec[r * cols..(r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            let g_hi = dev.create_u32(&up.plane_hi);
            let g_lo = dev.create_u32(&up.plane_lo);
            let g_sc = dev.create_u32(&up.scales);
            for &b in &[2usize, 3, 4] {
                let xb: Vec<f32> = (0..b * cols).map(|i| ((i as f32) * 0.037).cos()).collect();
                let mut xb_rot = xb.clone();
                dubu_core::fwht_blocks32(&mut xb_rot).unwrap();
                let cpu_out = dubu_core::cpu_matvec_f32(&rec, &xb, rows, cols, b);
                let g_xb = dev.create_f32(&xb_rot);
                let g_out = dev.empty_f32(b * rows);
                uma_quant_kernels::gemv_uprog24_verify(
                    &dev, &g_hi, &g_lo, &g_sc, &g_xb, &g_out, rows, cols, b,
                );
                let gpu_out = dev.read_f32(&g_out).unwrap();
                assert!(max_abs_diff(&gpu_out, &cpu_out) < 1e-3);
            }
        }

        // 5. Chunked WY-Transform GDN prefill parity (batch = 67, non-multiple of 32, d_k = 128)
        if dev.profile.plane_dim == 32 && dev.profile.max_shared_mem_bytes >= 48 * 1024 {
            for &dv in &[16usize, 32usize] {
                let batch = 67usize;
                let nkh = 2usize;
                let nvh = 4usize;
                let dk = 128usize;
                let q_scale = 1.0f32 / (dk as f32).sqrt();
                let q: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.25)
                    .collect();
                let k: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.023).cos() * 0.12)
                    .collect();
                let v: Vec<f32> = (0..batch * nvh * dv)
                    .map(|i| ((i as f32) * 0.019).sin() * 0.5)
                    .collect();
                let ba: Vec<f32> = (0..batch * 2 * nvh)
                    .map(|i| ((i as f32) * 0.11).cos() * 0.6)
                    .collect();
                let dt_bias: Vec<f32> = (0..nvh).map(|i| -0.5 + (i as f32) * 0.2).collect();
                let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.15 - (i as f32) * 0.05).collect();
                let state_init: Vec<f32> = (0..nvh * dv * dk)
                    .map(|i| ((i as f32) * 0.007).sin() * 0.05)
                    .collect();

                let gq = dev.create_f32(&q);
                let gk = dev.create_f32(&k);
                let gv = dev.create_f32(&v);
                let gba = dev.create_f32(&ba);
                let gdt = dev.create_f32(&dt_bias);
                let ga = dev.create_f32(&ssm_a);

                let gs_ref = dev.create_f32(&state_init);
                let go_ref = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_step_fused_gates(
                    &dev, &gq, &gk, &gv, &gba, &gdt, &ga, &gs_ref, &go_ref, batch, nkh, nvh, dk,
                    dv, q_scale,
                );
                let ref_out = dev.read_f32(&go_ref).unwrap();
                let ref_state = dev.read_f32(&gs_ref).unwrap();

                let gwy_w = dev.empty_f32((batch * nvh * dk).next_multiple_of(4));
                let gwy_u = dev.empty_f32(batch * nvh * dv);
                let gwy_g = dev.empty_f32(batch * nvh);
                let gwy_m = dev.empty_f32(batch.div_ceil(32) * nvh * 1024);
                let gs_wy = dev.create_f32(&state_init);
                let go_wy = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates(
                    &dev, &gq, &gk, &gv, &gba, &gdt, &ga, &gwy_w, &gwy_u, &gwy_g, &gwy_m, &gs_wy,
                    &go_wy, batch, nkh, nvh, dk, dv, q_scale,
                );
                let wy_out = dev.read_f32(&go_wy).unwrap();
                let wy_state = dev.read_f32(&gs_wy).unwrap();
                let out_diff = max_abs_diff(&wy_out, &ref_out);
                let st_diff = max_abs_diff(&wy_state, &ref_state);
                let tol = if dv % 32 == 0 && dev.supports_cmma_f16_f32 {
                    5e-3
                } else {
                    1e-3
                };
                assert!(out_diff < tol, "chunked_wy dv={dv} out_diff={out_diff}");
                assert!(st_diff < tol, "chunked_wy dv={dv} state_diff={st_diff}");

                // Strided `beta_alpha` (`ba_offset > 0`, `ba_stride > 2 * nvh`) parity check.
                let ba_off = 5usize;
                let ba_str = ba_off + 2 * nvh + 7usize;
                let mut ba_strided = vec![0.0f32; batch * ba_str];
                for t in 0..batch {
                    for i in 0..2 * nvh {
                        ba_strided[t * ba_str + ba_off + i] = ba[t * 2 * nvh + i];
                    }
                }
                let gba_str = dev.create_f32(&ba_strided);
                let gs_str = dev.create_f32(&state_init);
                let go_str = dev.empty_f32(batch * nvh * dv);
                deltanet::gated_delta_rule_prefill_chunked_wy_fused_gates_strided(
                    &dev, &gq, &gk, &gv, &gba_str, &gdt, &ga, &gwy_w, &gwy_u, &gwy_g, &gwy_m,
                    &gs_str, &go_str, batch, nkh, nvh, dk, dv, q_scale, ba_off, ba_str,
                );
                let str_out = dev.read_f32(&go_str).unwrap();
                let str_state = dev.read_f32(&gs_str).unwrap();
                let str_out_diff = max_abs_diff(&str_out, &wy_out);
                let str_st_diff = max_abs_diff(&str_state, &wy_state);
                assert!(
                    str_out_diff < 1e-6,
                    "chunked_wy strided dv={dv} out_diff={str_out_diff}"
                );
                assert!(
                    str_st_diff < 1e-6,
                    "chunked_wy strided dv={dv} state_diff={str_st_diff}"
                );
            }
        }
    }

    #[allow(non_snake_case)]
    const fn KvDType_Q4H_words(hd: usize) -> usize {
        let nb = hd.div_ceil(32);
        nb.div_ceil(4) + nb * 4
    }

    #[test]
    fn gpu_wave3_q5k_q6k_soa_parity() {
        let dev = test_device();
        let rows = 64usize;
        let cols = 512usize;
        let sb_count = rows * (cols / 256);

        let mut raw_q5k = Vec::with_capacity(sb_count * 176);
        for sb in 0..sb_count {
            raw_q5k
                .extend_from_slice(&f32_to_f16_bits(0.008 + (sb % 7) as f32 * 0.001).to_le_bytes());
            raw_q5k
                .extend_from_slice(&f32_to_f16_bits(0.005 + (sb % 5) as f32 * 0.001).to_le_bytes());
            for i in 0..12 {
                raw_q5k.push(((sb * 7 + i * 13) % 251) as u8);
            }
            for i in 0..32 {
                raw_q5k.push(((sb * 17 + i * 29) & 0xFF) as u8);
            }
            for i in 0..128 {
                raw_q5k.push(((sb * 31 + i * 11) & 0xFF) as u8);
            }
        }
        let rep5 = repack_q5_k(&raw_q5k, rows, cols).unwrap();
        let mut deq5 = vec![0.0f32; rows * cols];
        let mut dir5 = vec![0.0f32; rows * cols];
        let rb5 = DType::Q5_K.row_bytes(cols).unwrap();
        for r in 0..rows {
            dequantize_repacked_q5_k_row(&rep5, r, &mut deq5[r * cols..(r + 1) * cols]).unwrap();
            dequantize_q5_k_row(
                &raw_q5k[r * rb5..(r + 1) * rb5],
                &mut dir5[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        for (&a, &b) in deq5.iter().zip(dir5.iter()) {
            assert!((a - b).abs() <= 2e-3 * b.abs() + 2e-3);
        }

        let g_q5_qs = dev.create_u32(&rep5.qs);
        let g_q5_qh = dev.create_u32(&rep5.qh);
        let g_q5_sm = dev.create_u32(&rep5.scales_mins);
        for &batch in &[1usize, 4usize, 8usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.023).sin() * 0.6)
                .collect();
            let cpu = dubu_core::cpu_matvec_f32(&deq5, &x, rows, cols, batch);
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            if batch <= 4 {
                gemv::gemv_q5k_soa(
                    &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &gx, &gout, rows, cols, batch,
                );
            } else {
                gemm::gemm_q5k_soa(
                    &dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, &gx, &gout, batch, rows, cols,
                );
            }
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 5e-3,
                "q5k batch={batch} diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }
        let emb5_out = dev.empty_f32(cols);
        embedding::embedding_q5k_soa_single(&dev, &g_q5_qs, &g_q5_qh, &g_q5_sm, 7, &emb5_out, cols);
        let emb5 = dev.read_f32(&emb5_out).unwrap();
        assert!(max_abs_diff(&emb5, &deq5[7 * cols..8 * cols]) < 1e-4);

        let mut raw_q6k = Vec::with_capacity(sb_count * 210);
        for sb in 0..sb_count {
            for i in 0..128 {
                raw_q6k.push(((sb * 19 + i * 37) & 0xFF) as u8);
            }
            for i in 0..64 {
                raw_q6k.push(((sb * 23 + i * 41) & 0xFF) as u8);
            }
            for i in 0..16 {
                raw_q6k.push(((((sb * 5 + i * 3) % 63) as i8) - 31) as u8);
            }
            raw_q6k
                .extend_from_slice(&f32_to_f16_bits(0.012 + (sb % 5) as f32 * 0.002).to_le_bytes());
        }
        let rep6 = repack_q6_k(&raw_q6k, rows, cols).unwrap();
        let mut deq6 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            dequantize_repacked_q6_k_row(&rep6, r, &mut deq6[r * cols..(r + 1) * cols]).unwrap();
        }
        let g_q6_ql = dev.create_u32(&rep6.ql);
        let g_q6_qh = dev.create_u32(&rep6.qh);
        let g_q6_sc = dev.create_u32(&rep6.scales);
        for &batch in &[1usize, 4usize, 8usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| ((i as f32) * 0.019).cos() * 0.5)
                .collect();
            let cpu = dubu_core::cpu_matvec_f32(&deq6, &x, rows, cols, batch);
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(batch * rows);
            if batch <= 4 {
                gemv::gemv_q6k_soa(
                    &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &gout, rows, cols, batch,
                );
            } else {
                gemm::gemm_q6k_soa(
                    &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &gout, batch, rows, cols,
                );
            }
            let gpu = dev.read_f32(&gout).unwrap();
            assert!(
                max_abs_diff(&gpu, &cpu) < 5e-3,
                "q6k batch={batch} diff={}",
                max_abs_diff(&gpu, &cpu)
            );
        }
        let emb6_out = dev.empty_f32(cols);
        embedding::embedding_q6k_soa_single(&dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, 5, &emb6_out, cols);
        let emb6 = dev.read_f32(&emb6_out).unwrap();
        assert!(max_abs_diff(&emb6, &deq6[5 * cols..6 * cols]) < 1e-4);
    }

    #[test]
    fn msa_wave32_and_two_stage_topk_match_cpu_ref() {
        let dev = test_device();
        let n_blocks = 1024usize; // exercises n_blocks > 512 2-stage top-K
        let nkv = 2usize;
        let batch = 2usize;
        let k_sel = 16usize;
        let scores: Vec<f32> = (0..batch * nkv * n_blocks)
            .map(|i| ((i as f32) * 0.137).sin() * 4.0 + ((i % 97) as f32) * 0.02)
            .collect();
        let mut cpu_sel = Vec::with_capacity(batch * nkv * k_sel);
        for b in 0..batch {
            for kh in 0..nkv {
                let row = &scores[(b * nkv + kh) * n_blocks..(b * nkv + kh + 1) * n_blocks];
                let top = indexer::select_top_k_indices(row, k_sel);
                cpu_sel.push(top);
            }
        }
        let g_scores = dev.create_f32(&scores);
        let g_sel = dev.empty_u32(batch * nkv * k_sel);
        indexer::msa_topk_blocks_gpu(&dev, &g_scores, &g_sel, batch, nkv, n_blocks, k_sel);
        let gpu_sel = dev.read_u32(&g_sel).unwrap();
        for (i, expected) in cpu_sel.iter().enumerate() {
            let mut got: Vec<usize> = gpu_sel[i * k_sel..(i + 1) * k_sel]
                .iter()
                .map(|&v| v as usize)
                .collect();
            got.sort_unstable();
            assert_eq!(got, *expected, "2-stage MSA top-K mismatch at head {i}");
        }

        // Also test msa_score_blocks + msa_expand_topk_blocks_to_pos vs CPU
        let bs = 8usize;
        let dim = 64usize;
        let pos_start = 96usize;
        let n_blk_s = 16usize;
        let tot_k = pos_start + batch;
        let iq: Vec<f32> = (0..batch * nkv * dim)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();
        let ik: Vec<f32> = (0..tot_k * dim).map(|i| (i as f32 * 0.03).sin()).collect();
        let g_iq = dev.create_f32(&iq);
        let g_ik = dev.create_f32(&ik);
        let g_sc = dev.empty_f32(batch * nkv * n_blk_s);
        indexer::msa_score_blocks(
            &dev, &g_iq, &g_ik, &g_sc, batch, pos_start, nkv, dim, bs, n_blk_s, 1,
        );
        let gpu_sc = dev.read_f32(&g_sc).unwrap();
        for t in 0..batch {
            let pos_q = pos_start + t;
            let q_blk = pos_q / bs;
            for kh in 0..nkv {
                for b in 0..n_blk_s {
                    let got = gpu_sc[(t * nkv + kh) * n_blk_s + b];
                    if b * bs > pos_q {
                        assert!(got < -1e20);
                    } else if q_blk - b < 1 {
                        assert!(got > 1e20);
                    } else {
                        let p0 = b * bs;
                        let p1 = (p0 + bs).min(pos_q + 1);
                        let mut mx = f32::NEG_INFINITY;
                        for p in p0..p1 {
                            let dot: f32 = (0..dim)
                                .map(|d| iq[(t * nkv + kh) * dim + d] * ik[p * dim + d])
                                .sum();
                            mx = mx.max(dot);
                        }
                        assert!(
                            (got - mx).abs() < 1e-4,
                            "score diff t={t} kh={kh} b={b}: {got} vs {mx}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn sparse_flash_attention_kv_q4h_gqa16_matches_dense_ref() {
        let dev = test_device();
        let nh = 32usize;
        let nkv = 2usize; // gqa = 16
        let hd = 128usize;
        let rot_dim = 64usize;
        let seq_len = 8usize;
        let msa_bs = 4usize;
        let n_msa_blk = seq_len / msa_bs;
        let k_sel = 2usize;
        let kv_bs = 4usize;
        let row_stride_u32 = 17usize; // 128/32=4 subblocks -> 1 scale word + 16 q words

        let q_in: Vec<f32> = (0..seq_len * nh * hd)
            .map(|i| ((i as f32) * 0.041).sin() * 0.5)
            .collect();
        let k_in: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.073).cos() * 0.5)
            .collect();
        let v_in: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.097).sin() * 0.4)
            .collect();
        let qn_w = vec![1.05f32; hd];
        let kn_w = vec![0.95f32; hd];
        let bt: Vec<u32> = vec![0, 1];

        let g_qi = dev.create_f32(&q_in);
        let g_ki = dev.create_f32(&k_in);
        let g_vi = dev.create_f32(&v_in);
        let g_qnw = dev.create_f32(&qn_w);
        let g_knw = dev.create_f32(&kn_w);
        let g_qo_rot = dev.empty_f32(seq_len * nh * hd);
        let g_bt = dev.create_u32(&bt);
        let g_kc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);
        let g_vc = dev.empty_u32(bt.len() * kv_bs * nkv * row_stride_u32);
        rope::fused_rope_fwht_kv_q4h_write(
            &dev,
            &g_qi,
            &g_ki,
            &g_vi,
            Some(&g_qnw),
            Some(&g_knw),
            &g_qo_rot,
            &g_bt,
            &g_kc,
            &g_vc,
            0,
            seq_len,
            nh,
            nkv,
            hd,
            rot_dim,
            kv_bs,
            row_stride_u32,
            10_000.0,
            1e-6,
            true,
        );
        // Select all blocks so sparse GQA-16 output equals dense KV_Q4_H attention output
        let mut sel = Vec::with_capacity(seq_len * nkv * k_sel);
        for _t in 0..seq_len * nkv {
            for b in 0..n_msa_blk {
                sel.push(b as u32);
            }
        }
        let g_sel = dev.create_u32(&sel);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let splits = 2usize;
        let g_pout = dev.empty_f32(seq_len * nh * splits * hd);
        let g_pml = dev.empty_f32(seq_len * nh * splits * 2);
        let g_aout_sparse = dev.empty_f32(seq_len * nh * hd);
        uma_quant_kernels::sparse_flash_attention_kv_q4h_split(
            &dev,
            &g_qo_rot,
            &g_sel,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_pout,
            &g_pml,
            &g_aout_sparse,
            seq_len,
            0,
            nh,
            nkv,
            hd,
            kv_bs,
            msa_bs,
            k_sel,
            row_stride_u32,
            scale,
            splits,
        );
        let g_aout_dense = dev.empty_f32(seq_len * nh * hd);
        uma_quant_kernels::flash_attention_kv_q4h_split(
            &dev,
            &g_qo_rot,
            &g_bt,
            &g_kc,
            &g_vc,
            &g_pout,
            &g_pml,
            &g_aout_dense,
            seq_len,
            0,
            nh,
            nkv,
            hd,
            kv_bs,
            row_stride_u32,
            scale,
            splits,
        );
        let sp = dev.read_f32(&g_aout_sparse).unwrap();
        let dn = dev.read_f32(&g_aout_dense).unwrap();
        assert!(
            max_abs_diff(&sp, &dn) < 1e-4,
            "sparse GQA16 diff={}",
            max_abs_diff(&sp, &dn)
        );
    }

    #[test]
    fn embedding_q8_0_soa_sharded_parity() {
        let dev = test_device();
        let hidden = 64usize;
        let local_vocab = 16usize;
        let vocab_offset = 10usize;
        let nb = hidden / 32;
        let mut raw_q8 = Vec::with_capacity(local_vocab * nb * 34);
        for row in 0..local_vocab {
            for b in 0..nb {
                let d = 0.02 + ((row * nb + b) % 7) as f32 * 0.005;
                raw_q8.extend_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for i in 0..32usize {
                    let q = (((row * 13 + b * 17 + i * 7) % 127) as i8) - 63;
                    raw_q8.push(q as u8);
                }
            }
        }
        let rep = dubu_core::repack_q8_0(&raw_q8, local_vocab, hidden).unwrap();
        let mut cpu_rows = vec![0.0f32; local_vocab * hidden];
        let rb = DType::Q8_0.row_bytes(hidden).unwrap();
        for r in 0..local_vocab {
            dubu_core::dequantize_q8_0_row(
                &raw_q8[r * rb..(r + 1) * rb],
                &mut cpu_rows[r * hidden..(r + 1) * hidden],
            )
            .unwrap();
        }
        let g_qs = dev.create_u32(&rep.qs);
        let g_sc = dev.create_u32(&rep.scales);

        // batch=1 in-shard and out-of-shard
        let g_out1 = dev.empty_f32(hidden);
        embedding::embedding_q8_0_soa_sharded_single(
            &dev,
            &g_qs,
            &g_sc,
            (vocab_offset + 5) as u32,
            &g_out1,
            hidden,
            hidden / 4,
            nb / 2,
            vocab_offset,
            local_vocab,
        );
        let v1 = dev.read_f32(&g_out1).unwrap();
        assert!(max_abs_diff(&v1, &cpu_rows[5 * hidden..6 * hidden]) < 1e-4);

        embedding::embedding_q8_0_soa_sharded_single(
            &dev,
            &g_qs,
            &g_sc,
            2,
            &g_out1,
            hidden,
            hidden / 4,
            nb / 2,
            vocab_offset,
            local_vocab,
        );
        let v1_oob = dev.read_f32(&g_out1).unwrap();
        assert!(max_abs_diff(&v1_oob, &vec![0.0f32; hidden]) < 1e-6);

        // batch=3 mixing out-of-shard + in-shard
        let ids = [
            3u32,
            (vocab_offset + 12) as u32,
            (vocab_offset + local_vocab) as u32,
        ];
        let g_ids = dev.create_u32(&ids);
        let g_out3 = dev.empty_f32(3 * hidden);
        embedding::embedding_q8_0_soa_sharded(
            &dev,
            &g_qs,
            &g_sc,
            &g_ids,
            &g_out3,
            3,
            hidden,
            hidden / 4,
            nb / 2,
            vocab_offset,
            local_vocab,
        );
        let v3 = dev.read_f32(&g_out3).unwrap();
        assert!(max_abs_diff(&v3[..hidden], &vec![0.0f32; hidden]) < 1e-6);
        assert!(max_abs_diff(&v3[hidden..2 * hidden], &cpu_rows[12 * hidden..13 * hidden]) < 1e-4);
        assert!(max_abs_diff(&v3[2 * hidden..3 * hidden], &vec![0.0f32; hidden]) < 1e-6);
    }

    #[test]
    fn moe_uprog24_wmma_and_fused_fwht_and_draft_parity() {
        let dev = test_device();
        let m_exp = 8usize;
        let m_k = 4usize;
        let m_h = 128usize;
        let m_dff = 128usize;

        let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
                .collect()
        };

        let mut gp_hi = Vec::new();
        let mut gp_lo = Vec::new();
        let mut gp_sc = Vec::new();
        let mut up_hi = Vec::new();
        let mut up_lo = Vec::new();
        let mut up_sc = Vec::new();
        let mut dp_hi = Vec::new();
        let mut dp_lo = Vec::new();
        let mut dp_sc = Vec::new();

        let mut g64_bp = Vec::new();
        let mut g64_sc = Vec::new();
        let mut u64_bp = Vec::new();
        let mut u64_sc = Vec::new();
        let mut d64_bp = Vec::new();
        let mut d64_sc = Vec::new();

        let mut gp_deq = Vec::new();
        let mut up_deq = Vec::new();
        let mut dp_deq = Vec::new();
        let mut g64_deq = Vec::new();
        let mut u64_deq = Vec::new();
        let mut gp_draft_deq = Vec::new();
        let mut up_draft_deq = Vec::new();
        let mut dp_draft_deq = Vec::new();

        for e in 0..m_exp {
            let wg = mk_w(m_dff, m_h, 11 + e);
            let wu = mk_w(m_dff, m_h, 23 + e);
            let wd = mk_w(m_h, m_dff, 37 + e);

            let qg = dubu_core::quantize_uprog24(&wg, m_dff, m_h).unwrap();
            let qu = dubu_core::quantize_uprog24(&wu, m_dff, m_h).unwrap();
            let qd = dubu_core::quantize_uprog24(&wd, m_h, m_dff).unwrap();
            gp_hi.extend_from_slice(&qg.plane_hi);
            gp_lo.extend_from_slice(&qg.plane_lo);
            gp_sc.extend_from_slice(&qg.scales);
            up_hi.extend_from_slice(&qu.plane_hi);
            up_lo.extend_from_slice(&qu.plane_lo);
            up_sc.extend_from_slice(&qu.scales);
            dp_hi.extend_from_slice(&qd.plane_hi);
            dp_lo.extend_from_slice(&qd.plane_lo);
            dp_sc.extend_from_slice(&qd.scales);

            let mut d_g = vec![0.0f32; m_dff * m_h];
            let mut d_u = vec![0.0f32; m_dff * m_h];
            let mut d_d = vec![0.0f32; m_h * m_dff];
            let mut dr_g = vec![0.0f32; m_dff * m_h];
            let mut dr_u = vec![0.0f32; m_dff * m_h];
            let mut dr_d = vec![0.0f32; m_h * m_dff];
            for r in 0..m_dff {
                dubu_core::dequantize_uprog24_row(&qg, r, &mut d_g[r * m_h..(r + 1) * m_h], false)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&qu, r, &mut d_u[r * m_h..(r + 1) * m_h], false)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&qg, r, &mut dr_g[r * m_h..(r + 1) * m_h], true)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&qu, r, &mut dr_u[r * m_h..(r + 1) * m_h], true)
                    .unwrap();
            }
            for r in 0..m_h {
                dubu_core::dequantize_uprog24_row(
                    &qd,
                    r,
                    &mut d_d[r * m_dff..(r + 1) * m_dff],
                    false,
                )
                .unwrap();
                dubu_core::dequantize_uprog24_row(
                    &qd,
                    r,
                    &mut dr_d[r * m_dff..(r + 1) * m_dff],
                    true,
                )
                .unwrap();
            }
            gp_deq.push(d_g);
            up_deq.push(d_u);
            dp_deq.push(d_d);
            gp_draft_deq.push(dr_g);
            up_draft_deq.push(dr_u);
            dp_draft_deq.push(dr_d);

            let r64_g = dubu_core::quantize_u3_tmac_64(&wg, m_dff, m_h).unwrap();
            let r64_u = dubu_core::quantize_u3_tmac_64(&wu, m_dff, m_h).unwrap();
            let r64_d = dubu_core::quantize_u3_tmac_64(&wd, m_h, m_dff).unwrap();
            g64_bp.extend_from_slice(&r64_g.bitplanes);
            g64_sc.extend_from_slice(&r64_g.scales);
            u64_bp.extend_from_slice(&r64_u.bitplanes);
            u64_sc.extend_from_slice(&r64_u.scales);
            d64_bp.extend_from_slice(&r64_d.bitplanes);
            d64_sc.extend_from_slice(&r64_d.scales);
            let mut d64g = vec![0.0f32; m_dff * m_h];
            let mut d64u = vec![0.0f32; m_dff * m_h];
            for r in 0..m_dff {
                dubu_core::dequantize_u3_tmac_64_row(&r64_g, r, &mut d64g[r * m_h..(r + 1) * m_h])
                    .unwrap();
                dubu_core::dequantize_u3_tmac_64_row(&r64_u, r, &mut d64u[r * m_h..(r + 1) * m_h])
                    .unwrap();
            }
            g64_deq.push(d64g);
            u64_deq.push(d64u);
        }

        let ggp_hi = dev.create_u32(&gp_hi);
        let ggp_lo = dev.create_u32(&gp_lo);
        let ggp_sc = dev.create_u32(&gp_sc);
        let gup_hi = dev.create_u32(&up_hi);
        let gup_lo = dev.create_u32(&up_lo);
        let gup_sc = dev.create_u32(&up_sc);
        let gdp_hi = dev.create_u32(&dp_hi);
        let gdp_lo = dev.create_u32(&dp_lo);
        let gdp_sc = dev.create_u32(&dp_sc);

        let gg64_bp = dev.create_u32(&g64_bp);
        let gg64_sc = dev.create_u32(&g64_sc);
        let gu64_bp = dev.create_u32(&u64_bp);
        let gu64_sc = dev.create_u32(&u64_sc);
        let gd64_bp = dev.create_u32(&d64_bp);
        let gd64_sc = dev.create_u32(&d64_sc);

        let swiglu_oai = |g: f32, u: f32| -> f32 {
            let gc = g.min(7.0);
            let uc = u.clamp(-7.0, 7.0);
            let sig = 1.0 / (1.0 + (-1.702 * gc).exp());
            (gc * sig) * (uc + 1.0)
        };

        for &batch in &[1usize, 4usize, 16usize] {
            let mut mx = Vec::with_capacity(batch * m_h);
            let mut tidx = Vec::with_capacity(batch * m_k);
            let mut tw = Vec::with_capacity(batch * m_k);
            for t in 0..batch {
                for i in 0..m_h {
                    mx.push(((t * 7 + i) as f32 * 0.04).sin() * 0.6);
                }
                for s in 0..m_k {
                    tidx.push(((t * 3 + s * 2) % m_exp) as u32);
                    tw.push(0.2 + 0.1 * (s as f32));
                }
            }
            let g_mx = dev.create_f32(&mx);
            let g_mx_rot = dev.empty_f32(batch * m_h);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, batch * m_h);
            let g_tidx = dev.create_u32(&tidx);
            let g_tw = dev.create_f32(&tw);
            let g_act = dev.empty_f32(batch * m_k * m_dff);
            let g_act_rot = dev.empty_f32(batch * m_k * m_dff);
            let g_sh = dev.create_f32(&vec![0.15f32; batch * m_h]);
            let g_slot = dev.empty_f32(batch * m_k * m_h);
            let g_tmeta = dev.empty_u32(512 * 34);
            let g_tcnt = dev.empty_u32(1);
            let g_out = dev.empty_f32(batch * m_h);

            // 1. U_PROG24 (batch=1 fused FWHT, batch=4 & 16 WMMA + fused FWHT)
            moe::moe_forward_uprog24_ex(
                &dev,
                &ggp_hi,
                &ggp_lo,
                &ggp_sc,
                &gup_hi,
                &gup_lo,
                &gup_sc,
                &gdp_hi,
                &gdp_lo,
                &gdp_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                Some(&g_sh),
                Some(&g_slot),
                Some((&g_tmeta, &g_tcnt)),
                &g_out,
                batch,
                m_h,
                m_dff,
                m_k,
                true,
                1.702,
                7.0,
                false,
            );
            let gpu_up = dev.read_f32(&g_out).unwrap();

            // 2. Mixed U3_TMAC_64 gate/up -> fused FWHT -> U_PROG24 down
            moe::moe_forward_u3_tmac_64_uprog24_down(
                &dev,
                &gg64_bp,
                &gg64_sc,
                &gu64_bp,
                &gu64_sc,
                &gdp_hi,
                &gdp_lo,
                &gdp_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                Some(&g_sh),
                Some(&g_slot),
                Some((&g_tmeta, &g_tcnt)),
                &g_out,
                batch,
                m_h,
                m_dff,
                m_k,
                true,
                1.702,
                7.0,
                false,
            );
            let gpu_mix = dev.read_f32(&g_out).unwrap();

            // 3. U3_TMAC_64 fused FWHT zero-drain
            moe::moe_forward_u3_tmac_64_zero_drain(
                &dev,
                &gg64_bp,
                &gg64_sc,
                &gu64_bp,
                &gu64_sc,
                &gd64_bp,
                &gd64_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                Some(&g_sh),
                Some(&g_slot),
                Some((&g_tmeta, &g_tcnt)),
                &g_out,
                batch,
                m_h,
                m_dff,
                m_k,
                1.702,
                7.0,
            );

            for t in 0..batch {
                let xr = &mx[t * m_h..(t + 1) * m_h];
                let mut acc_up = vec![0.15f32; m_h];
                let mut acc_mix = vec![0.15f32; m_h];
                for s in 0..m_k {
                    let e = tidx[t * m_k + s] as usize;
                    let w = tw[t * m_k + s];
                    let act_up: Vec<f32> = (0..m_dff)
                        .map(|r| {
                            let gv: f32 = gp_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let uv: f32 = up_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            swiglu_oai(gv, uv)
                        })
                        .collect();
                    let act_mix: Vec<f32> = (0..m_dff)
                        .map(|r| {
                            let gv: f32 = g64_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let uv: f32 = u64_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            swiglu_oai(gv, uv)
                        })
                        .collect();
                    for r in 0..m_h {
                        let d_up: f32 = dp_deq[e][r * m_dff..(r + 1) * m_dff]
                            .iter()
                            .zip(act_up.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        let d_mix: f32 = dp_deq[e][r * m_dff..(r + 1) * m_dff]
                            .iter()
                            .zip(act_mix.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        acc_up[r] += w * d_up;
                        acc_mix[r] += w * d_mix;
                    }
                }
                let up_tol = if batch == 1
                    && dev.supports_native_dp4a
                    && dev.supports_f16
                    && dev.plane_size_min >= 16
                {
                    0.08
                } else {
                    0.05
                };
                assert!(
                    max_abs_diff(&gpu_up[t * m_h..(t + 1) * m_h], &acc_up) < up_tol,
                    "uprog24 batch={batch} tok={t} diff={}",
                    max_abs_diff(&gpu_up[t * m_h..(t + 1) * m_h], &acc_up)
                );
                assert!(
                    max_abs_diff(&gpu_mix[t * m_h..(t + 1) * m_h], &acc_mix) < 0.05,
                    "mixed u3_tmac_64+uprog24 batch={batch} tok={t} diff={}",
                    max_abs_diff(&gpu_mix[t * m_h..(t + 1) * m_h], &acc_mix)
                );
            }

            if batch == 1 {
                if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
                    let sh_gate_val = 0.6f32;
                    let sg = 1.0f32 / (1.0f32 + (-sh_gate_val).exp());
                    let g_sh_gate = dev.create_f32(&[sh_gate_val]);
                    gemv::quantize_f32_to_q8_1(&dev, &g_mx_rot, &g_tmeta, &g_slot, 1, m_h);
                    moe::moe_forward_uprog24_q8_1(
                        &dev,
                        &ggp_hi,
                        &ggp_lo,
                        &ggp_sc,
                        &gup_hi,
                        &gup_lo,
                        &gup_sc,
                        &gdp_hi,
                        &gdp_lo,
                        &gdp_sc,
                        &g_tmeta,
                        &g_slot,
                        &g_tidx,
                        &g_tw,
                        &g_act,
                        &g_act_rot,
                        Some(&g_sh),
                        Some(&g_sh_gate),
                        &g_out,
                        m_h,
                        m_dff,
                        m_k,
                        true,
                        1.702,
                        7.0,
                    );
                    let gpu_sg = dev.read_f32(&g_out).unwrap();
                    let mut ref_sg = vec![0.15f32 * sg; m_h];
                    for s in 0..m_k {
                        let e = tidx[s] as usize;
                        let w = tw[s];
                        let act_up: Vec<f32> = (0..m_dff)
                            .map(|r| {
                                let gv: f32 = gp_deq[e][r * m_h..(r + 1) * m_h]
                                    .iter()
                                    .zip(mx.iter())
                                    .map(|(a, b)| a * b)
                                    .sum();
                                let uv: f32 = up_deq[e][r * m_h..(r + 1) * m_h]
                                    .iter()
                                    .zip(mx.iter())
                                    .map(|(a, b)| a * b)
                                    .sum();
                                swiglu_oai(gv, uv)
                            })
                            .collect();
                        for r in 0..m_h {
                            let d_up: f32 = dp_deq[e][r * m_dff..(r + 1) * m_dff]
                                .iter()
                                .zip(act_up.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            ref_sg[r] += w * d_up;
                        }
                    }
                    let diff_sg = max_abs_diff(&gpu_sg, &ref_sg);
                    assert!(diff_sg < 0.08, "uprog24_q8_1 shared_gate diff={diff_sg}");
                    let g_x_sm = dev.empty_u32(m_h / 32);
                    let g_act_sm = dev.empty_u32(m_k * m_dff / 32);
                    uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                        &dev, &g_mx, &g_tmeta, &g_slot, &g_x_sm, m_h,
                    );
                    moe::moe_forward_uprog24_q8_1_blocksum(
                        &dev,
                        &ggp_hi,
                        &ggp_lo,
                        &ggp_sc,
                        &gup_hi,
                        &gup_lo,
                        &gup_sc,
                        &gdp_hi,
                        &gdp_lo,
                        &gdp_sc,
                        &g_tmeta,
                        &g_slot,
                        &g_x_sm,
                        &g_tidx,
                        &g_tw,
                        &g_act,
                        &g_act_rot,
                        &g_act_sm,
                        Some(&g_sh),
                        Some(&g_sh_gate),
                        &g_out,
                        1,
                        m_h,
                        m_dff,
                        m_k,
                        1.702,
                        7.0,
                        1,
                    );
                    let gpu_bs = dev.read_f32(&g_out).unwrap();
                    let diff_bs = max_abs_diff(&gpu_bs, &ref_sg);
                    assert!(diff_bs < 0.12, "uprog24_q8_1_blocksum diff={diff_bs}");
                }
                moe::moe_forward_uprog24_draft(
                    &dev,
                    &ggp_hi,
                    &ggp_sc,
                    &gup_hi,
                    &gup_sc,
                    &gdp_hi,
                    &gdp_sc,
                    &g_mx_rot,
                    &g_tidx,
                    &g_tw,
                    &g_act,
                    &g_act_rot,
                    Some(&g_sh),
                    &g_out,
                    1,
                    m_h,
                    m_dff,
                    m_k,
                    true,
                    1.702,
                    7.0,
                );
                let gpu_dr = dev.read_f32(&g_out).unwrap();
                let mut acc_dr = vec![0.15f32; m_h];
                for s in 0..m_k {
                    let e = tidx[s] as usize;
                    let w = tw[s];
                    let act_dr: Vec<f32> = (0..m_dff)
                        .map(|r| {
                            let gv: f32 = gp_draft_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(mx.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let uv: f32 = up_draft_deq[e][r * m_h..(r + 1) * m_h]
                                .iter()
                                .zip(mx.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            swiglu_oai(gv, uv)
                        })
                        .collect();
                    for r in 0..m_h {
                        let d_dr: f32 = dp_draft_deq[e][r * m_dff..(r + 1) * m_dff]
                            .iter()
                            .zip(act_dr.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        acc_dr[r] += w * d_dr;
                    }
                }
                assert!(
                    max_abs_diff(&gpu_dr, &acc_dr) < 0.05,
                    "uprog24_draft diff={}",
                    max_abs_diff(&gpu_dr, &acc_dr)
                );
            }
        }

        // 256-expert batch=24 tiled U_PROG24 parity (exercises moe_build_tiles16_any_gpu_kernel
        // and non-WMMA Wave16 tiled kernels up to Qwen4's 256-expert count).
        {
            let e256 = 256usize;
            let k256 = 8usize;
            let h256 = 64usize;
            let dff256 = 64usize;
            let b256 = 24usize;
            let mut g_hi = Vec::new();
            let mut g_lo = Vec::new();
            let mut g_sc = Vec::new();
            let mut u_hi = Vec::new();
            let mut u_lo = Vec::new();
            let mut u_sc = Vec::new();
            let mut d_hi = Vec::new();
            let mut d_lo = Vec::new();
            let mut d_sc = Vec::new();
            let mut gd = Vec::with_capacity(e256);
            let mut ud = Vec::with_capacity(e256);
            let mut dd = Vec::with_capacity(e256);
            for e in 0..e256 {
                let wg = mk_w(dff256, h256, 3 + e);
                let wu = mk_w(dff256, h256, 17 + e);
                let wd = mk_w(h256, dff256, 31 + e);
                let qg = dubu_core::quantize_uprog24(&wg, dff256, h256).unwrap();
                let qu = dubu_core::quantize_uprog24(&wu, dff256, h256).unwrap();
                let qd = dubu_core::quantize_uprog24(&wd, h256, dff256).unwrap();
                g_hi.extend_from_slice(&qg.plane_hi);
                g_lo.extend_from_slice(&qg.plane_lo);
                g_sc.extend_from_slice(&qg.scales);
                u_hi.extend_from_slice(&qu.plane_hi);
                u_lo.extend_from_slice(&qu.plane_lo);
                u_sc.extend_from_slice(&qu.scales);
                d_hi.extend_from_slice(&qd.plane_hi);
                d_lo.extend_from_slice(&qd.plane_lo);
                d_sc.extend_from_slice(&qd.scales);
                let mut dg = vec![0.0f32; dff256 * h256];
                let mut du = vec![0.0f32; dff256 * h256];
                let mut dw = vec![0.0f32; h256 * dff256];
                for r in 0..dff256 {
                    dubu_core::dequantize_uprog24_row(
                        &qg,
                        r,
                        &mut dg[r * h256..(r + 1) * h256],
                        false,
                    )
                    .unwrap();
                    dubu_core::dequantize_uprog24_row(
                        &qu,
                        r,
                        &mut du[r * h256..(r + 1) * h256],
                        false,
                    )
                    .unwrap();
                }
                for r in 0..h256 {
                    dubu_core::dequantize_uprog24_row(
                        &qd,
                        r,
                        &mut dw[r * dff256..(r + 1) * dff256],
                        false,
                    )
                    .unwrap();
                }
                gd.push(dg);
                ud.push(du);
                dd.push(dw);
            }
            let gg_hi = dev.create_u32(&g_hi);
            let gg_lo = dev.create_u32(&g_lo);
            let gg_sc = dev.create_u32(&g_sc);
            let gu_hi = dev.create_u32(&u_hi);
            let gu_lo = dev.create_u32(&u_lo);
            let gu_sc = dev.create_u32(&u_sc);
            let gd_hi = dev.create_u32(&d_hi);
            let gd_lo = dev.create_u32(&d_lo);
            let gd_sc = dev.create_u32(&d_sc);

            let mut mx = Vec::with_capacity(b256 * h256);
            let mut tidx = Vec::with_capacity(b256 * k256);
            let mut tw = Vec::with_capacity(b256 * k256);
            for t in 0..b256 {
                for i in 0..h256 {
                    mx.push(((t * 13 + i) as f32 * 0.05).sin() * 0.5);
                }
                for s in 0..k256 {
                    // Cluster several tokens on high (>=128) experts and spread others.
                    let exp_id = if s < 4 {
                        128 + ((t / 4 + s * 17) % 128)
                    } else {
                        (t * 5 + s * 29) % e256
                    };
                    tidx.push(exp_id as u32);
                    tw.push(0.1 + 0.05 * (s as f32));
                }
            }
            let g_mx = dev.create_f32(&mx);
            let g_mx_rot = dev.empty_f32(b256 * h256);
            uma_quant_kernels::fwht_rows_block32(&dev, &g_mx, &g_mx_rot, b256 * h256);
            let g_tidx = dev.create_u32(&tidx);
            let g_tw = dev.create_f32(&tw);
            let g_act = dev.empty_f32(b256 * k256 * dff256);
            let g_act_rot = dev.empty_f32(b256 * k256 * dff256);
            let g_slot = dev.empty_f32(b256 * k256 * h256);
            let g_tmeta = dev.empty_u32(896 * 34);
            let g_tcnt = dev.empty_u32(1);
            let g_out = dev.empty_f32(b256 * h256);

            moe::moe_forward_uprog24_ex(
                &dev,
                &gg_hi,
                &gg_lo,
                &gg_sc,
                &gu_hi,
                &gu_lo,
                &gu_sc,
                &gd_hi,
                &gd_lo,
                &gd_sc,
                &g_mx_rot,
                &g_tidx,
                &g_tw,
                &g_act,
                &g_act_rot,
                None,
                Some(&g_slot),
                Some((&g_tmeta, &g_tcnt)),
                &g_out,
                b256,
                h256,
                dff256,
                k256,
                false,
                1.0,
                0.0,
                false,
            );
            let gpu_out = dev.read_f32(&g_out).unwrap();
            let silu = |v: f32| v / (1.0 + (-v).exp());
            for t in 0..b256 {
                let xr = &mx[t * h256..(t + 1) * h256];
                let mut acc = vec![0.0f32; h256];
                for s in 0..k256 {
                    let e = tidx[t * k256 + s] as usize;
                    let w = tw[t * k256 + s];
                    let act: Vec<f32> = (0..dff256)
                        .map(|r| {
                            let gv: f32 = gd[e][r * h256..(r + 1) * h256]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            let uv: f32 = ud[e][r * h256..(r + 1) * h256]
                                .iter()
                                .zip(xr.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            silu(gv) * uv
                        })
                        .collect();
                    for r in 0..h256 {
                        let dv: f32 = dd[e][r * dff256..(r + 1) * dff256]
                            .iter()
                            .zip(act.iter())
                            .map(|(a, b)| a * b)
                            .sum();
                        acc[r] += w * dv;
                    }
                }
                let diff = max_abs_diff(&gpu_out[t * h256..(t + 1) * h256], &acc);
                assert!(
                    diff < 0.05,
                    "uprog24 256-expert tiled batch={b256} tok={t} diff={diff}"
                );
            }
        }
    }

    #[test]
    fn gpu_qwen4_trial_a2_kernels_parity() {
        let dev = test_device();

        // 1. gemv_bf16_packed parity vs CPU F32
        {
            let rows = 64usize;
            let cols = 256usize;
            let w_f32: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + 5) % 97) as f32 - 48.0) * 0.02)
                .collect();
            let mut packed = Vec::with_capacity(rows * cols / 2);
            let mut w_round = vec![0.0f32; rows * cols];
            for r in 0..rows {
                for p in 0..(cols / 2) {
                    let b0 = half::bf16::from_f32(w_f32[r * cols + 2 * p]);
                    let b1 = half::bf16::from_f32(w_f32[r * cols + 2 * p + 1]);
                    w_round[r * cols + 2 * p] = b0.to_f32();
                    w_round[r * cols + 2 * p + 1] = b1.to_f32();
                    let lo = b0.to_bits() as u32;
                    let hi = b1.to_bits() as u32;
                    packed.push(lo | (hi << 16));
                }
            }
            let gw = dev.create_u32(&packed);
            for &batch in &[1usize, 4usize] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.4)
                    .collect();
                let gx = dev.create_f32(&x);
                let gout = dev.empty_f32(batch * rows);
                gemv::gemv_bf16_packed(&dev, &gw, &gx, &gout, rows, cols, batch);
                let got = dev.read_f32(&gout).unwrap();
                let cpu = dubu_core::cpu_matvec_f32(&w_round, &x, rows, cols, batch);
                let err = max_abs_diff(&got, &cpu);
                assert!(err < 1e-2, "gemv_bf16_packed batch={batch} err={err}");
            }
        }

        // 2. hc_up_collapse_q8_1_b1 cols=256 specialized Wave32 path parity
        if dev.supports_f16 && dev.profile.plane_dim >= 32 {
            let hc = 4usize;
            let h = 128usize;
            let cols = 256usize;
            let up_rows = hc * h;
            let x: Vec<f32> = (0..cols)
                .map(|i| (((i * 17 + 3) % 71) as f32 - 35.0) * 0.04)
                .collect();
            let gx = dev.create_f32(&x);
            let g_x_qs = dev.empty_u32((cols / 4).max(4));
            let g_x_sc = dev.empty_f32((cols / 32).max(1));
            gemv::quantize_f32_to_q8_1(&dev, &gx, &g_x_qs, &g_x_sc, 1, cols);

            let wu: Vec<f32> = (0..up_rows * cols)
                .map(|i| (((i * 23 + 3) % 79) as f32 - 39.0) * 0.015)
                .collect();
            let xn: Vec<f32> = (0..hc * h)
                .map(|i| (((i * 31 + 1) % 67) as f32 - 33.0) * 0.03)
                .collect();
            let mut u_q8 = Vec::new();
            let mut u_deq = vec![0.0f32; up_rows * cols];
            for r in 0..up_rows {
                let rb = quantize_q8_0_row(&wu[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut u_deq[r * cols..(r + 1) * cols]).unwrap();
                u_q8.extend_from_slice(&rb);
            }
            let u_rep = dubu_core::repack_q8_0_bytes(&u_q8, up_rows, cols, true).unwrap();
            let gu_qs = dev.create_u32_from_vec_u8(u_rep.qs);
            let gu_sc = dev.create_u32_from_vec_u8(u_rep.scales);
            let g_xn = dev.create_f32(&xn);
            let g_cur = dev.empty_f32(h);
            let g_oqs = dev.empty_u32(h / 4);
            let g_osc = dev.empty_f32(h / 32);
            gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_b1(
                &dev,
                &gu_qs,
                &gu_sc,
                &g_x_qs,
                &g_x_sc,
                &g_xn,
                Some(&g_cur),
                Some(&g_oqs),
                Some(&g_osc),
                hc,
                h,
                cols,
                u_rep.qs_row_stride_u32,
                u_rep.scales_per_row_u32,
            );
            let got_cur = dev.read_f32(&g_cur).unwrap();
            let gate_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x, up_rows, cols, 1);
            let mut cur_cpu = vec![0.0f32; h];
            for d in 0..h {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    let gl = gate_cpu[s * h + d];
                    let sig = 1.0 / (1.0 + (-gl).exp());
                    acc += xn[s * h + d] * sig;
                }
                cur_cpu[d] = acc / (hc as f32);
            }
            let err_cur = max_abs_diff(&got_cur, &cur_cpu);
            assert!(err_cur < 8e-2, "hc_up_collapse cols=256 err={err_cur}");
            if dev.plane_size_min >= 16 {
                let g_fw_qs = dev.empty_u32(h / 4);
                let g_fw_sc = dev.empty_f32(h / 32);
                gemv::gemv_q8_0_q8_1_hc_up_collapse_q8_1_fwht_b1(
                    &dev,
                    &gu_qs,
                    &gu_sc,
                    &g_x_qs,
                    &g_x_sc,
                    &g_xn,
                    None,
                    Some(&g_oqs),
                    Some(&g_osc),
                    Some((&g_fw_qs, &g_fw_sc)),
                    hc,
                    h,
                    cols,
                    u_rep.qs_row_stride_u32,
                    u_rep.scales_per_row_u32,
                );
                let mut ref_fw = got_cur.clone();
                dubu_core::fwht_blocks32(&mut ref_fw).unwrap();
                let fw_qs_h = dev.read_u32(&g_fw_qs).unwrap();
                let fw_sc_h = dev.read_f32(&g_fw_sc).unwrap();
                let mut dec_fw = vec![0.0f32; h];
                for b in 0..(h / 32) {
                    let d = fw_sc_h[b];
                    for i in 0..32 {
                        let w = fw_qs_h[b * 8 + i / 4];
                        let byte = ((w >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                        dec_fw[b * 32 + i] = d * (byte as f32);
                    }
                }
                let err_fw = max_abs_diff(&dec_fw, &ref_fw);
                assert!(
                    err_fw < 5e-2,
                    "hc_up_collapse cols=256 fwht_q8_1 err={err_fw}"
                );
            }
        }

        // 3. Strided DeltaNet fused gates (decode step + 4col prefill) parity
        if dev.profile.plane_dim == 32 || dev.profile.plane_dim == 64 {
            let nkh = 2usize;
            let nvh = 4usize;
            let dk = 128usize;
            let dv = 32usize;
            let q_scale = 1.0f32 / (dk as f32).sqrt();
            let ba_offset = 20usize;
            let ba_stride = 48usize;
            for &batch in &[1usize, 4usize] {
                let q: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.017).sin() * 0.2)
                    .collect();
                let k: Vec<f32> = (0..batch * nkh * dk)
                    .map(|i| ((i as f32) * 0.021).cos() * 0.2)
                    .collect();
                let v: Vec<f32> = (0..batch * nvh * dv)
                    .map(|i| ((i as f32) * 0.029).sin() * 0.4)
                    .collect();
                let ba: Vec<f32> = (0..batch * 2 * nvh)
                    .map(|i| ((i as f32) * 0.09).cos() * 0.5)
                    .collect();
                let mut ba_packed = vec![123.0f32; batch * ba_stride];
                for t in 0..batch {
                    for j in 0..(2 * nvh) {
                        ba_packed[t * ba_stride + ba_offset + j] = ba[t * 2 * nvh + j];
                    }
                }
                let dt: Vec<f32> = (0..nvh).map(|i| (i as f32) * 0.1 - 0.15).collect();
                let ssm_a: Vec<f32> = (0..nvh).map(|i| -0.05 - (i as f32) * 0.02).collect();
                let g_q = dev.create_f32(&q);
                let g_k = dev.create_f32(&k);
                let g_v = dev.create_f32(&v);
                let g_ba = dev.create_f32(&ba);
                let g_ba_str = dev.create_f32(&ba_packed);
                let g_dt = dev.create_f32(&dt);
                let g_sa = dev.create_f32(&ssm_a);
                let s_ref = dev.zeros_f32(nvh * dk * dv);
                let s_str = dev.zeros_f32(nvh * dk * dv);
                let o_ref = dev.empty_f32(batch * nvh * dv);
                let o_str = dev.empty_f32(batch * nvh * dv);
                if batch == 1 {
                    deltanet::gated_delta_rule_step_fused_gates(
                        &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &s_ref, &o_ref, batch, nkh,
                        nvh, dk, dv, q_scale,
                    );
                    deltanet::gated_delta_rule_step_fused_gates_strided(
                        &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_str, &o_str, batch,
                        nkh, nvh, dk, dv, q_scale, ba_offset, ba_stride,
                    );
                } else {
                    let b_tmp = dev.empty_f32(batch * nvh);
                    let g_tmp = dev.empty_f32(batch * nvh);
                    deltanet::gated_delta_rule_prefill_4col(
                        &dev, &g_q, &g_k, &g_v, &g_ba, &g_dt, &g_sa, &b_tmp, &g_tmp, &s_ref,
                        &o_ref, batch, nkh, nvh, dk, dv, q_scale,
                    );
                    deltanet::gated_delta_rule_prefill_4col_strided(
                        &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &b_tmp, &g_tmp, &s_str,
                        &o_str, batch, nkh, nvh, dk, dv, q_scale, ba_offset, ba_stride,
                    );
                }
                assert!(
                    max_abs_diff(
                        &dev.read_f32(&o_ref).unwrap(),
                        &dev.read_f32(&o_str).unwrap()
                    ) < 1e-5,
                    "strided deltanet out batch={batch}"
                );
                assert!(
                    max_abs_diff(
                        &dev.read_f32(&s_ref).unwrap(),
                        &dev.read_f32(&s_str).unwrap()
                    ) < 1e-5,
                    "strided deltanet state batch={batch}"
                );
                if batch == 1 && dev.plane_size_min >= 16 {
                    let nw: Vec<f32> = (0..dv)
                        .map(|i| 0.8 + ((i as f32) * 0.05).sin() * 0.3)
                        .collect();
                    let zv: Vec<f32> = (0..ba_stride)
                        .map(|i| ((i as f32) * 0.13).cos() * 0.7)
                        .collect();
                    let g_nw = dev.create_f32(&nw);
                    let g_zv = dev.create_f32(&zv);
                    let g_qs = dev.empty_u32(((nvh * dv) / 4).next_multiple_of(4));
                    let g_sc = dev.empty_f32((nvh * dv) / 32);
                    let s_fw = dev.zeros_f32(nvh * dk * dv);
                    deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_strided_b1(
                        &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_fw, &g_nw, &g_zv,
                        &g_qs, &g_sc, nkh, nvh, dk, dv, q_scale, ba_offset, ba_offset, 1e-6,
                    );
                    let g_norm = dev.empty_f32(nvh * dv);
                    norm::gated_rms_norm_sigmoid(
                        &dev, &o_ref, &g_nw, &g_zv, &g_norm, 1, nvh, dv, ba_offset, ba_stride, 1e-6,
                    );
                    let mut ref_fw = dev.read_f32(&g_norm).unwrap();
                    dubu_core::fwht_blocks32(&mut ref_fw).unwrap();
                    let qs_h = dev.read_u32(&g_qs).unwrap();
                    let sc_h = dev.read_f32(&g_sc).unwrap();
                    let mut dec = vec![0.0f32; nvh * dv];
                    for b in 0..(nvh * dv / 32) {
                        let d = sc_h[b];
                        for i in 0..32 {
                            let w = qs_h[b * 8 + i / 4];
                            let byte = ((w >> ((i % 4) * 8)) & 0xFF) as u8 as i8;
                            dec[b * 32 + i] = d * (byte as f32);
                        }
                    }
                    let diff = max_abs_diff(&dec, &ref_fw);
                    assert!(diff < 0.05, "deltanet fused norm+fwht+q8_1 diff={diff}");
                    assert!(
                        max_abs_diff(
                            &dev.read_f32(&s_ref).unwrap(),
                            &dev.read_f32(&s_fw).unwrap()
                        ) < 1e-5,
                        "deltanet fused norm+fwht state parity"
                    );
                    let g_sm = dev.empty_u32((nvh * dv) / 32);
                    let s_bs = dev.zeros_f32(nvh * dk * dv);
                    deltanet::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1(
                        &dev, &g_q, &g_k, &g_v, &g_ba_str, &g_dt, &g_sa, &s_bs, &g_nw, &g_zv,
                        &g_qs, &g_sc, &g_sm, nkh, nvh, dk, dv, q_scale, ba_offset, ba_offset, 1e-6,
                    );
                    let qs_b = dev.read_u32(&g_qs).unwrap();
                    let sm_b = dev.read_u32(&g_sm).unwrap();
                    for b in 0..(nvh * dv / 32) {
                        let mut s = 0i32;
                        for w_idx in 0..8 {
                            let w = qs_b[b * 8 + w_idx];
                            for k in 0..4 {
                                s += ((w >> (k * 8)) & 0xFF) as u8 as i8 as i32;
                            }
                        }
                        assert_eq!(sm_b[b] as i32, s, "deltanet blocksum blk={b}");
                    }
                }
            }
        }

        // 4. moe_topk_softmax_with_skip_and_shared_gate parity
        {
            let batch = 3usize;
            let n_exp = 8usize;
            let k_used = 2usize;
            let mut logits_base = Vec::with_capacity(batch * n_exp);
            let mut logits_fused = Vec::with_capacity(batch * (n_exp + 1));
            let mut sh_expected = Vec::with_capacity(batch);
            for t in 0..batch {
                for e in 0..n_exp {
                    let v = ((t * 13 + e * 7) as f32 * 0.37).sin() * 3.0;
                    logits_base.push(v);
                    logits_fused.push(v);
                }
                let sg = -0.45 + (t as f32) * 0.85;
                logits_fused.push(sg);
                sh_expected.push(sg);
            }
            let g_base = dev.create_f32(&logits_base);
            let g_fused = dev.create_f32(&logits_fused);
            let i_ref = dev.empty_u32(batch * k_used);
            let w_ref = dev.empty_f32(batch * k_used);
            let i_str = dev.empty_u32(batch * k_used);
            let w_str = dev.empty_f32(batch * k_used);
            let sh_out = dev.empty_f32(batch);
            moe::moe_topk_softmax_with_skip(
                &dev, &g_base, &i_ref, &w_ref, batch, n_exp, k_used, true, 1.0, 0.0,
            );
            moe::moe_topk_softmax_with_skip_and_shared_gate(
                &dev, &g_fused, &i_str, &w_str, &sh_out, batch, n_exp, k_used, true, 1.0, 0.0,
            );
            assert_eq!(dev.read_u32(&i_ref).unwrap(), dev.read_u32(&i_str).unwrap());
            assert_eq!(dev.read_f32(&w_ref).unwrap(), dev.read_f32(&w_str).unwrap());
            assert_eq!(dev.read_f32(&sh_out).unwrap(), sh_expected);
        }
    }

    #[test]
    fn gpu_qwen4_trial_a3_wmma_parity() {
        let dev = test_device();
        if dev.profile.plane_dim != 32 || !dev.supports_cmma_f16_f32 {
            return;
        }

        // 1. Wave32 FP16 WMMA HC Up-Collapse (f32 + q8_1 out)
        {
            let batch = 20usize;
            let hc = 4usize;
            let h = 256usize;
            let hc_lr = 64usize;
            let x_f32: Vec<f32> = (0..batch * hc_lr)
                .map(|i| (((i * 19 + 3) % 83) as f32 - 41.0) * 0.03)
                .collect();
            let gx = dev.create_f32(&x_f32);
            let gx_qs = dev.empty_u32((batch * hc_lr / 4).max(4));
            let gx_sc = dev.empty_f32((batch * hc_lr / 32).max(1));
            gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, hc_lr);

            let up_rows = hc * h;
            let w_f32: Vec<f32> = (0..up_rows * hc_lr)
                .map(|i| (((i * 29 + 7) % 89) as f32 - 44.0) * 0.02)
                .collect();
            let mut u_q8 = Vec::new();
            let mut u_deq = vec![0.0f32; up_rows * hc_lr];
            for r in 0..up_rows {
                let rb = quantize_q8_0_row(&w_f32[r * hc_lr..(r + 1) * hc_lr]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut u_deq[r * hc_lr..(r + 1) * hc_lr]).unwrap();
                u_q8.extend_from_slice(&rb);
            }
            let rep = dubu_core::repack_q8_0_bytes(&u_q8, up_rows, hc_lr, true).unwrap();
            let g_u_qs = dev.create_u32_from_vec_u8(rep.qs);
            let g_u_sc = dev.create_u32_from_vec_u8(rep.scales);

            let xn: Vec<f32> = (0..batch * hc * h)
                .map(|i| (((i * 31 + 11) % 73) as f32 - 36.0) * 0.035)
                .collect();
            let g_xn = dev.create_f32(&xn);
            let g_cur = dev.empty_f32(batch * h);
            let g_o_qs = dev.empty_u32((batch * h / 4).max(4));
            let g_o_sc = dev.empty_f32((batch * h / 32).max(1));

            gemm::gemm_q8_0_q8_1_hc_up_collapse_q8_1(
                &dev,
                &g_u_qs,
                &g_u_sc,
                &gx_qs,
                &gx_sc,
                &g_xn,
                Some(&g_cur),
                Some(&g_o_qs),
                Some(&g_o_sc),
                batch,
                hc,
                h,
                hc_lr,
                rep.qs_row_stride_u32,
                rep.scales_per_row_u32,
            );
            let got_cur = dev.read_f32(&g_cur).unwrap();
            let gates_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x_f32, up_rows, hc_lr, batch);
            let mut ref_cur = vec![0.0f32; batch * h];
            for t in 0..batch {
                for d in 0..h {
                    let mut acc = 0.0f32;
                    for s in 0..hc {
                        let g = gates_cpu[t * up_rows + s * h + d];
                        let sig = 1.0f32 / (1.0f32 + (-g).exp());
                        acc += xn[(t * hc + s) * h + d] * sig;
                    }
                    ref_cur[t * h + d] = acc / (hc as f32);
                }
            }
            let diff = max_abs_diff(&got_cur, &ref_cur);
            assert!(diff < 2e-2, "wmma w32 hc_up_collapse f32 diff={diff}");
        }

        // 2. Wave32 FP16 WMMA Grouped MoE GateUp+SwiGLU + Down
        {
            let batch = 20usize;
            let n_exp = 4usize;
            let h = 128usize;
            let d_ff = 64usize;
            let k_used = 2usize;

            let x: Vec<f32> = (0..batch * h)
                .map(|i| (((i * 17 + 5) % 67) as f32 - 33.0) * 0.03)
                .collect();
            let gx = dev.create_f32(&x);
            let gx_qs = dev.empty_u32((batch * h / 4).max(4));
            let gx_sc = dev.empty_f32((batch * h / 32).max(1));
            gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, h);

            let make_proj = |rows_per_exp: usize, cols: usize, seed: usize| {
                let total_rows = n_exp * rows_per_exp;
                let wf: Vec<f32> = (0..total_rows * cols)
                    .map(|i| (((i * (13 + seed) + seed * 7) % 83) as f32 - 41.0) * 0.005)
                    .collect();
                let mut raw = Vec::new();
                let mut deq = vec![0.0f32; total_rows * cols];
                for r in 0..total_rows {
                    let rb = quantize_q8_0_row(&wf[r * cols..(r + 1) * cols]).unwrap();
                    dequantize_row(DType::Q8_0, &rb, &mut deq[r * cols..(r + 1) * cols]).unwrap();
                    raw.extend_from_slice(&rb);
                }
                let rep = dubu_core::repack_q8_0_bytes(&raw, total_rows, cols, true).unwrap();
                let qs = dev.create_u32_from_vec_u8(rep.qs);
                let sc = dev.create_u32_from_vec_u8(rep.scales);
                (qs, sc, rep.qs_row_stride_u32, rep.scales_per_row_u32, deq)
            };
            let (g_qs, g_sc, gu_qstr, gu_sstr, g_deq) = make_proj(d_ff, h, 1);
            let (u_qs, u_sc, _, _, u_deq) = make_proj(d_ff, h, 3);
            let (d_qs, d_sc, dn_qstr, dn_sstr, d_deq) = make_proj(h, d_ff, 5);

            let mut top_idx_h = vec![0u32; batch * k_used];
            let mut top_w_h = vec![0.0f32; batch * k_used];
            for t in 0..batch {
                top_idx_h[t * k_used] = (t % n_exp) as u32;
                top_idx_h[t * k_used + 1] = ((t + 1) % n_exp) as u32;
                top_w_h[t * k_used] = 0.65;
                top_w_h[t * k_used + 1] = 0.35;
            }
            let g_idx = dev.create_u32(&top_idx_h);
            let g_w = dev.create_f32(&top_w_h);
            let total_slots = batch * k_used;
            let expert_offsets = dev.empty_u32(n_exp + 1);
            let sorted_tok = dev.empty_u32(total_slots);
            let sorted_w = dev.empty_f32(total_slots);
            let slot_to_sorted = dev.empty_u32(total_slots);
            let grouped_x_qs = dev.empty_u32((total_slots * h / 4).max(4));
            let grouped_x_sc = dev.empty_f32((total_slots * h / 32).max(1));
            let grouped_act_qs = dev.empty_u32((total_slots * d_ff / 4).max(4));
            let grouped_act_sc = dev.empty_f32((total_slots * d_ff / 32).max(1));
            let grouped_out = dev.empty_f32(total_slots * h);
            let out = dev.empty_f32(batch * h);

            moe::moe_forward_q8_0_grouped_force_wmma(
                &dev,
                &g_qs,
                &g_sc,
                &u_qs,
                &u_sc,
                &d_qs,
                &d_sc,
                &gx_qs,
                &gx_sc,
                &g_idx,
                &g_w,
                &expert_offsets,
                &sorted_tok,
                &sorted_w,
                &slot_to_sorted,
                &grouped_x_qs,
                &grouped_x_sc,
                &grouped_act_qs,
                &grouped_act_sc,
                &grouped_out,
                None,
                &out,
                batch,
                n_exp,
                h,
                d_ff,
                k_used,
                gu_qstr as usize,
                gu_sstr as usize,
                dn_qstr as usize,
                dn_sstr as usize,
            );
            let got = dev.read_f32(&out).unwrap();
            let mut ref_out = vec![0.0f32; batch * h];
            for t in 0..batch {
                let xr = &x[t * h..(t + 1) * h];
                for s in 0..k_used {
                    let e = top_idx_h[t * k_used + s] as usize;
                    let w = top_w_h[t * k_used + s];
                    let gv = dubu_core::cpu_matvec_f32(
                        &g_deq[e * d_ff * h..(e + 1) * d_ff * h],
                        xr,
                        d_ff,
                        h,
                        1,
                    );
                    let uv = dubu_core::cpu_matvec_f32(
                        &u_deq[e * d_ff * h..(e + 1) * d_ff * h],
                        xr,
                        d_ff,
                        h,
                        1,
                    );
                    let act: Vec<f32> = gv
                        .iter()
                        .zip(uv.iter())
                        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                        .collect();
                    let dv = dubu_core::cpu_matvec_f32(
                        &d_deq[e * h * d_ff..(e + 1) * h * d_ff],
                        &act,
                        h,
                        d_ff,
                        1,
                    );
                    for c in 0..h {
                        ref_out[t * h + c] += w * dv[c];
                    }
                }
            }
            let diff = max_abs_diff(&got, &ref_out);
            let ref_max = ref_out.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
            let rel_diff = diff / ref_max.max(1e-6);
            assert!(
                diff < 5e-2 && rel_diff < 2e-2,
                "wmma w32 grouped moe diff={diff} rel={rel_diff} ref_max={ref_max}"
            );
        }
    }

    #[test]
    fn gpu_lora_all_kernels_parity() {
        let dev = test_device();
        let pack_lora_words = |data: &[f32], dt: lora::LoraGpuDtype| -> (GpuBuffer, Vec<f32>) {
            match dt {
                lora::LoraGpuDtype::F32 => (dev.create_f32(data), data.to_vec()),
                lora::LoraGpuDtype::F16 => {
                    let mut words = vec![0u32; data.len().div_ceil(2)];
                    let mut rounded = vec![0.0f32; data.len()];
                    for (i, &v) in data.iter().enumerate() {
                        let h = half::f16::from_f32(v);
                        rounded[i] = h.to_f32();
                        let b = h.to_bits() as u32;
                        if (i & 1) == 0 {
                            words[i / 2] |= b;
                        } else {
                            words[i / 2] |= b << 16;
                        }
                    }
                    (dev.create_u32(&words), rounded)
                }
                lora::LoraGpuDtype::Bf16 => {
                    let mut words = vec![0u32; data.len().div_ceil(2)];
                    let mut rounded = vec![0.0f32; data.len()];
                    for (i, &v) in data.iter().enumerate() {
                        let h = half::bf16::from_f32(v);
                        rounded[i] = h.to_f32();
                        let b = h.to_bits() as u32;
                        if (i & 1) == 0 {
                            words[i / 2] |= b;
                        } else {
                            words[i / 2] |= b << 16;
                        }
                    }
                    (dev.create_u32(&words), rounded)
                }
            }
        };

        // 1. Naive vs ScaleFolded vs FusedWave32 across F32 / F16 / Bf16 and odd rank
        for &(dt, tol) in &[
            (lora::LoraGpuDtype::F32, 1e-4f32),
            (lora::LoraGpuDtype::F16, 2e-2f32),
            (lora::LoraGpuDtype::Bf16, 5e-2f32),
        ] {
            let in_dim = 256usize;
            let out_dim = 300usize;
            let r = 15usize;
            let scale = 1.5f32;
            let a_h: Vec<f32> = (0..r * in_dim)
                .map(|i| (((i * 17 + 3) % 79) as f32 - 39.0) * 0.015)
                .collect();
            let b_h: Vec<f32> = (0..out_dim * r)
                .map(|i| (((i * 29 + 5) % 83) as f32 - 41.0) * 0.02)
                .collect();
            let (ga, a_r) = pack_lora_words(&a_h, dt);
            let (gb, b_r) = pack_lora_words(&b_h, dt);
            let b_scaled: Vec<f32> = b_h.iter().map(|v| v * scale).collect();
            let (gb_sc, _) = pack_lora_words(&b_scaled, dt);

            for &batch in &[1usize, 4usize] {
                let x_h: Vec<f32> = (0..batch * in_dim)
                    .map(|i| ((i as f32) * 0.031).sin() * 0.6)
                    .collect();
                let y_init: Vec<f32> = (0..batch * out_dim)
                    .map(|i| ((i as f32) * 0.013).cos() * 0.5)
                    .collect();
                let mut ref_y = y_init.clone();
                let h_cpu = dubu_core::cpu_matvec_f32(&a_r, &x_h, r, in_dim, batch);
                let d_cpu = dubu_core::cpu_matvec_f32(&b_r, &h_cpu, out_dim, r, batch);
                for i in 0..ref_y.len() {
                    ref_y[i] += d_cpu[i] * scale;
                }

                let gx = dev.create_f32(&x_h);
                let gh = dev.empty_f32(batch * r);

                // Naive
                let gy_naive = dev.create_f32(&y_init);
                lora::lora_shrink(&dev, &ga, dt, &gx, &gh, batch, r, in_dim);
                lora::lora_expand_add(&dev, &gb, dt, &gh, &gy_naive, batch, out_dim, r, scale);
                assert!(
                    max_abs_diff(&dev.read_f32(&gy_naive).unwrap(), &ref_y) < tol,
                    "lora naive dt={dt:?} batch={batch}"
                );

                // ScaleFolded
                let gy_sf = dev.create_f32(&y_init);
                lora::lora_shrink(&dev, &ga, dt, &gx, &gh, batch, r, in_dim);
                lora::lora_expand_add(&dev, &gb_sc, dt, &gh, &gy_sf, batch, out_dim, r, 1.0);
                assert!(
                    max_abs_diff(&dev.read_f32(&gy_sf).unwrap(), &ref_y) < tol,
                    "lora scale_folded dt={dt:?} batch={batch}"
                );

                // FusedWave32
                let gy_fused = dev.create_f32(&y_init);
                lora::lora_fused_apply(
                    &dev, &ga, dt, &gb, dt, &gx, &gh, &gy_fused, batch, in_dim, out_dim, r, scale,
                );
                assert!(
                    max_abs_diff(&dev.read_f32(&gy_fused).unwrap(), &ref_y) < tol,
                    "lora fused dt={dt:?} batch={batch}"
                );
            }
        }

        // 2. Packed 3-target (QKV style) + Heterogeneous BGMV + Top-k MoE LoRA
        let dt = lora::LoraGpuDtype::F16;
        let in_dim = 128usize;
        let batch = 4usize;
        let r0 = 8usize;
        let r1 = 16usize;
        let r2 = 8usize;
        let o0 = 192usize;
        let o1 = 128usize;
        let o2 = 256usize;
        let a0: Vec<f32> = (0..r0 * in_dim)
            .map(|i| (i as f32 * 0.011).sin() * 0.2)
            .collect();
        let a1: Vec<f32> = (0..r1 * in_dim)
            .map(|i| (i as f32 * 0.017).cos() * 0.2)
            .collect();
        let a2: Vec<f32> = (0..r2 * in_dim)
            .map(|i| (i as f32 * 0.023).sin() * 0.2)
            .collect();
        let mut a_packed = a0.clone();
        a_packed.extend_from_slice(&a1);
        a_packed.extend_from_slice(&a2);
        let b0: Vec<f32> = (0..o0 * r0)
            .map(|i| (i as f32 * 0.013).cos() * 0.2)
            .collect();
        let b1: Vec<f32> = (0..o1 * r1)
            .map(|i| (i as f32 * 0.019).sin() * 0.2)
            .collect();
        let b2: Vec<f32> = (0..o2 * r2)
            .map(|i| (i as f32 * 0.029).cos() * 0.2)
            .collect();
        let x: Vec<f32> = (0..batch * in_dim)
            .map(|i| (i as f32 * 0.031).sin() * 0.5)
            .collect();

        let (g_ap, ap_r) = pack_lora_words(&a_packed, dt);
        let (g_b0, b0_r) = pack_lora_words(&b0, dt);
        let (g_b1, b1_r) = pack_lora_words(&b1, dt);
        let (g_b2, b2_r) = pack_lora_words(&b2, dt);
        let gx = dev.create_f32(&x);
        let gh_p = dev.empty_f32(batch * (r0 + r1 + r2));
        let gy0 = dev.zeros_f32(batch * o0);
        let gy1 = dev.zeros_f32(batch * o1);
        let gy2 = dev.zeros_f32(batch * o2);
        lora::lora_shrink(&dev, &g_ap, dt, &gx, &gh_p, batch, r0 + r1 + r2, in_dim);
        lora::lora_packed_expand_3(
            &dev, &g_b0, &g_b1, &g_b2, dt, &gh_p, &gy0, &gy1, &gy2, batch, o0, o1, o2, r0, r1, r2,
            1.25, 0.75, 0.5,
        );
        let a0_r = &ap_r[0..r0 * in_dim];
        let a1_r = &ap_r[r0 * in_dim..(r0 + r1) * in_dim];
        let a2_r = &ap_r[(r0 + r1) * in_dim..];
        let ref_y0: Vec<f32> = dubu_core::cpu_matvec_f32(
            &b0_r,
            &dubu_core::cpu_matvec_f32(a0_r, &x, r0, in_dim, batch),
            o0,
            r0,
            batch,
        )
        .into_iter()
        .map(|v| v * 1.25)
        .collect();
        let ref_y1: Vec<f32> = dubu_core::cpu_matvec_f32(
            &b1_r,
            &dubu_core::cpu_matvec_f32(a1_r, &x, r1, in_dim, batch),
            o1,
            r1,
            batch,
        )
        .into_iter()
        .map(|v| v * 0.75)
        .collect();
        let ref_y2: Vec<f32> = dubu_core::cpu_matvec_f32(
            &b2_r,
            &dubu_core::cpu_matvec_f32(a2_r, &x, r2, in_dim, batch),
            o2,
            r2,
            batch,
        )
        .into_iter()
        .map(|v| v * 0.5)
        .collect();
        assert!(max_abs_diff(&dev.read_f32(&gy0).unwrap(), &ref_y0) < 2e-2);
        assert!(max_abs_diff(&dev.read_f32(&gy1).unwrap(), &ref_y1) < 2e-2);
        assert!(max_abs_diff(&dev.read_f32(&gy2).unwrap(), &ref_y2) < 2e-2);

        // 3. Heterogeneous Punica BGMV across 4 slots (adapter0, base-only, adapter1, adapter0)
        let b0_bgm: Vec<f32> = (0..o1 * r0)
            .map(|i| (i as f32 * 0.015).cos() * 0.2)
            .collect();
        let (g_b0_bgm, b0_bgm_r) = pack_lora_words(&b0_bgm, dt);
        let _ = g_b0_bgm;
        let mut pool_a_raw = a0.clone();
        pool_a_raw.extend_from_slice(&a1);
        let mut pool_b_raw = b0_bgm.clone();
        pool_b_raw.extend_from_slice(&b1);
        let (g_pool_a, _) = pack_lora_words(&pool_a_raw, dt);
        let (g_pool_b, _) = pack_lora_words(&pool_b_raw, dt);
        let g_a_off = dev.create_u32(&[0, 0, (r0 * in_dim) as u32, 0]);
        let g_b_off = dev.create_u32(&[0, 0, (o1 * r0) as u32, 0]);
        let g_sr = dev.create_u32(&[r0 as u32, 0, r1 as u32, r0 as u32]);
        let g_sc = dev.create_f32(&[1.0, 0.0, 2.0, 0.5]);
        let gy_bgm = dev.zeros_f32(batch * o1);
        lora::lora_bgmv_batch(
            &dev, &g_pool_a, dt, &g_pool_b, dt, &gx, &gy_bgm, &g_a_off, &g_b_off, &g_sr, &g_sc,
            batch, in_dim, o1,
        );
        let got_bgm = dev.read_f32(&gy_bgm).unwrap();
        let r_s0 = dubu_core::cpu_matvec_f32(
            &b0_bgm_r,
            &dubu_core::cpu_matvec_f32(a0_r, &x[..in_dim], r0, in_dim, 1),
            o1,
            r0,
            1,
        );
        let r_s2: Vec<f32> = dubu_core::cpu_matvec_f32(
            &b1_r,
            &dubu_core::cpu_matvec_f32(a1_r, &x[2 * in_dim..3 * in_dim], r1, in_dim, 1),
            o1,
            r1,
            1,
        )
        .into_iter()
        .map(|v| v * 2.0)
        .collect();
        let r_s3: Vec<f32> = dubu_core::cpu_matvec_f32(
            &b0_bgm_r,
            &dubu_core::cpu_matvec_f32(a0_r, &x[3 * in_dim..4 * in_dim], r0, in_dim, 1),
            o1,
            r0,
            1,
        )
        .into_iter()
        .map(|v| v * 0.5)
        .collect();
        assert!(max_abs_diff(&got_bgm[..o1], &r_s0) < 2e-2);
        assert!(max_abs_diff(&got_bgm[o1..2 * o1], &vec![0.0; o1]) < 1e-6);
        assert!(max_abs_diff(&got_bgm[2 * o1..3 * o1], &r_s2) < 2e-2);
        assert!(max_abs_diff(&got_bgm[3 * o1..4 * o1], &r_s3) < 2e-2);

        // 4. MoE routed top-k fused LoRA (sum_weighted_out = true)
        let n_exp = 4usize;
        let k_used = 2usize;
        let r_m = 8usize;
        let moe_in = 64usize;
        let moe_out = 128usize;
        let a3d: Vec<f32> = (0..n_exp * r_m * moe_in)
            .map(|i| ((i as f32) * 0.017).sin() * 0.2)
            .collect();
        let b3d: Vec<f32> = (0..n_exp * moe_out * r_m)
            .map(|i| ((i as f32) * 0.023).cos() * 0.2)
            .collect();
        let (ga3, a3_r) = pack_lora_words(&a3d, dt);
        let (gb3, b3_r) = pack_lora_words(&b3d, dt);
        let x_m: Vec<f32> = (0..2 * moe_in)
            .map(|i| ((i as f32) * 0.04).sin() * 0.5)
            .collect();
        let t_idx = vec![1u32, 3, 0, 2];
        let t_w = vec![0.7f32, 0.3, 0.8, 0.2];
        let gx_m = dev.create_f32(&x_m);
        let gt_idx = dev.create_u32(&t_idx);
        let gt_w = dev.create_f32(&t_w);
        let gy_m = dev.zeros_f32(2 * moe_out);
        lora::lora_moe_topk_fused(
            &dev, &ga3, dt, &gb3, dt, &gx_m, &gt_idx, &gt_w, &gy_m, 2, moe_in, moe_out, r_m,
            k_used, 1.5, false, true,
        );
        let got_m = dev.read_f32(&gy_m).unwrap();
        let mut ref_m = vec![0.0f32; 2 * moe_out];
        for t in 0..2usize {
            for s in 0..k_used {
                let ex = t_idx[t * k_used + s] as usize;
                let w = t_w[t * k_used + s] * 1.5;
                let h_c = dubu_core::cpu_matvec_f32(
                    &a3_r[ex * r_m * moe_in..(ex + 1) * r_m * moe_in],
                    &x_m[t * moe_in..(t + 1) * moe_in],
                    r_m,
                    moe_in,
                    1,
                );
                let y_c = dubu_core::cpu_matvec_f32(
                    &b3_r[ex * moe_out * r_m..(ex + 1) * moe_out * r_m],
                    &h_c,
                    moe_out,
                    r_m,
                    1,
                );
                for c in 0..moe_out {
                    ref_m[t * moe_out + c] += y_c[c] * w;
                }
            }
        }
        assert!(max_abs_diff(&got_m, &ref_m) < 2e-2);

        // 5. Qwen4-35B dimension parity: Naive vs FusedWave32 vs BGMV
        for &(in_d, out_d, y_str) in &[
            (2048usize, 2048usize, 2048usize),
            (2048usize, 12288usize, 12352usize),
        ] {
            let r_q = 16usize;
            let a_q: Vec<f32> = (0..r_q * in_d)
                .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) * 0.004)
                .collect();
            let b_q: Vec<f32> = (0..out_d * r_q)
                .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.004)
                .collect();
            let x_q: Vec<f32> = (0..in_d)
                .map(|i| ((i as f32) * 0.017).sin() * 0.8)
                .collect();
            let y_base: Vec<f32> = (0..y_str)
                .map(|i| ((i as f32) * 0.023).cos() * 0.3)
                .collect();
            let (ga_q, _) = pack_lora_words(&a_q, lora::LoraGpuDtype::F16);
            let (gb_q, _) = pack_lora_words(&b_q, lora::LoraGpuDtype::F16);
            let gx_q = dev.create_f32(&x_q);
            let gh_q = dev.empty_f32(r_q);

            let gy_naive = dev.create_f32(&y_base);
            lora::lora_shrink(
                &dev,
                &ga_q,
                lora::LoraGpuDtype::F16,
                &gx_q,
                &gh_q,
                1,
                r_q,
                in_d,
            );
            lora::lora_expand_add_strided(
                &dev,
                &gb_q,
                lora::LoraGpuDtype::F16,
                &gh_q,
                &gy_naive,
                1,
                out_d,
                y_str,
                r_q,
                0,
                r_q,
                2.0,
            );
            let ref_naive = dev.read_f32(&gy_naive).unwrap();

            let gy_fused = dev.create_f32(&y_base);
            lora::lora_fused_apply_y_strided(
                &dev,
                &ga_q,
                lora::LoraGpuDtype::F16,
                &gb_q,
                lora::LoraGpuDtype::F16,
                &gx_q,
                &gh_q,
                &gy_fused,
                1,
                in_d,
                out_d,
                y_str,
                r_q,
                2.0,
            );
            let diff_fused = max_abs_diff(&dev.read_f32(&gy_fused).unwrap(), &ref_naive);
            assert!(
                diff_fused < 1e-4,
                "qwen4 dims naive vs fused in={in_d} out={out_d}: diff={diff_fused}"
            );

            let gy_bgm = dev.create_f32(&y_base);
            let g0 = dev.create_u32(&[0u32]);
            let gr_q = dev.create_u32(&[r_q as u32]);
            let gs_q = dev.create_f32(&[2.0f32]);
            lora::lora_bgmv_batch_y_strided(
                &dev,
                &ga_q,
                lora::LoraGpuDtype::F16,
                &gb_q,
                lora::LoraGpuDtype::F16,
                &gx_q,
                &gy_bgm,
                &g0,
                &g0,
                &gr_q,
                &gs_q,
                1,
                in_d,
                out_d,
                y_str,
            );
            let diff_bgm = max_abs_diff(&dev.read_f32(&gy_bgm).unwrap(), &ref_naive);
            assert!(
                diff_bgm < 1e-4,
                "qwen4 dims naive vs bgmv in={in_d} out={out_d}: diff={diff_bgm}"
            );
        }
    }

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
            let rep = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
            let mut deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(
                    &rep,
                    r,
                    &mut deq[r * cols..(r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            let gx = dev.create_f32(&x_orig);
            let gx_rot = dev.empty_f32(cols);
            uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, cols);
            let gout = dev.empty_f32(rows);
            uma_quant_kernels::gemv_uprog24_full(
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
            let cpu = dubu_core::cpu_matvec_f32(&deq, &x_orig, rows, cols, 1);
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
            let cpu = dubu_core::cpu_matvec_f32(&w, &x, rows, cols, 1);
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
                    dequantize_row(DType::Q8_0, &row_b, &mut deq[r * cols..(r + 1) * cols])
                        .unwrap();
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
                &dev, &g_qs, &g_sc, &u_qs, &u_sc, &gx, &gout, rows, cols, qs_str, sc_str, alpha,
                limit,
            );
            let got = dev.read_f32(&gout).unwrap();
            let g_cpu = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
            let u_cpu = dubu_core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);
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

    #[test]
    fn gpu_qsa_radix_topk_and_sparse_attn_split_parity() {
        let dev = test_device();
        let ratio = 4usize;
        let n_top = 512usize;

        for np in [513usize, 1100usize] {
            let batch = 2usize;
            let start_pos = np * ratio;
            let max_sel = n_top * ratio + ratio + 8;
            let mut scores = vec![-1.0e30f32; batch * np];
            for b in 0..batch {
                for p in 0..np {
                    if b == 0 && p + 3 >= np {
                        continue;
                    }
                    let v = match p % 17 {
                        0 => 0.0f32,
                        1 => -0.0f32,
                        2 => -1.5f32,
                        3 => 3.25f32, // force ties
                        _ => (((p * 37 + b * 13) % 251) as f32 - 120.0) * 0.05,
                    };
                    scores[b * np + p] = v;
                }
            }
            let g_scores = dev.create_f32(&scores);
            let g_pos = dev.empty_u32(batch * max_sel);
            let g_cnt = dev.empty_u32(batch);
            indexer::qsa_select_topk_blocks(
                &dev, &g_scores, &g_pos, &g_cnt, batch, start_pos, np, n_top, ratio, max_sel,
            );
            let got_pos = dev.read_u32(&g_pos).unwrap();
            let got_cnt = dev.read_u32(&g_cnt).unwrap();
            let tail_start = np * ratio;
            for b in 0..batch {
                let pos_q = start_pos + b;
                let row_sc = &scores[b * np..(b + 1) * np];
                let mut exp = Vec::new();
                for p in indexer::select_top_k_indices(row_sc, n_top) {
                    for r in 0..ratio {
                        let pi = p * ratio + r;
                        if pi <= pos_q {
                            exp.push(pi as u32);
                        }
                    }
                }
                for pi in tail_start..=pos_q {
                    if !exp.contains(&(pi as u32)) {
                        exp.push(pi as u32);
                    }
                }
                exp.truncate(max_sel);
                exp.sort_unstable();
                let c = got_cnt[b] as usize;
                let mut act = got_pos[b * max_sel..b * max_sel + c].to_vec();
                act.sort_unstable();
                assert_eq!(act, exp, "radix topk mismatch np={np} batch={b}");
            }
        }

        // Wave32 split-K GQA4 sparse_flash_attention_with_split at hd=256, max_sel >= 128
        let nh = 16usize;
        let nkv = 2usize;
        let hd = 256usize;
        let seq_len = 256usize;
        let count = 200usize;
        let rs = (hd / 32) * 9;
        let q: Vec<f32> = (0..nh * hd)
            .map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let k: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| (((i * 23 + 3) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let v: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| (((i * 29 + 11) % 53) as f32 - 26.0) * 0.03)
            .collect();
        let pack_q8 = |src: &[f32]| -> Vec<u32> {
            let total_rows = src.len() / hd;
            let mut out = vec![0u32; total_rows * rs];
            for r in 0..total_rows {
                let row_in = &src[r * hd..(r + 1) * hd];
                let row_out = &mut out[r * rs..(r + 1) * rs];
                for sub in 0..(hd / 32) {
                    let s = &row_in[sub * 32..(sub + 1) * 32];
                    let mx = s.iter().copied().fold(0.0f32, |a, b| a.max(b.abs()));
                    let d = mx / 127.0;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    row_out[sub * 9] = half::f16::from_f32(d).to_bits() as u32;
                    for w in 0..8 {
                        let b0 = ((s[w * 4] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                        let b1 =
                            ((s[w * 4 + 1] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                        let b2 =
                            ((s[w * 4 + 2] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                        let b3 =
                            ((s[w * 4 + 3] * inv).round().clamp(-127.0, 127.0) as i32 as i8) as u8;
                        row_out[sub * 9 + 1 + w] = u32::from_le_bytes([b0, b1, b2, b3]);
                    }
                }
            }
            out
        };
        let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
        let sel: Vec<u32> = (0..count).map(|i| ((i * 37) % seq_len) as u32).collect();
        let gq = dev.create_f32(&q);
        let gk = dev.create_u32(&pack_q8(&k));
        let gv = dev.create_u32(&pack_q8(&v));
        let gbt = dev.create_u32(&bt);
        let gsel = dev.create_u32(&sel);
        let gcnt = dev.create_u32(&[count as u32]);
        let gsplit = dev.empty_f32(nh * 16 * (hd + 2));
        let gout = dev.empty_f32(nh * hd);
        attention::sparse_flash_attention_with_split(
            &dev,
            &gq,
            &gbt,
            &gk,
            &gv,
            &gsel,
            &gcnt,
            &gout,
            Some(&gsplit),
            1,
            nh,
            nkv,
            1,
            hd,
            16,
            rs,
            count,
            true,
            attention::AttnConfig::standard(hd),
        );
        let got = dev.read_f32(&gout).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = nh / nkv;
        for h in 0..nh {
            let kvh = h / gqa;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut sc = Vec::with_capacity(count);
            for &t in &sel {
                let kh = &k[(t as usize * nkv + kvh) * hd..];
                let d: f32 = qh.iter().zip(kh.iter()).take(hd).map(|(a, b)| a * b).sum();
                sc.push(d * scale);
            }
            let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
            let sum_e: f32 = ex.iter().sum();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for (i, &t) in sel.iter().enumerate() {
                    acc += ex[i] * v[(t as usize * nkv + kvh) * hd + d];
                }
                let ref_v = acc / sum_e;
                let diff = (got[h * hd + d] - ref_v).abs();
                assert!(
                    diff < 0.08,
                    "split sparse attn mismatch h={h} d={d} diff={diff}"
                );
            }
        }
    }

    #[test]
    fn gpu_gemv_q8_0_q8_1_small_batch_and_sparse_split_parity() {
        let dev = test_device();
        if !dev.supports_f16 {
            return;
        }

        // 1. gemv_q8_0_q8_1_small_batch across B = 2, 3, 4
        let rows = 128usize;
        let cols = 256usize;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 29 + 7) % 83) as f32 - 41.0) * 0.01)
            .collect();
        let mut raw = Vec::new();
        let mut w_deq = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let rb = quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap();
            dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
            raw.extend_from_slice(&rb);
        }
        let rep = dubu_core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
        let g_qs = dev.create_u32_from_vec_u8(rep.qs);
        let g_sc = dev.create_u32_from_vec_u8(rep.scales);

        for &batch in &[2usize, 3, 4] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.025)
                .collect();
            let gx = dev.create_f32(&x);
            let gx_qs = dev.empty_u32((batch * cols / 4).max(4));
            let gx_sc = dev.empty_f32((batch * cols / 32).max(1));
            let gout = dev.empty_f32(batch * rows);
            gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, cols);
            gemv::gemv_q8_0_q8_1_small_batch(
                &dev,
                &g_qs,
                &g_sc,
                &gx_qs,
                &gx_sc,
                &gout,
                rows,
                cols,
                rep.qs_row_stride_u32 as usize,
                rep.scales_per_row_u32 as usize,
                batch,
            );
            let got = dev.read_f32(&gout).unwrap();
            let ref_y = dubu_core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
            let diff = max_abs_diff(&got, &ref_y);
            assert!(diff < 0.06, "small_batch Q8_0xQ8_1 B={batch} diff={diff}");
        }

        // 2. sparse_flash_attention_with_split at B = 3 (both kv_q8 = false and true)
        let batch = 3usize;
        let nh = 8usize;
        let nkv = 2usize;
        let hd = 256usize;
        let seq_len = 256usize;
        let max_sel = 160usize;
        let counts = [140usize, 152, 160];
        let q: Vec<f32> = (0..batch * nh * hd)
            .map(|i| ((i as f32) * 0.031).sin() * 0.45)
            .collect();
        let k: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.027).cos() * 0.45)
            .collect();
        let v: Vec<f32> = (0..seq_len * nkv * hd)
            .map(|i| ((i as f32) * 0.019).sin() * 0.45)
            .collect();
        let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
        let mut sel = vec![0u32; batch * max_sel];
        for (b, &cnt) in counts.iter().enumerate() {
            for i in 0..cnt {
                sel[b * max_sel + i] = ((i * 13 + b * 7) % (seq_len - 16 + b)) as u32;
            }
        }
        let cnt_u32: Vec<u32> = counts.iter().map(|&c| c as u32).collect();
        let gq = dev.create_f32(&q);
        let gbt = dev.create_u32(&bt);
        let gsel = dev.create_u32(&sel);
        let gcnt = dev.create_u32(&cnt_u32);
        let gsplit = dev.empty_f32(batch * nh * 16 * (hd + 2));
        let gout = dev.empty_f32(batch * nh * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let gqa = nh / nkv;

        let pack_f16 = |src: &[f32]| -> Vec<u32> {
            src.as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    let lo = half::f16::from_f32(c[0]).to_bits() as u32;
                    let hi = half::f16::from_f32(c[1]).to_bits() as u32;
                    lo | (hi << 16)
                })
                .collect()
        };
        let rs_f16 = hd / 2;
        let gk_f16 = dev.create_u32(&pack_f16(&k));
        let gv_f16 = dev.create_u32(&pack_f16(&v));
        attention::sparse_flash_attention_with_split(
            &dev,
            &gq,
            &gbt,
            &gk_f16,
            &gv_f16,
            &gsel,
            &gcnt,
            &gout,
            Some(&gsplit),
            batch,
            nh,
            nkv,
            1,
            hd,
            16,
            rs_f16,
            max_sel,
            false,
            attention::AttnConfig::standard(hd),
        );
        let got_f16 = dev.read_f32(&gout).unwrap();
        for (b, &cnt) in counts.iter().enumerate() {
            for h in 0..nh {
                let kvh = h / gqa;
                let qh = &q[(b * nh + h) * hd..(b * nh + h + 1) * hd];
                let sel_b = &sel[b * max_sel..b * max_sel + cnt];
                let mut sc = Vec::with_capacity(cnt);
                for &t in sel_b {
                    let kh = &k[(t as usize * nkv + kvh) * hd..];
                    let d: f32 = qh.iter().zip(kh.iter()).take(hd).map(|(a, x)| a * x).sum();
                    sc.push(d * scale);
                }
                let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let ex: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let sum_e: f32 = ex.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for (i, &t) in sel_b.iter().enumerate() {
                        acc += ex[i] * v[(t as usize * nkv + kvh) * hd + d];
                    }
                    let ref_v = acc / sum_e;
                    let diff = (got_f16[(b * nh + h) * hd + d] - ref_v).abs();
                    assert!(
                        diff < 2e-3,
                        "split sparse attn B=3 f16 b={b} h={h} d={d} diff={diff}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_hy4_flash_kernels_parity() {
        let dev = test_device();
        let eps = 1e-6f32;

        // 1. hy4_hc_mix_params + hy4_hc_post_add
        {
            let batch = 3usize;
            let hc = 4usize;
            let h = 64usize;
            let mixes: Vec<f32> = (0..batch * 2 * hc)
                .map(|i| ((i as f32) * 0.37).sin() * 1.2)
                .collect();
            let scale = [0.75f32, 1.15f32];
            let base: Vec<f32> = (0..2 * hc).map(|i| ((i as f32) - 3.5) * 0.1).collect();
            let block_out: Vec<f32> = (0..batch * h).map(|i| ((i as f32) * 0.05).cos()).collect();
            let streams: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.03).sin())
                .collect();

            let g_mix = dev.create_f32(&mixes);
            let g_sc = dev.create_f32(&scale);
            let g_base = dev.create_f32(&base);
            let g_pre = dev.empty_f32(batch * hc);
            let g_post = dev.empty_f32(batch * hc);
            let g_bout = dev.create_f32(&block_out);
            let mut g_str = dev.create_f32(&streams);

            hyperconn::hy4_hc_mix_params(
                &dev,
                &g_mix,
                &g_sc,
                &g_base,
                &g_pre,
                Some(&g_post),
                batch,
                hc,
                eps,
                2.0,
            );
            hyperconn::hy4_hc_post_add(&dev, &g_bout, &g_post, &mut g_str, batch, hc, h);

            let got_pre = dev.read_f32(&g_pre).unwrap();
            let got_post = dev.read_f32(&g_post).unwrap();
            let got_str = dev.read_f32(&g_str).unwrap();
            for t in 0..batch {
                for s in 0..hc {
                    let rp =
                        1.0 / (1.0 + (-(mixes[t * 2 * hc + s] * scale[0] + base[s])).exp()) + eps;
                    let rq = 2.0
                        / (1.0 + (-(mixes[t * 2 * hc + hc + s] * scale[1] + base[hc + s])).exp())
                        + eps;
                    assert!((got_pre[t * hc + s] - rp).abs() < 1e-5);
                    assert!((got_post[t * hc + s] - rq).abs() < 1e-5);
                    for d in 0..h {
                        let ref_v = streams[(t * hc + s) * h + d] + block_out[t * h + d] * rq;
                        assert!((got_str[(t * hc + s) * h + d] - ref_v).abs() < 1e-5);
                    }
                }
            }
        }

        // 2. hy4_engram_norm_rows + hy4_engram_gate_delta_add
        {
            let eng_eps = 1.1920929e-7f32;
            let batch = 2usize;
            let n_cols = 4usize;
            let head_dim = 16usize;
            let hc = 4usize;
            let h = 64usize;
            let rows: Vec<f32> = (0..batch * n_cols * head_dim)
                .map(|i| ((i as f32) * 0.13).sin())
                .collect();
            let lnorm: Vec<f32> = (0..n_cols * head_dim)
                .map(|i| 0.5 + 0.02 * (i as f32))
                .collect();
            let valid = [1.0f32, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
            let g_rows = dev.create_f32(&rows);
            let g_lnorm = dev.create_f32(&lnorm);
            let g_valid = dev.create_f32(&valid);
            let g_norm_out = dev.empty_f32(batch * n_cols * head_dim);
            hyperconn::hy4_engram_norm_rows(
                &dev,
                &g_rows,
                &g_lnorm,
                &g_valid,
                &g_norm_out,
                batch,
                n_cols,
                head_dim,
            );
            let got_nr = dev.read_f32(&g_norm_out).unwrap();
            for b in 0..batch {
                for c in 0..n_cols {
                    let row = &rows[(b * n_cols + c) * head_dim..(b * n_cols + c + 1) * head_dim];
                    let ss: f32 = row.iter().map(|v| v * v).sum();
                    let inv = 1.0 / (ss / head_dim as f32 + eng_eps).sqrt();
                    for d in 0..head_dim {
                        let ref_v = row[d] * inv * lnorm[c * head_dim + d] * valid[b * n_cols + c];
                        assert!(
                            (got_nr[(b * n_cols + c) * head_dim + d] - ref_v).abs() < 1e-5,
                            "engram_norm_rows"
                        );
                    }
                }
            }

            let streams: Vec<f32> = (0..batch * hc * h)
                .map(|i| ((i as f32) * 0.07).cos())
                .collect();
            let kv: Vec<f32> = (0..batch * (hc + 1) * h)
                .map(|i| ((i as f32) * 0.09).sin())
                .collect();
            let kv_bias: Vec<f32> = (0..(hc + 1) * h)
                .map(|i| ((i as f32) * 0.02).sin())
                .collect();
            let egate: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.05).cos()).collect();
            let pre_gamma: Vec<f32> = (0..h).map(|i| 0.8 + (i as f32) * 0.005).collect();
            let hc_scale: Vec<f32> = (0..hc * h).map(|i| ((i as f32) * 0.03).sin()).collect();
            let mut g_str = dev.create_f32(&streams);
            hyperconn::hy4_engram_gate_delta_add(
                &dev,
                &mut g_str,
                &dev.create_f32(&kv),
                &dev.create_f32(&kv_bias),
                &dev.create_f32(&egate),
                &dev.create_f32(&pre_gamma),
                &dev.create_f32(&hc_scale),
                &g_valid,
                batch,
                hc,
                h,
                n_cols,
            );
            let got_str = dev.read_f32(&g_str).unwrap();
            let inv_sh = 1.0 / (h as f32).sqrt();
            for b in 0..batch {
                let any_v: f32 = valid[b * n_cols..(b + 1) * n_cols].iter().sum();
                let vb: Vec<f32> = (0..h)
                    .map(|d| kv[b * (hc + 1) * h + hc * h + d] + kv_bias[hc * h + d])
                    .collect();
                let vss: f32 = vb.iter().map(|v| v * v).sum();
                let vinv = 1.0 / (vss / h as f32 + eng_eps).sqrt();
                for s in 0..hc {
                    let x = &streams[(b * hc + s) * h..(b * hc + s + 1) * h];
                    let xss: f32 = x.iter().map(|v| v * v).sum();
                    let xinv = 1.0 / (xss / h as f32 + eng_eps).sqrt();
                    let k: Vec<f32> = (0..h)
                        .map(|d| kv[b * (hc + 1) * h + s * h + d] + kv_bias[s * h + d])
                        .collect();
                    let kss: f32 = k.iter().map(|v| v * v).sum();
                    let kinv = 1.0 / (kss / h as f32 + eng_eps).sqrt();
                    let dot: f32 = (0..h)
                        .map(|d| (x[d] * xinv) * (k[d] * kinv) * egate[s * h + d])
                        .sum::<f32>()
                        * inv_sh;
                    let mag = dot.abs().max(1e-6).sqrt();
                    let g = 1.0 / (1.0 + (-(mag * if dot < 0.0 { -1.0 } else { 1.0 })).exp());
                    for d in 0..h {
                        let sig = vb[d] * vinv * pre_gamma[d];
                        let delta = if any_v > 0.0 {
                            sig * (g + hc_scale[s * h + d])
                        } else {
                            0.0
                        };
                        assert!(
                            (got_str[(b * hc + s) * h + d] - (x[d] + delta)).abs() < 1e-4,
                            "engram_gate_delta b={b} s={s} d={d}"
                        );
                    }
                }
            }
        }

        // 3. hy4_kpool_finalize + hy4_lightning_score_pools + hy4_select_topk_blocks
        {
            let kp = 4usize;
            let idx_dim = 64usize;
            let rot_dim = 32usize;
            let rope_off = 32usize;
            let theta = 10000.0f32;
            let n_pools = 3usize;
            let raw_toks = n_pools * kp + 2usize; // 14 tokens -> tail is [12, 13]
            let ik_raw: Vec<f32> = (0..raw_toks * 2 * idx_dim)
                .map(|i| ((i as f32) * 0.11).sin())
                .collect();
            let ape: Vec<f32> = (0..kp * idx_dim)
                .map(|i| ((i as f32) * 0.07).cos() * 0.5)
                .collect();
            let norm_w: Vec<f32> = (0..idx_dim).map(|i| 0.75 + (i as f32) * 0.01).collect();
            let g_raw = dev.create_f32(&ik_raw);
            let g_ape = dev.create_f32(&ape);
            let g_nw = dev.create_f32(&norm_w);
            let g_pool = dev.empty_f32(n_pools * idx_dim);
            indexer::hy4_kpool_finalize(
                &dev, &g_raw, &g_ape, &g_nw, &g_pool, 0, n_pools, kp, idx_dim, rot_dim, rope_off,
                theta, eps, false,
            );
            let got_pool = dev.read_f32(&g_pool).unwrap();
            let mut ref_pool = vec![0.0f32; n_pools * idx_dim];
            for p in 0..n_pools {
                let mut tmp = vec![0.0f32; idx_dim];
                for d in 0..idx_dim {
                    let mut exps = Vec::with_capacity(kp);
                    let mut mx = f32::NEG_INFINITY;
                    for m in 0..kp {
                        let lg =
                            ik_raw[(p * kp + m) * 2 * idx_dim + idx_dim + d] + ape[m * idx_dim + d];
                        mx = mx.max(lg);
                        exps.push(lg);
                    }
                    let mut s_ex = 0.0f32;
                    let mut w_v = 0.0f32;
                    for m in 0..kp {
                        let e = (exps[m] - mx).exp();
                        s_ex += e;
                        w_v += e * ik_raw[(p * kp + m) * 2 * idx_dim + d];
                    }
                    tmp[d] = w_v / s_ex;
                }
                let ss: f32 = tmp.iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
                for d in 0..idx_dim {
                    tmp[d] = tmp[d] * inv * norm_w[d];
                }
                let pos = (p * kp) as f32;
                for pair in 0..(rot_dim / 2) {
                    let freq = theta.powf(-2.0 * pair as f32 / rot_dim as f32);
                    let ang = pos * freq;
                    let (sa, ca) = ang.sin_cos();
                    let d0 = rope_off + 2 * pair;
                    let d1 = d0 + 1;
                    let v0 = tmp[d0];
                    let v1 = tmp[d1];
                    tmp[d0] = v0 * ca - v1 * sa;
                    tmp[d1] = v0 * sa + v1 * ca;
                }
                ref_pool[p * idx_dim..(p + 1) * idx_dim].copy_from_slice(&tmp);
            }
            assert!(
                max_abs_diff(&got_pool, &ref_pool) < 1e-4,
                "hy4_kpool_finalize diff"
            );

            // Score + TopK selection with tail_at_my_pool=true for pos_start=12, batch=2 (pos 12 and 13)
            let batch = 2usize;
            let n_ih = 4usize;
            let iq: Vec<f32> = (0..batch * n_ih * idx_dim)
                .map(|i| ((i as f32) * 0.17).sin())
                .collect();
            let iw: Vec<f32> = vec![0.4f32; batch * n_ih];
            let g_sc = dev.empty_f32(batch * n_pools);
            indexer::hy4_lightning_score_pools(
                &dev,
                &dev.create_f32(&iq),
                &g_pool,
                &dev.create_f32(&iw),
                &g_sc,
                batch,
                12,
                n_ih,
                idx_dim,
                n_pools,
                kp,
            );
            let max_sel = 2 * kp + kp;
            let g_spos = dev.empty_u32(batch * max_sel);
            let g_scnt = dev.empty_u32(batch);
            indexer::hy4_select_topk_blocks(
                &dev, &g_sc, &g_spos, &g_scnt, batch, 12, n_pools, 2, kp, max_sel,
            );
            let cnts = dev.read_u32(&g_scnt).unwrap();
            let spos = dev.read_u32(&g_spos).unwrap();
            assert_eq!(cnts[0], 9); // 2*4 + 1 (pos 12 tail)
            assert_eq!(cnts[1], 10); // 2*4 + 2 (pos 12..=13 tail)
            assert_eq!(spos[max_sel + 8..max_sel + 10], [12u32, 13u32]);
        }

        // 4. flash_attention_mla_absorbed + sparse_flash_attention_mla_absorbed (576->512 GQA4 Split-KV & generic)
        {
            let nh = 8usize;
            let kd = 576usize;
            let vd = 512usize;
            let seq_len = 96usize;
            let q: Vec<f32> = (0..nh * kd)
                .map(|i| ((i as f32) * 0.023).sin() * 0.3)
                .collect();
            let k: Vec<f32> = (0..seq_len * kd)
                .map(|i| ((i as f32) * 0.019).cos() * 0.3)
                .collect();
            let sinks: Vec<f32> = (0..nh).map(|i| (i as f32) * 0.05 - 0.1).collect();
            let bt: Vec<u32> = (0..(seq_len / 16) as u32).collect();
            let k_f16: Vec<u32> = k
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    (half::f16::from_f32(c[0]).to_bits() as u32)
                        | ((half::f16::from_f32(c[1]).to_bits() as u32) << 16)
                })
                .collect();
            let g_q = dev.create_f32(&q);
            let g_bt = dev.create_u32(&bt);
            let g_k = dev.create_u32(&k_f16);
            let g_sinks = dev.create_f32(&sinks);
            let g_split = dev.empty_f32(nh * 16 * (vd + 2));
            let g_out = dev.empty_f32(nh * vd);
            let scale = 1.0 / (256.0f32).sqrt();
            attention::flash_attention_mla_absorbed(
                &dev,
                &g_q,
                &g_bt,
                &g_k,
                &g_out,
                Some(&g_split),
                seq_len - 1,
                1,
                nh,
                kd,
                vd,
                16,
                kd / 2,
                false,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: Some(&g_sinks),
                },
            );
            let got = dev.read_f32(&g_out).unwrap();
            for h in 0..nh {
                let qh = &q[h * kd..(h + 1) * kd];
                let mut mx = sinks[h];
                let mut scores = Vec::with_capacity(seq_len);
                for t in 0..seq_len {
                    let s: f32 = qh
                        .iter()
                        .zip(&k[t * kd..(t + 1) * kd])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale;
                    mx = mx.max(s);
                    scores.push(s);
                }
                let mut l = (sinks[h] - mx).exp();
                let mut acc = vec![0.0f32; vd];
                for t in 0..seq_len {
                    let p = (scores[t] - mx).exp();
                    l += p;
                    for d in 0..vd {
                        acc[d] += p * k[t * kd + d];
                    }
                }
                for d in 0..vd {
                    let ref_v = acc[d] / l;
                    assert!(
                        (got[h * vd + d] - ref_v).abs() < 2e-3,
                        "mla_576 dense h={h} d={d}"
                    );
                }
            }

            // 4b. GQA4 direct_out prefill path (batch = 6) dense + sparse
            let batch_pf = 6usize;
            let q_pf: Vec<f32> = (0..batch_pf * nh * kd)
                .map(|i| ((i as f32) * 0.017).sin() * 0.25)
                .collect();
            let g_q_pf = dev.create_f32(&q_pf);
            let g_out_pf = dev.empty_f32(batch_pf * nh * vd);
            attention::flash_attention_mla_absorbed(
                &dev,
                &g_q_pf,
                &g_bt,
                &g_k,
                &g_out_pf,
                None,
                seq_len - batch_pf,
                batch_pf,
                nh,
                kd,
                vd,
                16,
                kd / 2,
                false,
                attention::AttnConfig {
                    scale,
                    window_size: 0,
                    sinks: Some(&g_sinks),
                },
            );
            let got_pf = dev.read_f32(&g_out_pf).unwrap();
            for t in 0..batch_pf {
                let pq = seq_len - batch_pf + t;
                for h in 0..nh {
                    let qh = &q_pf[(t * nh + h) * kd..(t * nh + h + 1) * kd];
                    let mut mx = sinks[h];
                    let mut scores = Vec::with_capacity(pq + 1);
                    for kv_t in 0..=pq {
                        let s: f32 = qh
                            .iter()
                            .zip(&k[kv_t * kd..(kv_t + 1) * kd])
                            .map(|(a, b)| a * b)
                            .sum::<f32>()
                            * scale;
                        mx = mx.max(s);
                        scores.push(s);
                    }
                    let mut l = (sinks[h] - mx).exp();
                    let mut acc = vec![0.0f32; vd];
                    for kv_t in 0..=pq {
                        let p = (scores[kv_t] - mx).exp();
                        l += p;
                        for d in 0..vd {
                            acc[d] += p * k[kv_t * kd + d];
                        }
                    }
                    for d in (0..vd).step_by(31) {
                        let ref_v = acc[d] / l;
                        assert!(
                            (got_pf[(t * nh + h) * vd + d] - ref_v).abs() < 2e-3,
                            "mla_576 prefill direct_out t={t} h={h} d={d}"
                        );
                    }
                }
            }
        }

        // 5. batched_head_gemv_q8_0 (batch=1 multi-row f32 & batch=10 tile8)
        {
            let nh = 4usize;
            let rph = 19usize;
            let cph = 192usize;
            let total_rows = nh * rph;
            let wf: Vec<f32> = (0..total_rows * cph)
                .map(|i| (((i * 19 + 7) % 73) as f32 - 36.0) * 0.025)
                .collect();
            let mut raw = Vec::new();
            let mut w_deq = vec![0.0f32; total_rows * cph];
            for r in 0..total_rows {
                let rb = quantize_q8_0_row(&wf[r * cph..(r + 1) * cph]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cph..(r + 1) * cph]).unwrap();
                raw.extend_from_slice(&rb);
            }
            let rep = repack_q8_0(&raw, total_rows, cph).unwrap();
            let g_qs = dev.create_u32(&rep.qs);
            let g_sc = dev.create_u32(&rep.scales);
            for batch in [1usize, 10usize] {
                let x: Vec<f32> = (0..batch * nh * cph)
                    .map(|i| (((i * 29 + 3) % 61) as f32 - 30.0) * 0.03)
                    .collect();
                let gx = dev.create_f32(&x);
                let g_xq = dev.empty_u32((batch * nh * (cph / 4)).next_multiple_of(4));
                let g_xs = dev.empty_f32(batch * nh * (cph / 32));
                let gout = dev.empty_f32(batch * nh * rph);
                gemv::batched_head_gemv_q8_0(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &gx,
                    &g_xq,
                    &g_xs,
                    &gout,
                    batch,
                    nh,
                    rph,
                    cph,
                    rph,
                    cph / 4,
                    rep.scales_per_row_u32,
                );
                let got = dev.read_f32(&gout).unwrap();
                for t in 0..batch {
                    for h in 0..nh {
                        for r in 0..rph {
                            let wr = &w_deq[(h * rph + r) * cph..(h * rph + r + 1) * cph];
                            let xr = &x[(t * nh + h) * cph..(t * nh + h + 1) * cph];
                            let exp: f32 = wr.iter().zip(xr).map(|(a, b)| a * b).sum();
                            let diff = (got[(t * nh + h) * rph + r] - exp).abs();
                            let tol = if batch == 1 { 1e-3 } else { 5e-2 };
                            assert!(
                                diff < tol,
                                "batched_head_gemv b={batch} t={t} h={h} r={r} diff={diff}"
                            );
                        }
                    }
                }
            }
        }

        // 6. GgmlRaw Q4_K / Q6_K vectorized decode + split-slot Stage 2 + 8-token grouped prefill
        {
            let h = 512usize;
            let d_ff = 512usize;
            let n_exp = 32usize;
            let k_used = 16usize;
            let clamp_limit = 10.0f32;
            let bytes_to_u32 = |b: &[u8]| -> Vec<u32> {
                b.chunks(4)
                    .map(|c| {
                        let mut a = [0u8; 4];
                        a[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(a)
                    })
                    .collect()
            };
            let mut g_bytes = Vec::new();
            let mut u_bytes = Vec::new();
            let mut g_deq = vec![0.0f32; n_exp * d_ff * h];
            let mut u_deq = vec![0.0f32; n_exp * d_ff * h];
            for r in 0..(n_exp * d_ff) {
                let vg: Vec<f32> = (0..h)
                    .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                    .collect();
                let vu: Vec<f32> = (0..h)
                    .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                    .collect();
                let rg = quantize_q4_k_row(&vg).unwrap();
                let ru = quantize_q4_k_row(&vu).unwrap();
                dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * h..(r + 1) * h]).unwrap();
                dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * h..(r + 1) * h]).unwrap();
                g_bytes.extend_from_slice(&rg);
                u_bytes.extend_from_slice(&ru);
            }
            // Build deterministic Q6_K down tensor (210B/block -> 420B/row, u32-aligned when blocks=2).
            let blk6 = DType::Q6_K.block_bytes();
            let d_blocks = d_ff / 256;
            let mut d_bytes = vec![0u8; n_exp * h * d_blocks * blk6];
            let d_scale_bits = f32_to_f16_bits(0.02);
            for ex in 0..n_exp {
                for row in 0..h {
                    for b in 0..d_blocks {
                        let off = ((ex * h + row) * d_blocks + b) * blk6;
                        for i in 0..192 {
                            d_bytes[off + i] = ((ex * 31 + row * 7 + b * 19 + i * 3) & 0xFF) as u8;
                        }
                        for i in 0..16 {
                            let s = (((ex + row + b + i) % 13) as i8) - 6;
                            d_bytes[off + 192 + i] = s as u8;
                        }
                        d_bytes[off + 208..off + 210].copy_from_slice(&d_scale_bits.to_le_bytes());
                    }
                }
            }
            let d_row_bytes = d_blocks * blk6;
            let mut d_deq = vec![0.0f32; n_exp * h * d_ff];
            for r in 0..(n_exp * h) {
                dequantize_row(
                    DType::Q6_K,
                    &d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes],
                    &mut d_deq[r * d_ff..(r + 1) * d_ff],
                )
                .unwrap();
            }

            let gg_raw = dev.create_u32(&bytes_to_u32(&g_bytes));
            let gu_raw = dev.create_u32(&bytes_to_u32(&u_bytes));
            let gd_raw = dev.create_u32(&bytes_to_u32(&d_bytes));

            for batch in [1usize, 12usize] {
                let x: Vec<f32> = (0..batch * h)
                    .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04)
                    .collect();
                let mut top_idx = Vec::with_capacity(batch * k_used);
                let mut top_w = Vec::with_capacity(batch * k_used);
                for t in 0..batch {
                    for s in 0..k_used {
                        top_idx.push(((t * 3 + s * 2) % n_exp) as u32);
                        top_w.push(0.05 + 0.01 * (s as f32));
                    }
                }
                let gx = dev.create_f32(&x);
                let gti = dev.create_u32(&top_idx);
                let gtw = dev.create_f32(&top_w);
                let gout = dev.empty_f32(batch * h);

                if batch == 1 {
                    let gact = dev.empty_f32(batch * k_used * d_ff);
                    let gslot = dev.empty_f32(batch * k_used * h);
                    moe::moe_stage1_ggml_raw_clamped(
                        &dev,
                        &gg_raw,
                        DType::Q4_K,
                        &gu_raw,
                        DType::Q4_K,
                        &gx,
                        &gti,
                        &gact,
                        batch,
                        h,
                        d_ff,
                        k_used,
                        clamp_limit,
                    );
                    moe::moe_stage2_ggml_raw_with_scratch(
                        &dev,
                        &gd_raw,
                        DType::Q6_K,
                        &gact,
                        &gti,
                        &gtw,
                        &gout,
                        Some(&gslot),
                        batch,
                        h,
                        d_ff,
                        k_used,
                    );
                } else {
                    let g_off = dev.empty_u32(n_exp + 1);
                    let g_st = dev.empty_u32(batch * k_used);
                    let g_sw = dev.empty_f32(batch * k_used);
                    let g_sts = dev.empty_u32(batch * k_used);
                    let g_act = dev.empty_f32(batch * k_used * d_ff);
                    let g_go = dev.empty_f32(batch * k_used * h);
                    moe::moe_forward_ggml_raw_grouped_clamped(
                        &dev,
                        &gg_raw,
                        DType::Q4_K,
                        &gu_raw,
                        DType::Q4_K,
                        &gd_raw,
                        DType::Q6_K,
                        &gx,
                        &gti,
                        &gtw,
                        &g_off,
                        &g_st,
                        &g_sw,
                        &g_sts,
                        &g_act,
                        &g_go,
                        &gout,
                        batch,
                        n_exp,
                        h,
                        d_ff,
                        k_used,
                        clamp_limit,
                    );
                }

                let got = dev.read_f32(&gout).unwrap();
                for t in 0..batch {
                    let xt = &x[t * h..(t + 1) * h];
                    let mut exp = vec![0.0f32; h];
                    for s in 0..k_used {
                        let ex = top_idx[t * k_used + s] as usize;
                        let w = top_w[t * k_used + s];
                        let mut act = vec![0.0f32; d_ff];
                        for r in 0..d_ff {
                            let gr: f32 = g_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                                .iter()
                                .zip(xt)
                                .map(|(a, b)| a * b)
                                .sum();
                            let ur: f32 = u_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                                .iter()
                                .zip(xt)
                                .map(|(a, b)| a * b)
                                .sum();
                            let gv = gr.min(clamp_limit);
                            let uv = ur.clamp(-clamp_limit, clamp_limit);
                            act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                        }
                        for r in 0..h {
                            let dr: f32 = d_deq[(ex * h + r) * d_ff..(ex * h + r + 1) * d_ff]
                                .iter()
                                .zip(&act)
                                .map(|(a, b)| a * b)
                                .sum();
                            exp[r] += w * dr;
                        }
                    }
                    let diff = max_abs_diff(&got[t * h..(t + 1) * h], &exp);
                    assert!(diff < 2e-3, "ggml_raw moe b={batch} t={t} diff={diff}");
                }
            }
        }

        // 8. Offset RoPE on wide latent head_dim = 576 (> 512) with rope_offset = 512, rot_dim = 64.
        {
            let batch = 2usize;
            let abs_dim = 576usize;
            let kv_lora = 512usize;
            let rot_dim = 64usize;
            let theta = 1_000_000.0f32;
            let pos_start = 7usize;
            let inp: Vec<f32> = (0..batch * abs_dim)
                .map(|i| ((i as f32) * 0.19).sin())
                .collect();
            let buf = dev.create_f32(&inp);
            rope::rope_apply_inplace(
                &dev,
                &buf,
                pos_start,
                batch,
                1,
                abs_dim,
                rope::RopeConfig {
                    rope_offset: kv_lora,
                    ..rope::RopeConfig::standard(rot_dim, theta, false)
                },
            );
            let got = dev.read_f32(&buf).unwrap();
            for t in 0..batch {
                let row_in = &inp[t * abs_dim..(t + 1) * abs_dim];
                let row_got = &got[t * abs_dim..(t + 1) * abs_dim];
                for d in 0..kv_lora {
                    assert!(
                        (row_got[d] - row_in[d]).abs() < 1e-6,
                        "wide rope nope prefix corrupted at t={t} d={d}"
                    );
                }
                let pos = (pos_start + t) as f32;
                for p in 0..(rot_dim / 2) {
                    let freq = theta.powf(-2.0 * (p as f32) / (rot_dim as f32));
                    let angle = pos * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let d0 = kv_lora + p * 2;
                    let d1 = d0 + 1;
                    let r0 = row_in[d0] * cos_a - row_in[d1] * sin_a;
                    let r1 = row_in[d1] * cos_a + row_in[d0] * sin_a;
                    assert!(
                        (row_got[d0] - r0).abs() < 1e-4 && (row_got[d1] - r1).abs() < 1e-4,
                        "wide rope tail mismatch at t={t} p={p}"
                    );
                }
            }
        }
    }

    #[test]
    fn gpu_roofline_b5_8_gemv_and_uq4_u3_uprog24_parity() {
        let dev = test_device();
        let rows = 128usize;
        let cols = 256usize;
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 23 + 5) % 89) as f32 - 44.0) * 0.012)
            .collect();

        // 1. Q8_0 x Q8_1 B=5, 8 (gemv_q8_0_q8_1_b5_8_kernel)
        if dev.supports_f16 {
            let mut raw = Vec::new();
            let mut w_deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let rb = quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q8_0, &rb, &mut w_deq[r * cols..(r + 1) * cols]).unwrap();
                raw.extend_from_slice(&rb);
            }
            let rep = dubu_core::repack_q8_0_bytes(&raw, rows, cols, true).unwrap();
            let g_qs = dev.create_u32_from_vec_u8(rep.qs);
            let g_sc = dev.create_u32_from_vec_u8(rep.scales);
            for &batch in &[5usize, 8] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|i| ((i as f32) * 0.029).sin() * 0.5)
                    .collect();
                let gx = dev.create_f32(&x);
                let gx_qs = dev.empty_u32((batch * cols / 4).max(4));
                let gx_sc = dev.empty_f32((batch * cols / 32).max(1));
                let gout = dev.empty_f32(batch * rows);
                gemv::quantize_f32_to_q8_1(&dev, &gx, &gx_qs, &gx_sc, batch, cols);
                gemv::gemv_q8_0_q8_1_small_batch(
                    &dev,
                    &g_qs,
                    &g_sc,
                    &gx_qs,
                    &gx_sc,
                    &gout,
                    rows,
                    cols,
                    rep.qs_row_stride_u32 as usize,
                    rep.scales_per_row_u32 as usize,
                    batch,
                );
                let got = dev.read_f32(&gout).unwrap();
                let exp = dubu_core::cpu_matvec_f32(&w_deq, &x, rows, cols, batch);
                let diff = max_abs_diff(&got, &exp);
                assert!(diff < 0.08, "Q8_0xQ8_1 B={batch} diff={diff}");
            }
        }

        // 2. U_PROG24 B=5, 8
        {
            let up = dubu_core::quantize_uprog24(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uprog24_row(
                    &up,
                    r,
                    &mut rec[r * cols..(r + 1) * cols],
                    false,
                )
                .unwrap();
            }
            let g_hi = dev.create_u32(&up.plane_hi);
            let g_lo = dev.create_u32(&up.plane_lo);
            let g_sc = dev.create_u32(&up.scales);
            for &batch in &[5usize, 8] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|i| ((i as f32) * 0.037).cos() * 0.6)
                    .collect();
                let mut x_rot = x.clone();
                dubu_core::fwht_blocks32(&mut x_rot).unwrap();
                let gx = dev.create_f32(&x_rot);
                let gout = dev.empty_f32(batch * rows);
                uma_quant_kernels::gemv_uprog24_batched_b2_8(
                    &dev, &g_hi, &g_lo, &g_sc, &gx, &gout, rows, cols, batch,
                );
                let got = dev.read_f32(&gout).unwrap();
                let exp = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, batch);
                let diff = max_abs_diff(&got, &exp);
                assert!(diff < 1e-2, "uprog24 B={batch} diff={diff}");
            }
        }

        // 3. U3_TMAC_64 B=2, 5, 8
        {
            let u3 = dubu_core::quantize_u3_tmac_64(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_u3_tmac_64_row(&u3, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let g_bp = dev.create_u32(&u3.bitplanes);
            let g_sc = dev.create_u32(&u3.scales);
            for &batch in &[2usize, 5, 8] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|i| ((i as f32) * 0.041).sin() * 0.5)
                    .collect();
                let mut x_rot = x.clone();
                dubu_core::fwht_blocks32(&mut x_rot).unwrap();
                let gx = dev.create_f32(&x_rot);
                let gout = dev.empty_f32(batch * rows);
                uma_quant_kernels::gemv_u3_tmac_64_batched_b2_8(
                    &dev, &g_bp, &g_sc, &gx, &gout, rows, cols, batch,
                );
                let got = dev.read_f32(&gout).unwrap();
                let exp = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, batch);
                let diff = max_abs_diff(&got, &exp);
                assert!(diff < 1e-2, "u3_tmac_64 B={batch} diff={diff}");
            }
        }

        // 4. UQ4_BF B=2, 5, 8
        {
            let u4 = dubu_core::quantize_uq4_bf(&w, rows, cols).unwrap();
            let mut rec = vec![0.0f32; rows * cols];
            for r in 0..rows {
                dubu_core::dequantize_uq4_bf_row(&u4, r, &mut rec[r * cols..(r + 1) * cols])
                    .unwrap();
            }
            let g_qs = dev.create_u32(&u4.qs);
            let g_sm = dev.create_u32(&u4.scales_mins);
            for &batch in &[2usize, 5, 8] {
                let x: Vec<f32> = (0..batch * cols)
                    .map(|i| ((i as f32) * 0.033).cos() * 0.5)
                    .collect();
                let gx = dev.create_f32(&x);
                let gout = dev.empty_f32(batch * rows);
                uma_quant_kernels::gemv_uq4_bf_batched_b2_8(
                    &dev, &g_qs, &g_sm, &gx, &gout, rows, cols, batch,
                );
                let got = dev.read_f32(&gout).unwrap();
                let exp = dubu_core::cpu_matvec_f32(&rec, &x, rows, cols, batch);
                let diff = max_abs_diff(&got, &exp);
                assert!(diff < 2e-2, "uq4_bf B={batch} diff={diff}");
            }
        }
    }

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

            assert!(
                max_abs_diff(&dev.read_f32(&gn).unwrap(), &dev.read_f32(&gn_ref).unwrap()) < 1e-4
            );
            assert!(
                max_abs_diff(&dev.read_f32(&gf).unwrap(), &dev.read_f32(&gf_ref).unwrap()) < 1e-4
            );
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
            assert!(
                max_abs_diff(&dev.read_f32(&gn1).unwrap(), &dev.read_f32(&gn2).unwrap()) < 1e-4
            );
            assert!(
                max_abs_diff(&dev.read_f32(&gf1).unwrap(), &dev.read_f32(&gf2).unwrap()) < 1e-4
            );
            assert!(
                max_abs_diff(&dev.read_f32(&gsc1).unwrap(), &dev.read_f32(&gsc2).unwrap()) < 1e-4
            );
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
                        let ks = &k_all[(t * n_kv_heads + kvh) * head_dim
                            ..(t * n_kv_heads + kvh + 1) * head_dim];
                        let vs = &v_all[(t * n_kv_heads + kvh) * head_dim
                            ..(t * n_kv_heads + kvh + 1) * head_dim];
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
                                            let qv = (sl[wi * 4 + bi] * inv)
                                                .round()
                                                .clamp(-127.0, 127.0)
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
                            let s = qh.iter().zip(kh.iter()).map(|(a, b)| a * b).sum::<f32>()
                                * acfg.scale;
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
                dubu_core::dequantize_uprog24_row(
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

    #[cube(launch_unchecked)]
    fn cmma8_smoke_kernel(a: &[f32], b: &[f32], out: &mut [f32]) {
        use cubecl::prelude::cmma::{self, MatrixIdent, MatrixLayout};

        let tid = UNIT_POS_X as usize;
        let mut sh_a = Shared::<[half::f16]>::new_slice(64usize);
        let mut sh_b = Shared::<[half::f16]>::new_slice(64usize);
        let mut sh_c = Shared::<[f32]>::new_slice(64usize);

        let mut i = tid;
        while i < 64usize {
            sh_a[i] = half::f16::cast_from(a[i]);
            sh_b[i] = half::f16::cast_from(b[i]);
            i += CUBE_DIM_X as usize;
        }
        sync_cube();

        let c_mat = cmma::Matrix::<f32>::from_value(
            MatrixIdent::Accumulator,
            8usize,
            8usize,
            8usize,
            MatrixLayout::Undefined,
            0.0f32,
        );
        let mut a_mat = unsafe {
            cmma::Matrix::<half::f16>::uninitialized(
                MatrixIdent::A,
                8usize,
                8usize,
                8usize,
                MatrixLayout::RowMajor,
            )
        };
        let mut b_mat = unsafe {
            cmma::Matrix::<half::f16>::uninitialized(
                MatrixIdent::B,
                8usize,
                8usize,
                8usize,
                MatrixLayout::ColMajor,
            )
        };
        cmma::load(&mut a_mat, sh_a.slice(0usize, 64usize), 8u32);
        cmma::load(&mut b_mat, sh_b.slice(0usize, 64usize), 8u32);
        cmma::execute(&a_mat, &b_mat, &c_mat, &c_mat);
        cmma::store(
            sh_c.slice_mut(0usize, 64usize),
            &c_mat,
            8u32,
            MatrixLayout::RowMajor,
        );
        sync_cube();

        let mut j = tid;
        while j < 64usize {
            out[j] = sh_c[j];
            j += CUBE_DIM_X as usize;
        }
    }

    #[test]
    fn gpu_metal_cmma8_f16_f32_smoke() {
        let dev = test_device();
        if !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
            return;
        }
        // RowMajor A[8,8] * ColMajor B[8,8] (= B_weights[N=8, K=8]^T)
        let a: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let b: Vec<f32> = (0..64).map(|i| ((i as f32) * 0.19).cos() * 0.5).collect();
        let ga = dev.create_f32(&a);
        let gb = dev.create_f32(&b);
        let gout = dev.empty_f32(64);
        unsafe {
            cmma8_smoke_kernel::launch_unchecked(
                &dev.client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(32),
                ga.as_arg(),
                gb.as_arg(),
                gout.as_arg(),
            );
        }
        dev.record_launch();
        let got = dev.read_f32(&gout).unwrap();
        let exp = dubu_core::cpu_matvec_f32(&b, &a, 8, 8, 8);
        let diff = max_abs_diff(&got, &exp);
        assert!(diff < 1e-2, "cmma8 smoke diff={diff}");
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
    fn wmma_lds_requirements_and_auto_grouped_moe_thresholds() {
        assert_eq!(attention::wmma_flash_attn_required_lds(128), 24 * 1024);
        assert_eq!(attention::wmma_flash_attn_required_lds(256), 40 * 1024);
        assert_eq!(attention::wmma_flash_attn_required_lds(512), 62 * 1024);

        let mut dev = test_device();
        dev.supports_cmma_f16_f32 = true;
        dev.profile.plane_dim = 32;
        dev.profile.max_shared_mem_bytes = 64 * 1024;
        // Small/medium sparse batches (< 24 avg tokens/expert) stay on the vector/dp4a grouped path.
        assert!(!moe::should_use_wmma_grouped_moe(&dev, 8, 64, 8));
        assert!(!moe::should_use_wmma_grouped_moe(&dev, 64, 64, 8));
        assert!(moe::should_use_wmma_grouped_moe(&dev, 256, 64, 8));
        // Insufficient LDS (32 KiB Apple) must not engage 48 KiB WMMA grouped MoE.
        dev.profile.max_shared_mem_bytes = 32 * 1024;
        assert!(!moe::should_use_wmma_grouped_moe(&dev, 256, 64, 8));
    }

    #[test]
    fn gpu_flash_attention_prefill_cmma8_matches_cpu_ref() {
        let dev = test_device();
        if dev.supports_cmma_f16_f32 || !dev.supports_cmma8_f16_f32 || dev.profile.plane_dim != 32 {
            return;
        }
        let batch = 16usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let block_size = 16usize;
        let row_stride_u32 = head_dim / 2;

        let q: Vec<f32> = (0..batch * n_heads * head_dim)
            .map(|i| ((i as f32) * 0.13).sin() * 0.4)
            .collect();
        let k_f16: Vec<half::f16> = (0..batch * n_kv_heads * head_dim)
            .map(|i| half::f16::from_f32(((i as f32) * 0.07).cos() * 0.4))
            .collect();
        let v_f16: Vec<half::f16> = (0..batch * n_kv_heads * head_dim)
            .map(|i| half::f16::from_f32(((i as f32) * 0.11).sin() * 0.4))
            .collect();
        let pack_f16_u32 = |vals: &[half::f16]| -> Vec<u32> {
            vals.as_chunks::<2>()
                .0
                .iter()
                .map(|c| (c[0].to_bits() as u32) | ((c[1].to_bits() as u32) << 16))
                .collect()
        };
        let block_table: Vec<u32> = (0..batch.div_ceil(block_size) as u32).collect();
        let gq = dev.create_f32(&q);
        let gbt = dev.create_u32(&block_table);
        let gk = dev.create_u32(&pack_f16_u32(&k_f16));
        let gv = dev.create_u32(&pack_f16_u32(&v_f16));
        let gout = dev.empty_f32(batch * n_heads * head_dim);

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        attention::flash_attention_ex(
            &dev,
            &gq,
            &gbt,
            &gk,
            &gv,
            &gout,
            0,
            batch,
            n_heads,
            n_kv_heads,
            head_dim,
            block_size,
            row_stride_u32,
            false,
            attention::AttnConfig::standard(head_dim),
        );
        let got = dev.read_f32(&gout).unwrap();

        let mut exp = vec![0.0f32; batch * n_heads * head_dim];
        let gqa = n_heads / n_kv_heads;
        for b in 0..batch {
            for h in 0..n_heads {
                let kvh = h / gqa;
                let q_off = (b * n_heads + h) * head_dim;
                let mut scores = vec![0.0f32; b + 1];
                let mut max_s = f32::NEG_INFINITY;
                for (t, sc_out) in scores.iter_mut().enumerate() {
                    let k_off = (t * n_kv_heads + kvh) * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[q_off + d] * k_f16[k_off + d].to_f32();
                    }
                    let s = dot * scale;
                    *sc_out = s;
                    max_s = max_s.max(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for (t, &p) in scores.iter().enumerate() {
                        let v_off = (t * n_kv_heads + kvh) * head_dim;
                        acc += p * v_f16[v_off + d].to_f32();
                    }
                    exp[q_off + d] = acc / denom;
                }
            }
        }
        let diff = max_abs_diff(&got, &exp);
        assert!(diff < 2e-2, "cmma8 flash attention diff={diff}");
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
            uma_quant_kernels::fwht_rows_block32_q8_1(
                &dev,
                &gx,
                &gx_q8_qs,
                &gx_q8_sc,
                batch * cols,
            );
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
            uma_quant_kernels::fwht_rows_block32_q8_1(
                &dev,
                &gx,
                &gx_q8_qs,
                &gx_q8_sc,
                batch * cols,
            );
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
    fn moe_uprog24_tiled_dp4a_and_draft_parity() {
        let dev = test_device();
        if !dev.supports_native_dp4a || !dev.supports_f16 || dev.plane_size_min < 16 {
            return;
        }
        let n_exp = 256usize;
        let k_used = 8usize;
        let h = 64usize;
        let d_ff = 64usize;

        let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
                .collect()
        };

        let mut g_hi = Vec::new();
        let mut g_lo = Vec::new();
        let mut g_sc = Vec::new();
        let mut u_hi = Vec::new();
        let mut u_lo = Vec::new();
        let mut u_sc = Vec::new();
        let mut d_hi = Vec::new();
        let mut d_lo = Vec::new();
        let mut d_sc = Vec::new();
        for e in 0..n_exp {
            let qg = dubu_core::quantize_uprog24(&mk_w(d_ff, h, 3 + e), d_ff, h).unwrap();
            let qu = dubu_core::quantize_uprog24(&mk_w(d_ff, h, 17 + e), d_ff, h).unwrap();
            let qd = dubu_core::quantize_uprog24(&mk_w(h, d_ff, 31 + e), h, d_ff).unwrap();
            g_hi.extend_from_slice(&qg.plane_hi);
            g_lo.extend_from_slice(&qg.plane_lo);
            g_sc.extend_from_slice(&qg.scales);
            u_hi.extend_from_slice(&qu.plane_hi);
            u_lo.extend_from_slice(&qu.plane_lo);
            u_sc.extend_from_slice(&qu.scales);
            d_hi.extend_from_slice(&qd.plane_hi);
            d_lo.extend_from_slice(&qd.plane_lo);
            d_sc.extend_from_slice(&qd.scales);
        }

        let gg_hi = dev.create_u32(&g_hi);
        let gg_lo = dev.create_u32(&g_lo);
        let gg_sc = dev.create_u32(&g_sc);
        let gu_hi = dev.create_u32(&u_hi);
        let gu_lo = dev.create_u32(&u_lo);
        let gu_sc = dev.create_u32(&u_sc);
        let gd_hi = dev.create_u32(&d_hi);
        let gd_lo = dev.create_u32(&d_lo);
        let gd_sc = dev.create_u32(&d_sc);

        // 1. Draft DP4A B=1 parity vs moe_forward_uprog24_draft
        {
            let x: Vec<f32> = (0..h)
                .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.025)
                .collect();
            let tidx: Vec<u32> = (0..k_used).map(|s| ((s * 29 + 5) % n_exp) as u32).collect();
            let tw: Vec<f32> = (0..k_used)
                .map(|s| 1.0 / (k_used as f32) + (s as f32) * 0.01)
                .collect();
            let sh = vec![0.12f32; h];
            let gx = dev.create_f32(&x);
            let gx_rot = dev.empty_f32(h);
            let gx_q8_qs = dev.empty_u32((h / 4).next_multiple_of(4));
            let gx_q8_sc = dev.empty_f32(h / 32);
            let gtidx = dev.create_u32(&tidx);
            let gtw = dev.create_f32(&tw);
            let gsh = dev.create_f32(&sh);
            let gact = dev.empty_f32((k_used * d_ff).next_multiple_of(4));
            let gact_rot = dev.empty_f32(k_used * d_ff);
            let gact_qs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
            let gact_sc = dev.empty_f32(k_used * d_ff / 32);
            let g_ref = dev.empty_f32(h);
            let g_got = dev.empty_f32(h);

            uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, h);
            moe::moe_forward_uprog24_draft(
                &dev,
                &gg_hi,
                &gg_sc,
                &gu_hi,
                &gu_sc,
                &gd_hi,
                &gd_sc,
                &gx_rot,
                &gtidx,
                &gtw,
                &gact,
                &gact_rot,
                Some(&gsh),
                &g_ref,
                1,
                h,
                d_ff,
                k_used,
                false,
                1.0,
                0.0,
            );
            uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, h);
            moe::moe_forward_uprog24_draft_q8_1(
                &dev,
                &gg_hi,
                &gg_sc,
                &gu_hi,
                &gu_sc,
                &gd_hi,
                &gd_sc,
                &gx_q8_qs,
                &gx_q8_sc,
                &gtidx,
                &gtw,
                &gact_qs,
                &gact_sc,
                Some(&gsh),
                None,
                &g_got,
                h,
                d_ff,
                k_used,
                false,
                1.0,
                0.0,
            );
            let ref_v = dev.read_f32(&g_ref).unwrap();
            let got_v = dev.read_f32(&g_got).unwrap();
            let diff = max_abs_diff(&got_v, &ref_v);
            assert!(diff < 0.08, "moe uprog24 draft dp4a diff={diff}");
        }

        // 2. Tiled DP4A batch=4 & batch=16 (256 experts, k_used=8) parity vs FP32 reference
        for batch in [4usize, 16usize] {
            let x: Vec<f32> = (0..batch * h)
                .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.025)
                .collect();
            let mut tidx = Vec::with_capacity(batch * k_used);
            let mut tw = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for s in 0..k_used {
                    tidx.push(((t * 17 + s * 31) % n_exp) as u32);
                    tw.push(0.10 + (s as f32) * 0.01);
                }
            }
            let gx = dev.create_f32(&x);
            let gx_rot = dev.empty_f32(batch * h);
            let gx_q8_qs = dev.empty_u32((batch * h / 4).next_multiple_of(4));
            let gx_q8_sc = dev.empty_f32(batch * h / 32);
            let gtidx = dev.create_u32(&tidx);
            let gtw = dev.create_f32(&tw);
            let gact = dev.empty_f32((batch * k_used * d_ff).next_multiple_of(4));
            let gact_rot = dev.empty_f32(batch * k_used * d_ff);
            let gact_qs = dev.empty_u32((batch * k_used * d_ff / 4).next_multiple_of(4));
            let gact_sc = dev.empty_f32(batch * k_used * d_ff / 32);
            let gslot = dev.empty_f32(batch * k_used * h);
            let gtm = dev.empty_u32(896 * 34);
            let gtc = dev.empty_u32(1);
            let g_ref = dev.empty_f32(batch * h);
            let g_got = dev.empty_f32(batch * h);

            uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
            // Reference via FP32 Stage 1 + FWHT + Stage 2
            moe::moe_stage1_uprog24(
                &dev, &gg_hi, &gg_lo, &gg_sc, &gu_hi, &gu_lo, &gu_sc, &gx_rot, &gtidx, &gact,
                batch, h, d_ff, k_used, false, 1.0, 0.0,
            );
            uma_quant_kernels::fwht_rows_block32(&dev, &gact, &gact_rot, batch * k_used * d_ff);
            moe::moe_stage2_uprog24(
                &dev, &gd_hi, &gd_lo, &gd_sc, &gact_rot, &gtidx, &gtw, None, &g_ref, batch, h,
                d_ff, k_used,
            );

            uma_quant_kernels::fwht_rows_block32_q8_1(&dev, &gx, &gx_q8_qs, &gx_q8_sc, batch * h);
            moe::moe_forward_uprog24_q8_1_batch(
                &dev,
                &gg_hi,
                &gg_lo,
                &gg_sc,
                &gu_hi,
                &gu_lo,
                &gu_sc,
                &gd_hi,
                &gd_lo,
                &gd_sc,
                &gx_q8_qs,
                &gx_q8_sc,
                &gtidx,
                &gtw,
                &gact_qs,
                &gact_sc,
                None,
                Some(&gslot),
                Some((&gtm, &gtc)),
                &g_got,
                batch,
                h,
                d_ff,
                k_used,
                false,
                1.0,
                0.0,
            );

            let ref_v = dev.read_f32(&g_ref).unwrap();
            let got_v = dev.read_f32(&g_got).unwrap();
            let diff = max_abs_diff(&got_v, &ref_v);
            let rmse = (got_v
                .iter()
                .zip(ref_v.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / (ref_v.len() as f32))
                .sqrt();
            assert!(
                diff < 0.12 && rmse < 0.03,
                "moe uprog24 tiled dp4a batch={batch} diff={diff} rmse={rmse}"
            );
        }
    }

    #[test]
    fn fleet_opt_q4k_q6k_and_ggml_raw_moe_parity() {
        let dev = test_device();
        let rows = 128usize;
        let cols = 512usize;

        // 1. Q4_K row_pair / row4 + fused gate_up_geglu & gate_up_swiglu parity
        {
            let mut g_raw = Vec::new();
            let mut u_raw = Vec::new();
            let mut g_deq = vec![0.0f32; rows * cols];
            let mut u_deq = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let vg: Vec<f32> = (0..cols)
                    .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                    .collect();
                let vu: Vec<f32> = (0..cols)
                    .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                    .collect();
                let rg = quantize_q4_k_row(&vg).unwrap();
                let ru = quantize_q4_k_row(&vu).unwrap();
                dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * cols..(r + 1) * cols]).unwrap();
                dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * cols..(r + 1) * cols]).unwrap();
                g_raw.extend_from_slice(&rg);
                u_raw.extend_from_slice(&ru);
            }
            let rep_g = repack_q4_k(&g_raw, rows, cols).unwrap();
            let rep_u = repack_q4_k(&u_raw, rows, cols).unwrap();
            let gg_qs = dev.create_u32(&rep_g.qs);
            let gg_sm = dev.create_u32(&rep_g.scales_mins);
            let gu_qs = dev.create_u32(&rep_u.qs);
            let gu_sm = dev.create_u32(&rep_u.scales_mins);

            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.031).sin() * 0.5)
                .collect();
            let gx = dev.create_f32(&x);

            let exp_g_raw = dubu_core::cpu_matvec_f32(&g_deq, &x, rows, cols, 1);
            let exp_u_raw = dubu_core::cpu_matvec_f32(&u_deq, &x, rows, cols, 1);

            let g_partial = dev.empty_f32(rows * 2);
            let gout_ref_g = dev.empty_f32(rows);
            gemv::gemv_q4k_soa(
                &dev,
                &gg_qs,
                &gg_sm,
                &gx,
                &gout_ref_g,
                Some(&g_partial),
                rows,
                cols,
                1,
                2,
            );
            let exp_g = dev.read_f32(&gout_ref_g).unwrap();
            let gout_ref_u = dev.empty_f32(rows);
            gemv::gemv_q4k_soa(
                &dev,
                &gu_qs,
                &gu_sm,
                &gx,
                &gout_ref_u,
                Some(&g_partial),
                rows,
                cols,
                1,
                2,
            );
            let exp_u = dev.read_f32(&gout_ref_u).unwrap();
            assert!(max_abs_diff(&exp_g, &exp_g_raw) < 5e-2);
            assert!(max_abs_diff(&exp_u, &exp_u_raw) < 5e-2);

            let gout_soa = dev.empty_f32(rows);
            gemv::gemv_q4k_soa(&dev, &gg_qs, &gg_sm, &gx, &gout_soa, None, rows, cols, 1, 1);
            let got_soa = dev.read_f32(&gout_soa).unwrap();
            assert!(
                max_abs_diff(&got_soa, &exp_g) < 1e-3,
                "q4k soa diff={}",
                max_abs_diff(&got_soa, &exp_g)
            );

            let gout_pair = dev.empty_f32(rows);
            gemv::gemv_q4k_soa_row_pair(&dev, &gg_qs, &gg_sm, &gx, &gout_pair, rows, cols, 1);
            let got_pair = dev.read_f32(&gout_pair).unwrap();
            assert!(
                max_abs_diff(&got_pair, &exp_g) < 1e-3,
                "q4k row_pair diff={}",
                max_abs_diff(&got_pair, &exp_g)
            );

            let c_gelu = 0.797_884_6_f32;
            let exp_geglu: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| {
                    let gelu = 0.5 * g * (1.0 + (c_gelu * (g + 0.044715 * g * g * g)).tanh());
                    gelu * u
                })
                .collect();
            let gout_geglu = dev.empty_f32(rows);
            gemv::gemv_q4k_soa_gate_up_geglu_b1(
                &dev,
                &gg_qs,
                &gg_sm,
                &gu_qs,
                &gu_sm,
                &gx,
                &gout_geglu,
                rows,
                cols,
            );
            let got_geglu = dev.read_f32(&gout_geglu).unwrap();
            assert!(
                max_abs_diff(&got_geglu, &exp_geglu) < 1e-3,
                "q4k fused geglu diff={}",
                max_abs_diff(&got_geglu, &exp_geglu)
            );

            let exp_swiglu: Vec<f32> = exp_g
                .iter()
                .zip(exp_u.iter())
                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                .collect();
            let gout_swiglu = dev.empty_f32(rows);
            gemv::gemv_q4k_soa_gate_up_swiglu_b1(
                &dev,
                &gg_qs,
                &gg_sm,
                &gu_qs,
                &gu_sm,
                &gx,
                &gout_swiglu,
                rows,
                cols,
            );
            let got_swiglu = dev.read_f32(&gout_swiglu).unwrap();
            assert!(
                max_abs_diff(&got_swiglu, &exp_swiglu) < 1e-3,
                "q4k fused swiglu diff={}",
                max_abs_diff(&got_swiglu, &exp_swiglu)
            );

            if dev.supports_native_dp4a && dev.supports_f16 {
                let x_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
                let x_scales = dev.empty_f32(cols / 32);
                gemv::quantize_f32_to_q8_1(&dev, &gx, &x_qs, &x_scales, 1, cols);

                let gout_q81 = dev.empty_f32(rows);
                gemv::gemv_q4k_soa_q8_1_b1(
                    &dev, &gg_qs, &gg_sm, &x_qs, &x_scales, &gout_q81, rows, cols,
                );
                let got_q81 = dev.read_f32(&gout_q81).unwrap();
                let diff_q81 = max_abs_diff(&got_q81, &exp_g);
                assert!(diff_q81 < 5e-2, "q4k q8_1 b1 diff={diff_q81}");

                let gout_geglu_q81 = dev.empty_f32(rows);
                gemv::gemv_q4k_soa_q8_1_gate_up_geglu_b1(
                    &dev,
                    &gg_qs,
                    &gg_sm,
                    &gu_qs,
                    &gu_sm,
                    &x_qs,
                    &x_scales,
                    &gout_geglu_q81,
                    rows,
                    cols,
                );
                let got_geglu_q81 = dev.read_f32(&gout_geglu_q81).unwrap();
                let diff_geglu_q81 = max_abs_diff(&got_geglu_q81, &exp_geglu);
                assert!(
                    diff_geglu_q81 < 1e-1,
                    "q4k q8_1 gate_up_geglu diff={diff_geglu_q81}"
                );

                let act_qs = dev.empty_u32((rows / 4).next_multiple_of(4));
                let act_scales = dev.empty_f32(rows / 32);
                gemv::gemv_q4k_soa_q8_1_gate_up_geglu_q8_1_b1(
                    &dev,
                    &gg_qs,
                    &gg_sm,
                    &gu_qs,
                    &gu_sm,
                    &x_qs,
                    &x_scales,
                    &act_qs,
                    &act_scales,
                    rows,
                    cols,
                );
                let qs_host = dev.read_u32(&act_qs).unwrap();
                let sc_host = dev.read_f32(&act_scales).unwrap();
                let mut deq_act = vec![0.0f32; rows];
                for blk in 0..(rows / 32) {
                    let d = sc_host[blk];
                    for w in 0..8 {
                        let packed = qs_host[blk * 8 + w];
                        for bi in 0..4 {
                            let v_i8 = ((packed >> (bi * 8)) & 0xFF) as u8 as i8;
                            deq_act[blk * 32 + w * 4 + bi] = (v_i8 as f32) * d;
                        }
                    }
                }
                let diff_chained = max_abs_diff(&deq_act, &exp_geglu);
                assert!(
                    diff_chained < 1.5e-1,
                    "q4k q8_1 gate_up_geglu_q8_1 diff={diff_chained}"
                );
            }
        }

        // 2. Q6_K row4 / factored row_pair parity
        {
            let blocks_per_row = cols / 256;
            let raw_blocks = rows * blocks_per_row;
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
                dubu_core::dequantize_repacked_q6_k_row(
                    &soa,
                    r,
                    &mut w_deq[r * cols..(r + 1) * cols],
                )
                .unwrap();
            }
            let gql = dev.create_u32(&soa.ql);
            let gqh = dev.create_u32(&soa.qh);
            let gsc = dev.create_u32(&soa.scales);
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.023).cos() * 0.4)
                .collect();
            let gx = dev.create_f32(&x);
            let gout = dev.empty_f32(rows);
            gemv::gemv_q6k_soa(&dev, &gql, &gqh, &gsc, &gx, &gout, rows, cols, 1);
            let got = dev.read_f32(&gout).unwrap();
            let exp = dubu_core::cpu_matvec_f32(&w_deq, &x, rows, cols, 1);
            assert!(
                max_abs_diff(&got, &exp) < 1e-3,
                "q6k soa gemv diff={}",
                max_abs_diff(&got, &exp)
            );
        }

        // 3. Unclamped moe_forward_ggml_raw_grouped with fused shared-expert add parity
        {
            let h = 256usize;
            let d_ff = 256usize;
            let n_exp = 6usize;
            let k_used = 2usize;
            let batch = 8usize;
            let mut g_bytes = Vec::new();
            let mut u_bytes = Vec::new();
            let mut d_bytes = Vec::new();
            let mut g_deq = vec![0.0f32; n_exp * d_ff * h];
            let mut u_deq = vec![0.0f32; n_exp * d_ff * h];
            let mut d_deq = vec![0.0f32; n_exp * h * d_ff];
            for r in 0..(n_exp * d_ff) {
                let vg: Vec<f32> = (0..h)
                    .map(|c| ((((r * 13 + c * 7) % 89) as f32) - 44.0) * 0.015)
                    .collect();
                let vu: Vec<f32> = (0..h)
                    .map(|c| ((((r * 17 + c * 11) % 79) as f32) - 39.0) * 0.015)
                    .collect();
                let rg = quantize_q4_k_row(&vg).unwrap();
                let ru = quantize_q4_k_row(&vu).unwrap();
                dequantize_row(DType::Q4_K, &rg, &mut g_deq[r * h..(r + 1) * h]).unwrap();
                dequantize_row(DType::Q4_K, &ru, &mut u_deq[r * h..(r + 1) * h]).unwrap();
                g_bytes.extend_from_slice(&rg);
                u_bytes.extend_from_slice(&ru);
            }
            for r in 0..(n_exp * h) {
                let vd: Vec<f32> = (0..d_ff)
                    .map(|c| ((((r * 19 + c * 5) % 83) as f32) - 41.0) * 0.015)
                    .collect();
                let rd = quantize_q4_k_row(&vd).unwrap();
                dequantize_row(DType::Q4_K, &rd, &mut d_deq[r * d_ff..(r + 1) * d_ff]).unwrap();
                d_bytes.extend_from_slice(&rd);
            }
            let bytes_to_u32 = |b: &[u8]| -> Vec<u32> {
                b.chunks(4)
                    .map(|c| {
                        let mut a = [0u8; 4];
                        a[..c.len()].copy_from_slice(c);
                        u32::from_le_bytes(a)
                    })
                    .collect()
            };
            let gg_raw = dev.create_u32(&bytes_to_u32(&g_bytes));
            let gu_raw = dev.create_u32(&bytes_to_u32(&u_bytes));
            let gd_raw = dev.create_u32(&bytes_to_u32(&d_bytes));

            let x: Vec<f32> = (0..batch * h)
                .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) * 0.04)
                .collect();
            let sh_out: Vec<f32> = (0..batch * h)
                .map(|i| ((i as f32) * 0.037).sin() * 0.3)
                .collect();
            let sh_gate: Vec<f32> = (0..batch).map(|t| (t as f32 - 3.5) * 0.25).collect();
            let mut top_idx = Vec::with_capacity(batch * k_used);
            let mut top_w = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                for s in 0..k_used {
                    top_idx.push(((t * 3 + s * 2) % n_exp) as u32);
                    top_w.push(0.15 + 0.05 * (s as f32));
                }
            }
            let gx = dev.create_f32(&x);
            let gti = dev.create_u32(&top_idx);
            let gtw = dev.create_f32(&top_w);
            let g_off = dev.empty_u32(n_exp + 1);
            let g_st = dev.empty_u32(batch * k_used);
            let g_sw = dev.empty_f32(batch * k_used);
            let g_sts = dev.empty_u32(batch * k_used);
            let g_act = dev.empty_f32(batch * k_used * d_ff);
            let g_go = dev.empty_f32(batch * k_used * h);
            let g_sh_out = dev.create_f32(&sh_out);
            let g_sh_gate = dev.create_f32(&sh_gate);
            let gout = dev.empty_f32(batch * h);

            moe::moe_forward_ggml_raw_grouped(
                &dev,
                &gg_raw,
                DType::Q4_K,
                &gu_raw,
                DType::Q4_K,
                &gd_raw,
                DType::Q4_K,
                &gx,
                &gti,
                &gtw,
                &g_off,
                &g_st,
                &g_sw,
                &g_sts,
                &g_act,
                &g_go,
                Some((&g_sh_out, &g_sh_gate)),
                &gout,
                batch,
                n_exp,
                h,
                d_ff,
                k_used,
            );
            let got = dev.read_f32(&gout).unwrap();
            for t in 0..batch {
                let xt = &x[t * h..(t + 1) * h];
                let sig = 1.0f32 / (1.0f32 + (-sh_gate[t]).exp());
                let mut exp = vec![0.0f32; h];
                for r in 0..h {
                    exp[r] = sig * sh_out[t * h + r];
                }
                for s in 0..k_used {
                    let ex = top_idx[t * k_used + s] as usize;
                    let w = top_w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let gr: f32 = g_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                        let ur: f32 = u_deq[(ex * d_ff + r) * h..(ex * d_ff + r + 1) * h]
                            .iter()
                            .zip(xt)
                            .map(|(a, b)| a * b)
                            .sum();
                        act[r] = (gr / (1.0 + (-gr).exp())) * ur;
                    }
                    for r in 0..h {
                        let dr: f32 = d_deq[(ex * h + r) * d_ff..(ex * h + r + 1) * d_ff]
                            .iter()
                            .zip(&act)
                            .map(|(a, b)| a * b)
                            .sum();
                        exp[r] += w * dr;
                    }
                }
                let diff = max_abs_diff(&got[t * h..(t + 1) * h], &exp);
                assert!(diff < 1e-3, "ggml_raw grouped + shared t={t} diff={diff}");
            }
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
                        .map(|c| {
                            ((((r * (13 + seed) + c * (7 + seed)) % 97) as f32) - 48.0) * 0.012
                        })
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
                    &dev, &g_qs, &g_sm, rows, &k_qs, &k_sm, b_rows, &gx, &qa_out, &kb_out, cols,
                    batch,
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
                dubu_core::dequantize_repacked_q6_k_row(
                    &soa,
                    r,
                    &mut w_deq[r * cols..(r + 1) * cols],
                )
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
                                            let qv = (sl[wi * 4 + bi] * inv)
                                                .round()
                                                .clamp(-127.0, 127.0)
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
    fn moe_situ_parity_uprog24_u3_u2_q8_mixed() {
        let dev = test_device();
        let n_exp = 6usize;
        let h = 128usize;
        let d_ff = 128usize;
        let k_used = 2usize;
        let beta = 4.0f32;
        let linear_beta = 25.0f32;

        let mk_w = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| (((i * 19 + seed * 37) % 101) as f32 - 50.0) * 0.015)
                .collect()
        };
        let cpu_situ = |g: f32, u: f32| -> f32 {
            let sig = 1.0f32 / (1.0f32 + (-g).exp());
            let act = beta * (g / beta).tanh() * sig;
            let lin = if linear_beta > 0.0 {
                linear_beta * (u / linear_beta).tanh()
            } else {
                u
            };
            act * lin
        };
        let dot = |row: &[f32], v: &[f32]| -> f32 {
            row.iter().zip(v).map(|(&a, &b)| a * b).sum::<f32>()
        };
        let cpu_moe = |x: &[f32],
                       idx: &[u32],
                       w: &[f32],
                       gd: &[Vec<f32>],
                       ud: &[Vec<f32>],
                       dd: &[Vec<f32>],
                       batch: usize|
         -> Vec<f32> {
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                let xr = &x[t * h..(t + 1) * h];
                for s in 0..k_used {
                    let e = idx[t * k_used + s] as usize;
                    let rw = w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let g = dot(&gd[e][r * h..(r + 1) * h], xr);
                        let u = dot(&ud[e][r * h..(r + 1) * h], xr);
                        act[r] = cpu_situ(g, u);
                    }
                    for r in 0..h {
                        out[t * h + r] += rw * dot(&dd[e][r * d_ff..(r + 1) * d_ff], &act);
                    }
                }
            }
            out
        };

        let mut g_f32 = Vec::new();
        let mut u_f32 = Vec::new();
        let mut d_f32 = Vec::new();
        let mut g_p24_hi = Vec::new();
        let mut g_p24_lo = Vec::new();
        let mut g_p24_sc = Vec::new();
        let mut u_p24_hi = Vec::new();
        let mut u_p24_lo = Vec::new();
        let mut u_p24_sc = Vec::new();
        let mut d_p24_hi = Vec::new();
        let mut d_p24_lo = Vec::new();
        let mut d_p24_sc = Vec::new();
        let mut g_u3_bp = Vec::new();
        let mut g_u3_sc = Vec::new();
        let mut u_u3_bp = Vec::new();
        let mut u_u3_sc = Vec::new();
        let mut d_u3_bp = Vec::new();
        let mut d_u3_sc = Vec::new();
        let mut g_u2_bp = Vec::new();
        let mut g_u2_sc = Vec::new();
        let mut u_u2_bp = Vec::new();
        let mut u_u2_sc = Vec::new();
        let mut d_u2_bp = Vec::new();
        let mut d_u2_sc = Vec::new();

        let mut g_p24_deq = Vec::new();
        let mut u_p24_deq = Vec::new();
        let mut d_p24_deq = Vec::new();
        let mut g_u3_deq = Vec::new();
        let mut u_u3_deq = Vec::new();
        let mut d_u3_deq = Vec::new();
        let mut g_u2_deq = Vec::new();
        let mut u_u2_deq = Vec::new();
        let mut d_u2_deq = Vec::new();
        let mut g_q8_raw = Vec::new();
        let mut u_q8_raw = Vec::new();
        let mut d_q8_raw = Vec::new();
        let mut g_q8_deq = Vec::new();
        let mut u_q8_deq = Vec::new();
        let mut d_q8_deq = Vec::new();

        for e in 0..n_exp {
            let wg = mk_w(d_ff, h, 11 + e);
            let wu = mk_w(d_ff, h, 23 + e);
            let wd = mk_w(h, d_ff, 37 + e);
            g_f32.push(wg.clone());
            u_f32.push(wu.clone());
            d_f32.push(wd.clone());

            let gp24 = dubu_core::quantize_uprog24(&wg, d_ff, h).unwrap();
            let up24 = dubu_core::quantize_uprog24(&wu, d_ff, h).unwrap();
            let dp24 = dubu_core::quantize_uprog24(&wd, h, d_ff).unwrap();
            g_p24_hi.extend_from_slice(&gp24.plane_hi);
            g_p24_lo.extend_from_slice(&gp24.plane_lo);
            g_p24_sc.extend_from_slice(&gp24.scales);
            u_p24_hi.extend_from_slice(&up24.plane_hi);
            u_p24_lo.extend_from_slice(&up24.plane_lo);
            u_p24_sc.extend_from_slice(&up24.scales);
            d_p24_hi.extend_from_slice(&dp24.plane_hi);
            d_p24_lo.extend_from_slice(&dp24.plane_lo);
            d_p24_sc.extend_from_slice(&dp24.scales);

            let mut dg = vec![0.0f32; d_ff * h];
            let mut du = vec![0.0f32; d_ff * h];
            let mut dd = vec![0.0f32; h * d_ff];
            for r in 0..d_ff {
                dubu_core::dequantize_uprog24_row(&gp24, r, &mut dg[r * h..(r + 1) * h], false)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&up24, r, &mut du[r * h..(r + 1) * h], false)
                    .unwrap();
            }
            for r in 0..h {
                dubu_core::dequantize_uprog24_row(
                    &dp24,
                    r,
                    &mut dd[r * d_ff..(r + 1) * d_ff],
                    false,
                )
                .unwrap();
            }
            g_p24_deq.push(dg);
            u_p24_deq.push(du);
            d_p24_deq.push(dd);

            let gu3 = dubu_core::quantize_u3_tmac_64(&wg, d_ff, h).unwrap();
            let uu3 = dubu_core::quantize_u3_tmac_64(&wu, d_ff, h).unwrap();
            let du3 = dubu_core::quantize_u3_tmac_64(&wd, h, d_ff).unwrap();
            g_u3_bp.extend_from_slice(&gu3.bitplanes);
            g_u3_sc.extend_from_slice(&gu3.scales);
            u_u3_bp.extend_from_slice(&uu3.bitplanes);
            u_u3_sc.extend_from_slice(&uu3.scales);
            d_u3_bp.extend_from_slice(&du3.bitplanes);
            d_u3_sc.extend_from_slice(&du3.scales);

            let mut dg3 = vec![0.0f32; d_ff * h];
            let mut du3f = vec![0.0f32; d_ff * h];
            let mut dd3 = vec![0.0f32; h * d_ff];
            for r in 0..d_ff {
                dubu_core::dequantize_u3_tmac_64_row(&gu3, r, &mut dg3[r * h..(r + 1) * h])
                    .unwrap();
                dubu_core::dequantize_u3_tmac_64_row(&uu3, r, &mut du3f[r * h..(r + 1) * h])
                    .unwrap();
            }
            for r in 0..h {
                dubu_core::dequantize_u3_tmac_64_row(&du3, r, &mut dd3[r * d_ff..(r + 1) * d_ff])
                    .unwrap();
            }
            g_u3_deq.push(dg3);
            u_u3_deq.push(du3f);
            d_u3_deq.push(dd3);

            let gu2 = dubu_core::quantize_u2_tmac(&wg, d_ff, h).unwrap();
            let uu2 = dubu_core::quantize_u2_tmac(&wu, d_ff, h).unwrap();
            let du2 = dubu_core::quantize_u2_tmac(&wd, h, d_ff).unwrap();
            g_u2_bp.extend_from_slice(&gu2.bitplanes);
            g_u2_sc.extend_from_slice(&gu2.scales);
            u_u2_bp.extend_from_slice(&uu2.bitplanes);
            u_u2_sc.extend_from_slice(&uu2.scales);
            d_u2_bp.extend_from_slice(&du2.bitplanes);
            d_u2_sc.extend_from_slice(&du2.scales);

            let mut dg2 = vec![0.0f32; d_ff * h];
            let mut du2f = vec![0.0f32; d_ff * h];
            let mut dd2 = vec![0.0f32; h * d_ff];
            for r in 0..d_ff {
                dubu_core::dequantize_u2_tmac_row(&gu2, r, &mut dg2[r * h..(r + 1) * h]).unwrap();
                dubu_core::dequantize_u2_tmac_row(&uu2, r, &mut du2f[r * h..(r + 1) * h]).unwrap();
            }
            for r in 0..h {
                dubu_core::dequantize_u2_tmac_row(&du2, r, &mut dd2[r * d_ff..(r + 1) * d_ff])
                    .unwrap();
            }
            g_u2_deq.push(dg2);
            u_u2_deq.push(du2f);
            d_u2_deq.push(dd2);

            let q_rows = |src: &[f32], rows: usize, cols: usize| -> (Vec<u8>, Vec<f32>) {
                let rb = dubu_core::DType::Q8_0.row_bytes(cols).unwrap();
                let mut raw = vec![0u8; rows * rb];
                let mut deq = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    let row = &src[r * cols..(r + 1) * cols];
                    for (sb, blk) in raw[r * rb..(r + 1) * rb]
                        .as_chunks_mut::<34>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        let sl = &row[sb * 32..(sb + 1) * 32];
                        let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                        blk[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                        for (j, &v) in sl.iter().enumerate() {
                            blk[2 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                        }
                    }
                    dubu_core::dequantize_row(
                        dubu_core::DType::Q8_0,
                        &raw[r * rb..(r + 1) * rb],
                        &mut deq[r * cols..(r + 1) * cols],
                    )
                    .unwrap();
                }
                (raw, deq)
            };
            let (gq_r, gq_d) = q_rows(&wg, d_ff, h);
            let (uq_r, uq_d) = q_rows(&wu, d_ff, h);
            let (dq_r, dq_d) = q_rows(&wd, h, d_ff);
            g_q8_raw.extend_from_slice(&gq_r);
            u_q8_raw.extend_from_slice(&uq_r);
            d_q8_raw.extend_from_slice(&dq_r);
            g_q8_deq.push(gq_d);
            u_q8_deq.push(uq_d);
            d_q8_deq.push(dq_d);
        }

        let rep_g = dubu_core::repack_q8_0_multi_into(
            &[(&g_q8_raw, n_exp * d_ff)],
            h,
            false,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let rep_u = dubu_core::repack_q8_0_multi_into(
            &[(&u_q8_raw, n_exp * d_ff)],
            h,
            false,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();
        let rep_d = dubu_core::repack_q8_0_multi_into(
            &[(&d_q8_raw, n_exp * h)],
            d_ff,
            false,
            Vec::new(),
            Vec::new(),
        )
        .unwrap();

        let gg_p24_hi = dev.create_u32(&g_p24_hi);
        let gg_p24_lo = dev.create_u32(&g_p24_lo);
        let gg_p24_sc = dev.create_u32(&g_p24_sc);
        let gu_p24_hi = dev.create_u32(&u_p24_hi);
        let gu_p24_lo = dev.create_u32(&u_p24_lo);
        let gu_p24_sc = dev.create_u32(&u_p24_sc);
        let gd_p24_hi = dev.create_u32(&d_p24_hi);
        let gd_p24_lo = dev.create_u32(&d_p24_lo);
        let gd_p24_sc = dev.create_u32(&d_p24_sc);

        let gg_u3_bp = dev.create_u32(&g_u3_bp);
        let gg_u3_sc = dev.create_u32(&g_u3_sc);
        let gu_u3_bp = dev.create_u32(&u_u3_bp);
        let gu_u3_sc = dev.create_u32(&u_u3_sc);
        let gd_u3_bp = dev.create_u32(&d_u3_bp);
        let gd_u3_sc = dev.create_u32(&d_u3_sc);

        let gg_u2_bp = dev.create_u32(&g_u2_bp);
        let gg_u2_sc = dev.create_u32(&g_u2_sc);
        let gu_u2_bp = dev.create_u32(&u_u2_bp);
        let gu_u2_sc = dev.create_u32(&u_u2_sc);
        let gd_u2_bp = dev.create_u32(&d_u2_bp);
        let gd_u2_sc = dev.create_u32(&d_u2_sc);

        let gg_q8_qs = dev.create_u32_from_vec_u8(rep_g.qs);
        let gg_q8_sc = dev.create_u32_from_vec_u8(rep_g.scales);
        let gu_q8_qs = dev.create_u32_from_vec_u8(rep_u.qs);
        let gu_q8_sc = dev.create_u32_from_vec_u8(rep_u.scales);
        let gd_q8_qs = dev.create_u32_from_vec_u8(rep_d.qs);
        let gd_q8_sc = dev.create_u32_from_vec_u8(rep_d.scales);

        let gf32 = dev.create_f32(&g_f32.concat());
        let uf32 = dev.create_f32(&u_f32.concat());
        let df32 = dev.create_f32(&d_f32.concat());

        for batch in [2usize, 64usize] {
            let x: Vec<f32> = (0..batch * h)
                .map(|i| (((i * 13 + 5) % 61) as f32 - 30.0) * 0.05)
                .collect();
            let mut tidx = Vec::with_capacity(batch * k_used);
            let mut tw = Vec::with_capacity(batch * k_used);
            for t in 0..batch {
                tidx.push(((t * 3) % n_exp) as u32);
                tidx.push(((t * 3 + 2) % n_exp) as u32);
                tw.push(0.65);
                tw.push(0.35);
            }
            let gx = dev.create_f32(&x);
            let gx_rot = dev.empty_f32(batch * h);
            uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
            let gtidx = dev.create_u32(&tidx);
            let gtw = dev.create_f32(&tw);
            let gact = dev.empty_f32(batch * k_used * d_ff);
            let gact_rot = dev.empty_f32(batch * k_used * d_ff);
            let gout = dev.empty_f32(batch * h);

            // 1) F32 SiTU parity
            moe::moe_forward_f32_packed_act(
                &dev,
                &gf32,
                &uf32,
                &df32,
                &gx,
                &gtidx,
                &gtw,
                &gact,
                None,
                &gout,
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            let exp_f32 = cpu_moe(&x, &tidx, &tw, &g_f32, &u_f32, &d_f32, batch);
            let diff_f32 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_f32);
            assert!(diff_f32 < 1e-3, "f32 SiTU b={batch} diff={diff_f32}");

            // 2) Q8_0SoA SiTU parity
            moe::moe_stage1_q8_0_soa_f32_situ(
                &dev,
                &gg_q8_qs,
                &gg_q8_sc,
                &gu_q8_qs,
                &gu_q8_sc,
                &gx,
                &gtidx,
                &gact,
                batch,
                h,
                d_ff,
                k_used,
                rep_g.qs_row_stride_u32,
                rep_g.scales_per_row_u32,
                beta,
                linear_beta,
            );
            moe::moe_stage2_q8_0_soa_f32(
                &dev,
                &gd_q8_qs,
                &gd_q8_sc,
                &gact,
                &gtidx,
                &gtw,
                &gout,
                batch,
                h,
                d_ff,
                k_used,
                rep_d.qs_row_stride_u32,
                rep_d.scales_per_row_u32,
            );
            let exp_q8 = cpu_moe(&x, &tidx, &tw, &g_q8_deq, &u_q8_deq, &d_q8_deq, batch);
            let diff_q8 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_q8);
            assert!(diff_q8 < 2e-2, "q8_0_soa SiTU b={batch} diff={diff_q8}");

            // 3) U_PROG24 SiTU parity
            let gslot = dev.empty_f32(batch * k_used * h);
            moe::moe_stage1_uprog24_act(
                &dev,
                &gg_p24_hi,
                &gg_p24_lo,
                &gg_p24_sc,
                &gu_p24_hi,
                &gu_p24_lo,
                &gu_p24_sc,
                &gx_rot,
                &gtidx,
                None,
                &gact,
                Some(&gact_rot),
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
                false,
            );
            moe::moe_stage2_uprog24_ex(
                &dev,
                &gd_p24_hi,
                &gd_p24_lo,
                &gd_p24_sc,
                &gact_rot,
                &gtidx,
                &gtw,
                None,
                Some(&gslot),
                None,
                &gout,
                batch,
                h,
                d_ff,
                k_used,
                false,
            );
            let exp_p24 = cpu_moe(&x, &tidx, &tw, &g_p24_deq, &u_p24_deq, &d_p24_deq, batch);
            let diff_p24 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_p24);
            assert!(diff_p24 < 0.08, "u_prog24 SiTU b={batch} diff={diff_p24}");

            // 4) U3_TMAC_64 SiTU parity
            moe::moe_stage1_u3_tmac_64_act(
                &dev,
                &gg_u3_bp,
                &gg_u3_sc,
                &gu_u3_bp,
                &gu_u3_sc,
                &gx_rot,
                &gtidx,
                None,
                &gact,
                Some(&gact_rot),
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            moe::moe_stage2_u3_tmac_64(
                &dev, &gd_u3_bp, &gd_u3_sc, &gact_rot, &gtidx, &gtw, None, &gout, batch, h, d_ff,
                k_used,
            );
            let exp_u3 = cpu_moe(&x, &tidx, &tw, &g_u3_deq, &u_u3_deq, &d_u3_deq, batch);
            let diff_u3 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_u3);
            assert!(diff_u3 < 0.08, "u3_tmac_64 SiTU b={batch} diff={diff_u3}");

            // 5) U2_TMAC SiTU parity
            moe::moe_stage1_u2_tmac_act(
                &dev,
                &gg_u2_bp,
                &gg_u2_sc,
                &gu_u2_bp,
                &gu_u2_sc,
                &gx_rot,
                &gtidx,
                &gact,
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            uma_quant_kernels::fwht_rows_block32(&dev, &gact, &gact_rot, batch * k_used * d_ff);
            moe::moe_stage2_u2_tmac(
                &dev, &gd_u2_bp, &gd_u2_sc, &gact_rot, &gtidx, &gtw, None, &gout, batch, h, d_ff,
                k_used,
            );
            let exp_u2 = cpu_moe(&x, &tidx, &tw, &g_u2_deq, &u_u2_deq, &d_u2_deq, batch);
            let diff_u2 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_u2);
            assert!(diff_u2 < 0.08, "u2_tmac SiTU b={batch} diff={diff_u2}");

            // 6) Mixed precision: U2_TMAC Stage1 -> U3_TMAC_64 Stage2, and U3_TMAC_64 Stage1 -> U_PROG24 Stage2
            moe::moe_stage1_u2_tmac_act(
                &dev,
                &gg_u2_bp,
                &gg_u2_sc,
                &gu_u2_bp,
                &gu_u2_sc,
                &gx_rot,
                &gtidx,
                &gact,
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            uma_quant_kernels::fwht_rows_block32(&dev, &gact, &gact_rot, batch * k_used * d_ff);
            moe::moe_stage2_u3_tmac_64(
                &dev, &gd_u3_bp, &gd_u3_sc, &gact_rot, &gtidx, &gtw, None, &gout, batch, h, d_ff,
                k_used,
            );
            let exp_m23 = cpu_moe(&x, &tidx, &tw, &g_u2_deq, &u_u2_deq, &d_u3_deq, batch);
            let diff_m23 = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_m23);
            assert!(
                diff_m23 < 0.08,
                "mixed u2->u3 SiTU b={batch} diff={diff_m23}"
            );

            moe::moe_stage1_u3_tmac_64_act(
                &dev,
                &gg_u3_bp,
                &gg_u3_sc,
                &gu_u3_bp,
                &gu_u3_sc,
                &gx_rot,
                &gtidx,
                None,
                &gact,
                Some(&gact_rot),
                batch,
                h,
                d_ff,
                k_used,
                beta,
                linear_beta,
                2,
            );
            moe::moe_stage2_uprog24_ex(
                &dev,
                &gd_p24_hi,
                &gd_p24_lo,
                &gd_p24_sc,
                &gact_rot,
                &gtidx,
                &gtw,
                None,
                Some(&gslot),
                None,
                &gout,
                batch,
                h,
                d_ff,
                k_used,
                false,
            );
            let exp_m3p = cpu_moe(&x, &tidx, &tw, &g_u3_deq, &u_u3_deq, &d_p24_deq, batch);
            let diff_m3p = max_abs_diff(&dev.read_f32(&gout).unwrap(), &exp_m3p);
            assert!(
                diff_m3p < 0.08,
                "mixed u3->uprog24 SiTU b={batch} diff={diff_m3p}"
            );
        }

        // Cover Wave32 WMMA tile16 path (h % 128 == 0, d_ff % 128 == 0, batch >= 8) on SiTU.
        let wh = 128usize;
        let wd_ff = 128usize;
        let wk = 2usize;
        let wn_exp = 4usize;
        let wbatch = 8usize;
        let mut wg_p24_hi = Vec::new();
        let mut wg_p24_lo = Vec::new();
        let mut wg_p24_sc = Vec::new();
        let mut wu_p24_hi = Vec::new();
        let mut wu_p24_lo = Vec::new();
        let mut wu_p24_sc = Vec::new();
        let mut wd_p24_hi = Vec::new();
        let mut wd_p24_lo = Vec::new();
        let mut wd_p24_sc = Vec::new();
        let mut wg_u3_bp = Vec::new();
        let mut wg_u3_sc = Vec::new();
        let mut wu_u3_bp = Vec::new();
        let mut wu_u3_sc = Vec::new();
        let mut wd_u3_bp = Vec::new();
        let mut wd_u3_sc = Vec::new();
        let mut wg_u2_bp = Vec::new();
        let mut wg_u2_sc = Vec::new();
        let mut wu_u2_bp = Vec::new();
        let mut wu_u2_sc = Vec::new();
        let mut wd_u2_bp = Vec::new();
        let mut wd_u2_sc = Vec::new();
        let mut wg_p24_d = Vec::new();
        let mut wu_p24_d = Vec::new();
        let mut wd_p24_d = Vec::new();
        let mut wg_u3_d = Vec::new();
        let mut wu_u3_d = Vec::new();
        let mut wd_u3_d = Vec::new();
        let mut wg_u2_d = Vec::new();
        let mut wu_u2_d = Vec::new();
        let mut wd_u2_d = Vec::new();

        for e in 0..wn_exp {
            let wg: Vec<f32> = (0..wd_ff * wh)
                .map(|i| (((i * 7 + e * 13) % 43) as f32 - 21.0) * 0.012)
                .collect();
            let wu: Vec<f32> = (0..wd_ff * wh)
                .map(|i| (((i * 11 + e * 5) % 41) as f32 - 20.0) * 0.012)
                .collect();
            let wd: Vec<f32> = (0..wh * wd_ff)
                .map(|i| (((i * 17 + e * 3) % 47) as f32 - 23.0) * 0.012)
                .collect();

            let gp = dubu_core::quantize_uprog24(&wg, wd_ff, wh).unwrap();
            let up = dubu_core::quantize_uprog24(&wu, wd_ff, wh).unwrap();
            let dp = dubu_core::quantize_uprog24(&wd, wh, wd_ff).unwrap();
            wg_p24_hi.extend_from_slice(&gp.plane_hi);
            wg_p24_lo.extend_from_slice(&gp.plane_lo);
            wg_p24_sc.extend_from_slice(&gp.scales);
            wu_p24_hi.extend_from_slice(&up.plane_hi);
            wu_p24_lo.extend_from_slice(&up.plane_lo);
            wu_p24_sc.extend_from_slice(&up.scales);
            wd_p24_hi.extend_from_slice(&dp.plane_hi);
            wd_p24_lo.extend_from_slice(&dp.plane_lo);
            wd_p24_sc.extend_from_slice(&dp.scales);
            let mut dgp = vec![0.0f32; wd_ff * wh];
            let mut dup = vec![0.0f32; wd_ff * wh];
            let mut ddp = vec![0.0f32; wh * wd_ff];
            for r in 0..wd_ff {
                dubu_core::dequantize_uprog24_row(&gp, r, &mut dgp[r * wh..(r + 1) * wh], false)
                    .unwrap();
                dubu_core::dequantize_uprog24_row(&up, r, &mut dup[r * wh..(r + 1) * wh], false)
                    .unwrap();
            }
            for r in 0..wh {
                dubu_core::dequantize_uprog24_row(
                    &dp,
                    r,
                    &mut ddp[r * wd_ff..(r + 1) * wd_ff],
                    false,
                )
                .unwrap();
            }
            wg_p24_d.push(dgp);
            wu_p24_d.push(dup);
            wd_p24_d.push(ddp);

            let gu = dubu_core::quantize_u3_tmac_64(&wg, wd_ff, wh).unwrap();
            let uu = dubu_core::quantize_u3_tmac_64(&wu, wd_ff, wh).unwrap();
            let du = dubu_core::quantize_u3_tmac_64(&wd, wh, wd_ff).unwrap();
            wg_u3_bp.extend_from_slice(&gu.bitplanes);
            wg_u3_sc.extend_from_slice(&gu.scales);
            wu_u3_bp.extend_from_slice(&uu.bitplanes);
            wu_u3_sc.extend_from_slice(&uu.scales);
            wd_u3_bp.extend_from_slice(&du.bitplanes);
            wd_u3_sc.extend_from_slice(&du.scales);
            let mut dgu = vec![0.0f32; wd_ff * wh];
            let mut duu = vec![0.0f32; wd_ff * wh];
            let mut ddu = vec![0.0f32; wh * wd_ff];
            for r in 0..wd_ff {
                dubu_core::dequantize_u3_tmac_64_row(&gu, r, &mut dgu[r * wh..(r + 1) * wh])
                    .unwrap();
                dubu_core::dequantize_u3_tmac_64_row(&uu, r, &mut duu[r * wh..(r + 1) * wh])
                    .unwrap();
            }
            for r in 0..wh {
                dubu_core::dequantize_u3_tmac_64_row(&du, r, &mut ddu[r * wd_ff..(r + 1) * wd_ff])
                    .unwrap();
            }
            wg_u3_d.push(dgu);
            wu_u3_d.push(duu);
            wd_u3_d.push(ddu);

            let gu2 = dubu_core::quantize_u2_tmac(&wg, wd_ff, wh).unwrap();
            let uu2 = dubu_core::quantize_u2_tmac(&wu, wd_ff, wh).unwrap();
            let du2 = dubu_core::quantize_u2_tmac(&wd, wh, wd_ff).unwrap();
            wg_u2_bp.extend_from_slice(&gu2.bitplanes);
            wg_u2_sc.extend_from_slice(&gu2.scales);
            wu_u2_bp.extend_from_slice(&uu2.bitplanes);
            wu_u2_sc.extend_from_slice(&uu2.scales);
            wd_u2_bp.extend_from_slice(&du2.bitplanes);
            wd_u2_sc.extend_from_slice(&du2.scales);
            let mut dgu2 = vec![0.0f32; wd_ff * wh];
            let mut duu2 = vec![0.0f32; wd_ff * wh];
            let mut ddu2 = vec![0.0f32; wh * wd_ff];
            for r in 0..wd_ff {
                dubu_core::dequantize_u2_tmac_row(&gu2, r, &mut dgu2[r * wh..(r + 1) * wh])
                    .unwrap();
                dubu_core::dequantize_u2_tmac_row(&uu2, r, &mut duu2[r * wh..(r + 1) * wh])
                    .unwrap();
            }
            for r in 0..wh {
                dubu_core::dequantize_u2_tmac_row(&du2, r, &mut ddu2[r * wd_ff..(r + 1) * wd_ff])
                    .unwrap();
            }
            wg_u2_d.push(dgu2);
            wu_u2_d.push(duu2);
            wd_u2_d.push(ddu2);
        }

        let wgg_p_hi = dev.create_u32(&wg_p24_hi);
        let wgg_p_lo = dev.create_u32(&wg_p24_lo);
        let wgg_p_sc = dev.create_u32(&wg_p24_sc);
        let wgu_p_hi = dev.create_u32(&wu_p24_hi);
        let wgu_p_lo = dev.create_u32(&wu_p24_lo);
        let wgu_p_sc = dev.create_u32(&wu_p24_sc);
        let wgd_p_hi = dev.create_u32(&wd_p24_hi);
        let wgd_p_lo = dev.create_u32(&wd_p24_lo);
        let wgd_p_sc = dev.create_u32(&wd_p24_sc);
        let wgg_u3_bp = dev.create_u32(&wg_u3_bp);
        let wgg_u3_sc = dev.create_u32(&wg_u3_sc);
        let wgu_u3_bp = dev.create_u32(&wu_u3_bp);
        let wgu_u3_sc = dev.create_u32(&wu_u3_sc);
        let wgd_u3_bp = dev.create_u32(&wd_u3_bp);
        let wgd_u3_sc = dev.create_u32(&wd_u3_sc);
        let wgg_u2_bp = dev.create_u32(&wg_u2_bp);
        let wgg_u2_sc = dev.create_u32(&wg_u2_sc);
        let wgu_u2_bp = dev.create_u32(&wu_u2_bp);
        let wgu_u2_sc = dev.create_u32(&wu_u2_sc);
        let wgd_u2_bp = dev.create_u32(&wd_u2_bp);
        let wgd_u2_sc = dev.create_u32(&wd_u2_sc);
        let wgtile_meta = dev.empty_u32(896 * 34);
        let wgtile_cnt = dev.empty_u32(1);
        let wgtiles = Some((&wgtile_meta, &wgtile_cnt));

        let wx: Vec<f32> = (0..wbatch * wh)
            .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let mut wtidx = Vec::with_capacity(wbatch * wk);
        let mut wtw = Vec::with_capacity(wbatch * wk);
        for t in 0..wbatch {
            wtidx.push(((t * 3) % wn_exp) as u32);
            wtidx.push(((t * 3 + 2) % wn_exp) as u32);
            wtw.push(0.65);
            wtw.push(0.35);
        }
        let wgx = dev.create_f32(&wx);
        let wgx_rot = dev.empty_f32(wbatch * wh);
        uma_quant_kernels::fwht_rows_block32(&dev, &wgx, &wgx_rot, wbatch * wh);
        let wgtidx = dev.create_u32(&wtidx);
        let wgtw = dev.create_f32(&wtw);
        let wgact = dev.empty_f32(wbatch * wk * wd_ff);
        let wgact_rot = dev.empty_f32(wbatch * wk * wd_ff);
        let wgslot = dev.empty_f32(wbatch * wk * wh);
        let wgout = dev.empty_f32(wbatch * wh);
        let tiles_prebuilt =
            moe::moe_wmma_tile16_eligible(&dev, wbatch, wh, wd_ff, wk, wgx_rot.len);
        let wcpu = |g: &[Vec<f32>], u: &[Vec<f32>], d: &[Vec<f32>]| -> Vec<f32> {
            let mut out = vec![0.0f32; wbatch * wh];
            for t in 0..wbatch {
                let xrow = &wx[t * wh..(t + 1) * wh];
                for slot in 0..wk {
                    let e = wtidx[t * wk + slot] as usize;
                    let w = wtw[t * wk + slot];
                    let mut act_row = vec![0.0f32; wd_ff];
                    for r in 0..wd_ff {
                        let gs: f32 = (0..wh).map(|c| g[e][r * wh + c] * xrow[c]).sum();
                        let us: f32 = (0..wh).map(|c| u[e][r * wh + c] * xrow[c]).sum();
                        let gcap = beta * (gs / beta).tanh();
                        let sig = 1.0f32 / (1.0f32 + (-gs).exp());
                        let ucap = if linear_beta > 0.0 {
                            linear_beta * (us / linear_beta).tanh()
                        } else {
                            us
                        };
                        act_row[r] = gcap * sig * ucap;
                    }
                    for r in 0..wh {
                        let ds: f32 = (0..wd_ff).map(|c| d[e][r * wd_ff + c] * act_row[c]).sum();
                        out[t * wh + r] += w * ds;
                    }
                }
            }
            out
        };

        moe::moe_stage1_uprog24_act(
            &dev,
            &wgg_p_hi,
            &wgg_p_lo,
            &wgg_p_sc,
            &wgu_p_hi,
            &wgu_p_lo,
            &wgu_p_sc,
            &wgx_rot,
            &wgtidx,
            None,
            &wgact,
            Some(&wgact_rot),
            wbatch,
            wh,
            wd_ff,
            wk,
            beta,
            linear_beta,
            2,
            false,
        );
        moe::moe_stage2_uprog24_ex(
            &dev,
            &wgd_p_hi,
            &wgd_p_lo,
            &wgd_p_sc,
            &wgact_rot,
            &wgtidx,
            &wgtw,
            None,
            Some(&wgslot),
            None,
            &wgout,
            wbatch,
            wh,
            wd_ff,
            wk,
            false,
        );
        let diff_wp = max_abs_diff(
            &dev.read_f32(&wgout).unwrap(),
            &wcpu(&wg_p24_d, &wu_p24_d, &wd_p24_d),
        );
        assert!(diff_wp < 0.08, "wmma tile16 u_prog24 SiTU diff={diff_wp}");

        moe::moe_stage1_u3_tmac_64_act(
            &dev,
            &wgg_u3_bp,
            &wgg_u3_sc,
            &wgu_u3_bp,
            &wgu_u3_sc,
            &wgx_rot,
            &wgtidx,
            wgtiles,
            &wgact,
            Some(&wgact_rot),
            wbatch,
            wh,
            wd_ff,
            wk,
            beta,
            linear_beta,
            2,
        );
        moe::moe_stage2_u3_tmac_64_ex(
            &dev,
            &wgd_u3_bp,
            &wgd_u3_sc,
            &wgact_rot,
            &wgtidx,
            &wgtw,
            None,
            Some(&wgslot),
            wgtiles,
            tiles_prebuilt,
            &wgout,
            wbatch,
            wh,
            wd_ff,
            wk,
        );
        let diff_wu3 = max_abs_diff(
            &dev.read_f32(&wgout).unwrap(),
            &wcpu(&wg_u3_d, &wu_u3_d, &wd_u3_d),
        );
        assert!(
            diff_wu3 < 0.08,
            "wmma tile16 u3_tmac_64 SiTU diff={diff_wu3}"
        );

        moe::moe_stage1_u2_tmac_act_ex(
            &dev,
            &wgg_u2_bp,
            &wgg_u2_sc,
            &wgu_u2_bp,
            &wgu_u2_sc,
            &wgx_rot,
            &wgtidx,
            wgtiles,
            &wgact,
            Some(&wgact_rot),
            wbatch,
            wh,
            wd_ff,
            wk,
            beta,
            linear_beta,
            2,
        );
        moe::moe_stage2_u2_tmac_ex(
            &dev,
            &wgd_u2_bp,
            &wgd_u2_sc,
            &wgact_rot,
            &wgtidx,
            &wgtw,
            None,
            Some(&wgslot),
            wgtiles,
            tiles_prebuilt,
            &wgout,
            wbatch,
            wh,
            wd_ff,
            wk,
        );
        let diff_wu2 = max_abs_diff(
            &dev.read_f32(&wgout).unwrap(),
            &wcpu(&wg_u2_d, &wu_u2_d, &wd_u2_d),
        );
        assert!(diff_wu2 < 0.08, "wmma tile16 u2_tmac SiTU diff={diff_wu2}");

        moe::moe_stage1_u2_tmac_act_ex(
            &dev,
            &wgg_u2_bp,
            &wgg_u2_sc,
            &wgu_u2_bp,
            &wgu_u2_sc,
            &wgx_rot,
            &wgtidx,
            wgtiles,
            &wgact,
            Some(&wgact_rot),
            wbatch,
            wh,
            wd_ff,
            wk,
            beta,
            linear_beta,
            2,
        );
        moe::moe_stage2_u3_tmac_64_ex(
            &dev,
            &wgd_u3_bp,
            &wgd_u3_sc,
            &wgact_rot,
            &wgtidx,
            &wgtw,
            None,
            Some(&wgslot),
            wgtiles,
            tiles_prebuilt,
            &wgout,
            wbatch,
            wh,
            wd_ff,
            wk,
        );
        let diff_w23 = max_abs_diff(
            &dev.read_f32(&wgout).unwrap(),
            &wcpu(&wg_u2_d, &wu_u2_d, &wd_u3_d),
        );
        assert!(diff_w23 < 0.08, "wmma tile16 u2->u3 SiTU diff={diff_w23}");

        moe::moe_stage1_u3_tmac_64_act(
            &dev,
            &wgg_u3_bp,
            &wgg_u3_sc,
            &wgu_u3_bp,
            &wgu_u3_sc,
            &wgx_rot,
            &wgtidx,
            None,
            &wgact,
            Some(&wgact_rot),
            wbatch,
            wh,
            wd_ff,
            wk,
            beta,
            linear_beta,
            2,
        );
        moe::moe_stage2_uprog24_ex(
            &dev,
            &wgd_p_hi,
            &wgd_p_lo,
            &wgd_p_sc,
            &wgact_rot,
            &wgtidx,
            &wgtw,
            None,
            Some(&wgslot),
            None,
            &wgout,
            wbatch,
            wh,
            wd_ff,
            wk,
            false,
        );
        let diff_wmix = max_abs_diff(
            &dev.read_f32(&wgout).unwrap(),
            &wcpu(&wg_u3_d, &wu_u3_d, &wd_p24_d),
        );
        assert!(
            diff_wmix < 0.08,
            "wmma tile16 u3->uprog24 SiTU diff={diff_wmix}"
        );
    }

    #[ignore]
    #[test]
    fn bench_inkling2_small_stages() {
        let dev = test_device();
        let h = 4608usize;
        let d_ff = 1152usize; // TP=2 per-rank expert_intermediate_size (2304 / 2)
        let k_used = 8usize;
        let n_exp = 16usize; // active pool representing 8..16 unique active experts per step
        let beta = 4.0f32;
        let linear_beta = 25.0f32;
        let v_padded = 201_024usize;
        let v_unpadded = 200_058usize;
        let warmup = 3usize;
        let iters = 15usize;

        println!(
            "device={} plane={} profile_bw={:.1} GB/s",
            dev.fingerprint, dev.profile.plane_dim, dev.profile.estimated_bandwidth_gbs
        );

        let mut g_f32_flat = Vec::with_capacity(n_exp * d_ff * h);
        let mut u_f32_flat = Vec::with_capacity(n_exp * d_ff * h);
        let mut d_f32_flat = Vec::with_capacity(n_exp * h * d_ff);

        let mut g_p24_hi = Vec::new();
        let mut g_p24_lo = Vec::new();
        let mut g_p24_sc = Vec::new();
        let mut u_p24_hi = Vec::new();
        let mut u_p24_lo = Vec::new();
        let mut u_p24_sc = Vec::new();
        let mut d_p24_hi = Vec::new();
        let mut d_p24_lo = Vec::new();
        let mut d_p24_sc = Vec::new();

        let mut g_u3_bp = Vec::new();
        let mut g_u3_sc = Vec::new();
        let mut u_u3_bp = Vec::new();
        let mut u_u3_sc = Vec::new();
        let mut d_u3_bp = Vec::new();
        let mut d_u3_sc = Vec::new();

        let mut g_u2_bp = Vec::new();
        let mut g_u2_sc = Vec::new();
        let mut u_u2_bp = Vec::new();
        let mut u_u2_sc = Vec::new();
        let mut d_u2_bp = Vec::new();
        let mut d_u2_sc = Vec::new();

        let rb_h = dubu_core::DType::Q8_0.row_bytes(h).unwrap();
        let rb_d = dubu_core::DType::Q8_0.row_bytes(d_ff).unwrap();
        let mut g_q8_raw = Vec::with_capacity(n_exp * d_ff * rb_h);
        let mut u_q8_raw = Vec::with_capacity(n_exp * d_ff * rb_h);
        let mut d_q8_raw = Vec::with_capacity(n_exp * h * rb_d);

        let mut seed = 0x494B_3253_0001u64;
        let next_w = |s: &mut u64| -> f32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((*s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.08
        };
        let q_rows_into = |src: &[f32], rows: usize, cols: usize, dst: &mut Vec<u8>| {
            let rb = dubu_core::DType::Q8_0.row_bytes(cols).unwrap();
            let base = dst.len();
            dst.resize(base + rows * rb, 0);
            for r in 0..rows {
                let row = &src[r * cols..(r + 1) * cols];
                for (sb, blk) in dst[base + r * rb..base + (r + 1) * rb]
                    .as_chunks_mut::<34>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let sl = &row[sb * 32..(sb + 1) * 32];
                    let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let d = if amax > 0.0 { amax / 127.0 } else { 0.0 };
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    blk[..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    for (j, &v) in sl.iter().enumerate() {
                        blk[2 + j] = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
                    }
                }
            }
        };

        for _ in 0..n_exp {
            let wg: Vec<f32> = (0..d_ff * h).map(|_| next_w(&mut seed)).collect();
            let wu: Vec<f32> = (0..d_ff * h).map(|_| next_w(&mut seed)).collect();
            let wd: Vec<f32> = (0..h * d_ff).map(|_| next_w(&mut seed)).collect();

            g_f32_flat.extend_from_slice(&wg);
            u_f32_flat.extend_from_slice(&wu);
            d_f32_flat.extend_from_slice(&wd);

            let gp24 = dubu_core::quantize_uprog24(&wg, d_ff, h).unwrap();
            let up24 = dubu_core::quantize_uprog24(&wu, d_ff, h).unwrap();
            let dp24 = dubu_core::quantize_uprog24(&wd, h, d_ff).unwrap();
            g_p24_hi.extend_from_slice(&gp24.plane_hi);
            g_p24_lo.extend_from_slice(&gp24.plane_lo);
            g_p24_sc.extend_from_slice(&gp24.scales);
            u_p24_hi.extend_from_slice(&up24.plane_hi);
            u_p24_lo.extend_from_slice(&up24.plane_lo);
            u_p24_sc.extend_from_slice(&up24.scales);
            d_p24_hi.extend_from_slice(&dp24.plane_hi);
            d_p24_lo.extend_from_slice(&dp24.plane_lo);
            d_p24_sc.extend_from_slice(&dp24.scales);

            let gu3 = dubu_core::quantize_u3_tmac_64(&wg, d_ff, h).unwrap();
            let uu3 = dubu_core::quantize_u3_tmac_64(&wu, d_ff, h).unwrap();
            let du3 = dubu_core::quantize_u3_tmac_64(&wd, h, d_ff).unwrap();
            g_u3_bp.extend_from_slice(&gu3.bitplanes);
            g_u3_sc.extend_from_slice(&gu3.scales);
            u_u3_bp.extend_from_slice(&uu3.bitplanes);
            u_u3_sc.extend_from_slice(&uu3.scales);
            d_u3_bp.extend_from_slice(&du3.bitplanes);
            d_u3_sc.extend_from_slice(&du3.scales);

            let gu2 = dubu_core::quantize_u2_tmac(&wg, d_ff, h).unwrap();
            let uu2 = dubu_core::quantize_u2_tmac(&wu, d_ff, h).unwrap();
            let du2 = dubu_core::quantize_u2_tmac(&wd, h, d_ff).unwrap();
            g_u2_bp.extend_from_slice(&gu2.bitplanes);
            g_u2_sc.extend_from_slice(&gu2.scales);
            u_u2_bp.extend_from_slice(&uu2.bitplanes);
            u_u2_sc.extend_from_slice(&uu2.scales);
            d_u2_bp.extend_from_slice(&du2.bitplanes);
            d_u2_sc.extend_from_slice(&du2.scales);

            q_rows_into(&wg, d_ff, h, &mut g_q8_raw);
            q_rows_into(&wu, d_ff, h, &mut u_q8_raw);
            q_rows_into(&wd, h, d_ff, &mut d_q8_raw);
        }

        // Compute F32 reference outputs before freeing F32 weight buffers.
        let batches = [1usize, 8usize];
        let mut inputs = Vec::new();
        let mut refs = Vec::new();
        {
            let gf32 = dev.create_f32(&g_f32_flat);
            let uf32 = dev.create_f32(&u_f32_flat);
            let df32 = dev.create_f32(&d_f32_flat);
            drop(g_f32_flat);
            drop(u_f32_flat);
            drop(d_f32_flat);

            for &batch in &batches {
                let x: Vec<f32> = (0..batch * h).map(|_| next_w(&mut seed) * 4.0).collect();
                let mut tidx = Vec::with_capacity(batch * k_used);
                let mut tw = Vec::with_capacity(batch * k_used);
                for t in 0..batch {
                    for j in 0..k_used {
                        tidx.push(((t + j * 2) % n_exp) as u32);
                        tw.push(0.5 + 0.1 * ((j % 4) as f32));
                    }
                }
                let gx = dev.create_f32(&x);
                let gtidx = dev.create_u32(&tidx);
                let gtw = dev.create_f32(&tw);
                let gact = dev.empty_f32(batch * k_used * d_ff);
                let gout = dev.empty_f32(batch * h);
                moe::moe_forward_f32_packed_act(
                    &dev,
                    &gf32,
                    &uf32,
                    &df32,
                    &gx,
                    &gtidx,
                    &gtw,
                    &gact,
                    None,
                    &gout,
                    batch,
                    h,
                    d_ff,
                    k_used,
                    beta,
                    linear_beta,
                    2,
                );
                dev.sync().unwrap();
                refs.push(dev.read_f32(&gout).unwrap());
                inputs.push((x, tidx, tw));
            }
        }

        let rep_g =
            dubu_core::repack_q8_0_multi_bytes(&[(&g_q8_raw, n_exp * d_ff)], h, false).unwrap();
        let rep_u =
            dubu_core::repack_q8_0_multi_bytes(&[(&u_q8_raw, n_exp * d_ff)], h, false).unwrap();
        let rep_d =
            dubu_core::repack_q8_0_multi_bytes(&[(&d_q8_raw, n_exp * h)], d_ff, false).unwrap();
        drop(g_q8_raw);
        drop(u_q8_raw);
        drop(d_q8_raw);

        let gg_q8_qs = dev.create_u32_from_vec_u8(rep_g.qs);
        let gg_q8_sc = dev.create_u32_from_vec_u8(rep_g.scales);
        let gu_q8_qs = dev.create_u32_from_vec_u8(rep_u.qs);
        let gu_q8_sc = dev.create_u32_from_vec_u8(rep_u.scales);
        let gd_q8_qs = dev.create_u32_from_vec_u8(rep_d.qs);
        let gd_q8_sc = dev.create_u32_from_vec_u8(rep_d.scales);

        let gg_p24_hi = dev.create_u32(&g_p24_hi);
        let gg_p24_lo = dev.create_u32(&g_p24_lo);
        let gg_p24_sc = dev.create_u32(&g_p24_sc);
        let gu_p24_hi = dev.create_u32(&u_p24_hi);
        let gu_p24_lo = dev.create_u32(&u_p24_lo);
        let gu_p24_sc = dev.create_u32(&u_p24_sc);
        let gd_p24_hi = dev.create_u32(&d_p24_hi);
        let gd_p24_lo = dev.create_u32(&d_p24_lo);
        let gd_p24_sc = dev.create_u32(&d_p24_sc);

        let gg_u3_bp = dev.create_u32(&g_u3_bp);
        let gg_u3_sc = dev.create_u32(&g_u3_sc);
        let gu_u3_bp = dev.create_u32(&u_u3_bp);
        let gu_u3_sc = dev.create_u32(&u_u3_sc);
        let gd_u3_bp = dev.create_u32(&d_u3_bp);
        let gd_u3_sc = dev.create_u32(&d_u3_sc);

        let gg_u2_bp = dev.create_u32(&g_u2_bp);
        let gg_u2_sc = dev.create_u32(&g_u2_sc);
        let gu_u2_bp = dev.create_u32(&u_u2_bp);
        let gu_u2_sc = dev.create_u32(&u_u2_sc);
        let gd_u2_bp = dev.create_u32(&d_u2_bp);
        let gd_u2_sc = dev.create_u32(&d_u2_sc);

        let metrics = |got: &[f32], exp: &[f32]| -> (f64, f64) {
            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            let mut se = 0.0f64;
            for (&a, &b) in got.iter().zip(exp.iter()) {
                let (a, b) = (a as f64, b as f64);
                dot += a * b;
                n1 += a * a;
                n2 += b * b;
                let d = a - b;
                se += d * d;
            }
            let cos = dot / (n1.sqrt() * n2.sqrt()).max(1e-12);
            let rel_rmse = (se / n2.max(1e-12)).sqrt();
            (cos, rel_rmse)
        };
        fn bench_ms(
            dev: &UmaDevice,
            warmup: usize,
            iters: usize,
            mut f: impl FnMut(),
        ) -> (f64, f64, f64) {
            for _ in 0..warmup {
                f();
            }
            dev.sync().unwrap();
            let mut samples = Vec::with_capacity(iters);
            for _ in 0..iters {
                let t0 = std::time::Instant::now();
                f();
                dev.sync().unwrap();
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            let p10 = samples[(iters - 1) / 10];
            let med = samples[iters / 2];
            let p90 = samples[((iters - 1) * 9) / 10];
            (med, p10, p90)
        }

        for (bi, &batch) in batches.iter().enumerate() {
            let (ref x, ref tidx, ref tw) = inputs[bi];
            let ref_out = &refs[bi];
            let unique_exp = tidx
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>()
                .len();

            let gx = dev.create_f32(x);
            let gx_rot = dev.empty_f32(batch * h);
            let gtidx = dev.create_u32(tidx);
            let gtw = dev.create_f32(tw);
            let gact = dev.empty_f32(batch * k_used * d_ff);
            let gact_rot = dev.empty_f32(batch * k_used * d_ff);
            let gout = dev.empty_f32(batch * h);
            let gslot = dev.empty_f32(batch * k_used * h);
            let n_slots = batch * k_used;
            let max_tiles = (n_slots / 16 + 512).min(n_slots).max(1);
            let gtile_meta = dev.empty_u32(max_tiles * 34);
            let gtile_cnt = dev.empty_u32(1);
            let tile_scratch = Some((&gtile_meta, &gtile_cnt));
            let stage1_built_tiles =
                moe::moe_wmma_tile16_eligible(&dev, batch, h, d_ff, k_used, gx_rot.len);

            let configs = [
                (
                    "Q8_0SoA -> Q8_0SoA",
                    dubu_core::DType::Q8_0,
                    dubu_core::DType::Q8_0,
                ),
                (
                    "U_PROG24 -> U_PROG24",
                    dubu_core::DType::U_PROG24,
                    dubu_core::DType::U_PROG24,
                ),
                (
                    "U3_TMAC_64 -> U_PROG24",
                    dubu_core::DType::U3_TMAC_64,
                    dubu_core::DType::U_PROG24,
                ),
                (
                    "U3_TMAC_64 -> U3_TMAC_64",
                    dubu_core::DType::U3_TMAC_64,
                    dubu_core::DType::U3_TMAC_64,
                ),
                (
                    "U2_TMAC -> U3_TMAC_64",
                    dubu_core::DType::U2_TMAC,
                    dubu_core::DType::U3_TMAC_64,
                ),
                (
                    "U2_TMAC -> U2_TMAC",
                    dubu_core::DType::U2_TMAC,
                    dubu_core::DType::U2_TMAC,
                ),
            ];

            for (label, s1_dt, s2_dt) in configs {
                let run_one = || match (s1_dt, s2_dt) {
                    (dubu_core::DType::Q8_0, dubu_core::DType::Q8_0) => {
                        moe::moe_stage1_q8_0_soa_f32_situ(
                            &dev,
                            &gg_q8_qs,
                            &gg_q8_sc,
                            &gu_q8_qs,
                            &gu_q8_sc,
                            &gx,
                            &gtidx,
                            &gact,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            rep_g.qs_row_stride_u32,
                            rep_g.scales_per_row_u32,
                            beta,
                            linear_beta,
                        );
                        moe::moe_stage2_q8_0_soa_f32(
                            &dev,
                            &gd_q8_qs,
                            &gd_q8_sc,
                            &gact,
                            &gtidx,
                            &gtw,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            rep_d.qs_row_stride_u32,
                            rep_d.scales_per_row_u32,
                        );
                    }
                    (dubu_core::DType::U_PROG24, dubu_core::DType::U_PROG24) => {
                        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                        moe::moe_stage1_uprog24_act(
                            &dev,
                            &gg_p24_hi,
                            &gg_p24_lo,
                            &gg_p24_sc,
                            &gu_p24_hi,
                            &gu_p24_lo,
                            &gu_p24_sc,
                            &gx_rot,
                            &gtidx,
                            tile_scratch,
                            &gact,
                            Some(&gact_rot),
                            batch,
                            h,
                            d_ff,
                            k_used,
                            beta,
                            linear_beta,
                            2,
                            false,
                        );
                        moe::moe_stage2_uprog24_ex(
                            &dev,
                            &gd_p24_hi,
                            &gd_p24_lo,
                            &gd_p24_sc,
                            &gact_rot,
                            &gtidx,
                            &gtw,
                            None,
                            Some(&gslot),
                            tile_scratch,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            false,
                        );
                    }
                    (dubu_core::DType::U3_TMAC_64, dubu_core::DType::U_PROG24) => {
                        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                        moe::moe_stage1_u3_tmac_64_act(
                            &dev,
                            &gg_u3_bp,
                            &gg_u3_sc,
                            &gu_u3_bp,
                            &gu_u3_sc,
                            &gx_rot,
                            &gtidx,
                            tile_scratch,
                            &gact,
                            Some(&gact_rot),
                            batch,
                            h,
                            d_ff,
                            k_used,
                            beta,
                            linear_beta,
                            2,
                        );
                        moe::moe_stage2_uprog24_ex(
                            &dev,
                            &gd_p24_hi,
                            &gd_p24_lo,
                            &gd_p24_sc,
                            &gact_rot,
                            &gtidx,
                            &gtw,
                            None,
                            Some(&gslot),
                            tile_scratch,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                            false,
                        );
                    }
                    (dubu_core::DType::U3_TMAC_64, dubu_core::DType::U3_TMAC_64) => {
                        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                        moe::moe_stage1_u3_tmac_64_act(
                            &dev,
                            &gg_u3_bp,
                            &gg_u3_sc,
                            &gu_u3_bp,
                            &gu_u3_sc,
                            &gx_rot,
                            &gtidx,
                            tile_scratch,
                            &gact,
                            Some(&gact_rot),
                            batch,
                            h,
                            d_ff,
                            k_used,
                            beta,
                            linear_beta,
                            2,
                        );
                        moe::moe_stage2_u3_tmac_64_ex(
                            &dev,
                            &gd_u3_bp,
                            &gd_u3_sc,
                            &gact_rot,
                            &gtidx,
                            &gtw,
                            None,
                            Some(&gslot),
                            tile_scratch,
                            stage1_built_tiles,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                        );
                    }
                    (dubu_core::DType::U2_TMAC, dubu_core::DType::U3_TMAC_64) => {
                        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                        moe::moe_stage1_u2_tmac_act_ex(
                            &dev,
                            &gg_u2_bp,
                            &gg_u2_sc,
                            &gu_u2_bp,
                            &gu_u2_sc,
                            &gx_rot,
                            &gtidx,
                            tile_scratch,
                            &gact,
                            Some(&gact_rot),
                            batch,
                            h,
                            d_ff,
                            k_used,
                            beta,
                            linear_beta,
                            2,
                        );
                        moe::moe_stage2_u3_tmac_64_ex(
                            &dev,
                            &gd_u3_bp,
                            &gd_u3_sc,
                            &gact_rot,
                            &gtidx,
                            &gtw,
                            None,
                            Some(&gslot),
                            tile_scratch,
                            stage1_built_tiles,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                        );
                    }
                    (dubu_core::DType::U2_TMAC, dubu_core::DType::U2_TMAC) => {
                        uma_quant_kernels::fwht_rows_block32(&dev, &gx, &gx_rot, batch * h);
                        moe::moe_stage1_u2_tmac_act_ex(
                            &dev,
                            &gg_u2_bp,
                            &gg_u2_sc,
                            &gu_u2_bp,
                            &gu_u2_sc,
                            &gx_rot,
                            &gtidx,
                            tile_scratch,
                            &gact,
                            Some(&gact_rot),
                            batch,
                            h,
                            d_ff,
                            k_used,
                            beta,
                            linear_beta,
                            2,
                        );
                        moe::moe_stage2_u2_tmac_ex(
                            &dev,
                            &gd_u2_bp,
                            &gd_u2_sc,
                            &gact_rot,
                            &gtidx,
                            &gtw,
                            None,
                            Some(&gslot),
                            tile_scratch,
                            stage1_built_tiles,
                            &gout,
                            batch,
                            h,
                            d_ff,
                            k_used,
                        );
                    }
                    _ => unreachable!(),
                };

                let (med_ms, p10_ms, p90_ms) = bench_ms(&dev, warmup, iters, run_one);
                let got = dev.read_f32(&gout).unwrap();
                let (cos, rel_rmse) = metrics(&got, ref_out);
                let active_bytes = unique_exp as u64
                    * (2 * dubu_core::exact_matrix_bytes(d_ff, h, s1_dt)
                        + dubu_core::exact_matrix_bytes(h, d_ff, s2_dt));
                let active_mb = (active_bytes as f64) / 1e6;
                let eff_gbs = (active_bytes as f64) / (med_ms / 1000.0) / 1e9;
                println!(
                    "situ_moe B={batch} {label:<24} | med={med_ms:6.3} ms (p10={p10_ms:6.3} p90={p90_ms:6.3}) | wt={active_mb:6.2} MB ({unique_exp} exp) | eff={eff_gbs:6.2} GB/s | cos={cos:.5} rel_rmse={rel_rmse:.4}"
                );
                let min_cos = if s1_dt == dubu_core::DType::U2_TMAC {
                    0.80
                } else {
                    0.90
                };
                assert!(
                    cos > min_cos,
                    "inkling2 SiTU stage {label} B={batch} cosine {cos} unexpectedly low (min={min_cos})"
                );
            }

            // Softcap + unpadded vocab masking benchmark
            let logits: Vec<f32> = (0..batch * v_padded)
                .map(|i| (((i * 19 + 3) % 97) as f32 - 48.0) * 0.25)
                .collect();
            let glog = dev.create_f32(&logits);
            let (sc_med, sc_p10, sc_p90) = bench_ms(&dev, warmup, iters, || {
                activation::softcap_masked_batched(&dev, &glog, batch, v_padded, v_unpadded, 30.0);
            });
            println!(
                "softcap_masked_batched B={batch} [{batch}x{v_padded} valid={v_unpadded}] | med={sc_med:6.3} ms (p10={sc_p10:6.3} p90={sc_p90:6.3})"
            );

            // Causal ShortConv benchmark (TP=2 local_nkv=4, hd=128, k_conv=4)
            let local_nkv = 4usize;
            let hd = 128usize;
            let k_conv = 4usize;
            let ch = local_nkv * hd;
            let gx_sc = dev.empty_f32(batch * ch);
            let gst = dev.empty_f32((k_conv - 1) * ch);
            let gsw = dev.empty_f32(ch * k_conv);
            let gdyn = dev.empty_f32(batch * local_nkv * k_conv);
            let go_sc = dev.empty_f32(batch * ch);
            let (cv_med, cv_p10, cv_p90) = bench_ms(&dev, warmup, iters, || {
                shortconv::causal_shortconv(
                    &dev,
                    &gx_sc,
                    &gst,
                    &gsw,
                    Some(&gdyn),
                    &go_sc,
                    batch,
                    local_nkv,
                    hd,
                    k_conv,
                    true,
                    1.0,
                );
            });
            println!(
                "causal_shortconv_dyn B={batch} [nkv={local_nkv} hd={hd} k={k_conv}] | med={cv_med:6.3} ms (p10={cv_p10:6.3} p90={cv_p90:6.3})"
            );
        }
    }

    #[test]
    fn ernie55_kernels_parity() {
        let dev = test_device();

        // 1. rms_norm_no_weight_additive_eps: x / (sqrt(mean(x^2)) + eps)
        let (rows, cols, eps) = (3usize, 128usize, 1e-6f32);
        let x: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 37 + 11) % 89) as f32 - 44.0) * 0.05)
            .collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows * cols);
        norm::rms_norm_no_weight_additive_eps(&dev, &gx, &gout, rows, cols, eps);
        let got = dev.read_f32(&gout).unwrap();
        let mut cpu_rms = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / (cols as f32);
            let denom = ms.sqrt() + eps;
            for c in 0..cols {
                cpu_rms[r * cols + c] = row[c] / denom;
            }
        }
        assert!(max_abs_diff(&got, &cpu_rms) < 1e-5);

        // 2. layer_norm (with weight + bias)
        let ln_w: Vec<f32> = (0..cols).map(|i| 0.8 + (i % 7) as f32 * 0.1).collect();
        let ln_b: Vec<f32> = (0..cols).map(|i| ((i % 9) as f32 - 4.0) * 0.05).collect();
        let gw = dev.create_f32(&ln_w);
        let gb = dev.create_f32(&ln_b);
        norm::layer_norm(&dev, &gx, &gw, Some(&gb), &gout, rows, cols, eps);
        let got_ln = dev.read_f32(&gout).unwrap();
        let mut cpu_ln = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean: f32 = row.iter().sum::<f32>() / (cols as f32);
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (cols as f32);
            let inv_std = 1.0f32 / (var + eps).sqrt();
            for c in 0..cols {
                cpu_ln[r * cols + c] = (row[c] - mean) * inv_std * ln_w[c] + ln_b[c];
            }
        }
        assert!(max_abs_diff(&got_ln, &cpu_ln) < 1e-4);

        // 3. logit_multimax_inplace
        let (mb, mstride, mvalid) = (2usize, 16usize, 13usize);
        let m_in: Vec<f32> = (0..mb * mstride).map(|i| (i as f32 - 14.0) * 1.3).collect();
        let ranges = [-5.0f32, 4.0, -10.0, 8.0];
        let ts = [0.25f32, -0.15, 0.05, -0.02];
        let gm = dev.create_f32(&m_in);
        activation::logit_multimax_inplace(&dev, &gm, mb, mstride, mvalid, ranges, ts);
        let got_mm = dev.read_f32(&gm).unwrap();
        for b in 0..mb {
            for c in 0..mstride {
                let idx = b * mstride + c;
                if c < mvalid {
                    let l = m_in[idx];
                    let exp = l
                        + ts[0] * (ranges[0] - l).max(0.0)
                        + ts[1] * (l - ranges[1]).max(0.0)
                        + ts[2] * (ranges[2] - l).max(0.0).powi(2)
                        + ts[3] * (l - ranges[3]).max(0.0).powi(2);
                    assert!((got_mm[idx] - exp).abs() < 1e-4);
                } else {
                    assert!(got_mm[idx] <= -1e29);
                }
            }
        }

        // 4. vha_head_mix
        let (vb, vh_out, vh_in, vhd) = (2usize, 8usize, 8usize, 64usize);
        let vx: Vec<f32> = (0..vb * vh_in * vhd)
            .map(|i| (((i * 23 + 5) % 53) as f32 - 26.0) * 0.04)
            .collect();
        let vm: Vec<f32> = (0..vh_out * vh_in)
            .map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let gvx = dev.create_f32(&vx);
        let gvm = dev.create_f32(&vm);
        let gvo = dev.empty_f32(vb * vh_out * vhd);
        attention::vha_head_mix(&dev, &gvx, &gvm, &gvo, vb, vh_out, vh_in, vhd);
        let got_vha = dev.read_f32(&gvo).unwrap();
        let mut cpu_vha = vec![0.0f32; vb * vh_out * vhd];
        for b in 0..vb {
            for h in 0..vh_out {
                for d in 0..vhd {
                    let mut acc = 0.0f32;
                    for g in 0..vh_in {
                        acc += vm[h * vh_in + g] * vx[(b * vh_in + g) * vhd + d];
                    }
                    cpu_vha[(b * vh_out + h) * vhd + d] = acc;
                }
            }
        }
        assert!(max_abs_diff(&got_vha, &cpu_vha) < 1e-5);

        // 5. hca_add_ape_rows + hca_compress_blocks_elemwise
        let (ratio, hd, n_blocks, pos_start) = (4usize, 64usize, 2usize, 2usize);
        let n_tok = n_blocks * ratio;
        let raw_vecs: Vec<f32> = (0..n_tok * hd)
            .map(|i| (((i * 29 + 7) % 67) as f32 - 33.0) * 0.03)
            .collect();
        let gate_base: Vec<f32> = (0..n_tok * hd)
            .map(|i| (((i * 13 + 1) % 31) as f32 - 15.0) * 0.08)
            .collect();
        let ape: Vec<f32> = (0..ratio * hd)
            .map(|i| (((i * 11 + 2) % 19) as f32 - 9.0) * 0.05)
            .collect();
        let g_raw = dev.create_f32(&raw_vecs);
        let g_gate = dev.create_f32(&gate_base);
        let g_ape = dev.create_f32(&ape);
        let g_comp = dev.empty_f32(n_blocks * hd);
        indexer::hca_add_ape_rows(&dev, &g_gate, &g_ape, pos_start, n_tok, ratio, hd);
        indexer::hca_compress_blocks_elemwise(
            &dev, &g_raw, &g_gate, &g_comp, 0, n_blocks, ratio, hd,
        );
        let got_comp = dev.read_f32(&g_comp).unwrap();
        let mut cpu_gate = gate_base.clone();
        for t in 0..n_tok {
            let r_off = (pos_start + t) % ratio;
            for d in 0..hd {
                cpu_gate[t * hd + d] += ape[r_off * hd + d];
            }
        }
        let mut cpu_comp = vec![0.0f32; n_blocks * hd];
        for blk in 0..n_blocks {
            for d in 0..hd {
                let mut mx = f32::NEG_INFINITY;
                for r in 0..ratio {
                    mx = mx.max(cpu_gate[(blk * ratio + r) * hd + d]);
                }
                let mut w_sum = 0.0f32;
                let mut acc = 0.0f32;
                for r in 0..ratio {
                    let w = (cpu_gate[(blk * ratio + r) * hd + d] - mx).exp();
                    w_sum += w;
                    acc += w * raw_vecs[(blk * ratio + r) * hd + d];
                }
                cpu_comp[blk * hd + d] = acc / w_sum;
            }
        }
        assert!(max_abs_diff(&got_comp, &cpu_comp) < 1e-5);

        // 6. ernie_dsa_lightning_score
        let (db, dpos_start, nh_idx, d_idx, n_kv, lw) =
            (3usize, 5usize, 4usize, 32usize, 8usize, 2usize);
        let iq: Vec<f32> = (0..db * nh_idx * d_idx)
            .map(|i| (((i * 19 + 3) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let ik: Vec<f32> = (0..n_kv * d_idx)
            .map(|i| (((i * 31 + 5) % 47) as f32 - 23.0) * 0.04)
            .collect();
        let iw: Vec<f32> = (0..db * nh_idx)
            .map(|i| ((i % 5) as f32 - 1.0) * 0.25)
            .collect();
        let giq = dev.create_f32(&iq);
        let gik = dev.create_f32(&ik);
        let giw = dev.create_f32(&iw);
        let gscores = dev.empty_f32(db * n_kv);
        indexer::ernie_dsa_lightning_score(
            &dev, &giq, &gik, &giw, &gscores, db, dpos_start, nh_idx, d_idx, n_kv, lw,
        );
        let got_scores = dev.read_f32(&gscores).unwrap();
        for t in 0..db {
            let pq = dpos_start + t;
            for k in 0..n_kv {
                let s = got_scores[t * n_kv + k];
                if k > pq {
                    assert!(s <= -1e29);
                } else if k + lw > pq {
                    assert!(s >= 1e29);
                } else {
                    let mut exp = 0.0f32;
                    for h in 0..nh_idx {
                        let q_sl = &iq[(t * nh_idx + h) * d_idx..(t * nh_idx + h + 1) * d_idx];
                        let k_sl = &ik[k * d_idx..(k + 1) * d_idx];
                        let dot: f32 = q_sl.iter().zip(k_sl).map(|(a, b)| a * b).sum();
                        exp += iw[t * nh_idx + h] * dot.max(0.0);
                    }
                    assert!((s - exp).abs() < 1e-4, "t={t} k={k}: got {s} exp {exp}");
                }
            }
        }
    }

    #[test]
    fn v3_swar_uprog24_and_fwht_blocksum_fused_norm_parity() {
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
        uma_quant_kernels::gemv_uprog24_full(
            &dev, &g_hi, &g_lo, &g_sc, &g_xr, &g_out_f, rows, cols,
        );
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
    fn v3_gemv_and_dp4a_all_formats_parity() {
        let dev = test_device();
        let (rows, cols) = (16usize, 128usize);
        let mut w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 43 + 7) % 101) as f32 - 50.0) * 0.018)
            .collect();
        // Inject an outlier per row to exercise U_SPQ3_LDLQ sparse BF16 rescue.
        for r in 0..rows {
            w[r * cols + (r * 7) % cols] = if r % 2 == 0 { 2.75 } else { -2.75 };
        }
        let x: Vec<f32> = (0..cols)
            .map(|i| (((i * 17 + 3) % 47) as f32 - 23.0) * 0.025)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut x_rot).unwrap();
        let g_xr = dev.create_f32(&x_rot);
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

        let matvec_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
            let mut out = vec![0.0f32; rows];
            let mut buf = vec![0.0f32; cols];
            for (r, out_slot) in out.iter_mut().enumerate().take(rows) {
                deq_row(r, &mut buf);
                *out_slot = buf.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            }
            out
        };

        // U2_I8
        let u2 = dubu_core::quantize_u2_i8(&w, rows, cols).unwrap();
        let g_u2_b2 = dev.create_u32(&u2.plane_b2);
        let g_u2_sc = dev.create_u32(&u2.scales);
        let g_out = dev.empty_f32(rows);
        uma_quant_v3_kernels::gemv_u2_i8(&dev, &g_u2_b2, &g_u2_sc, &g_xr, &g_out, rows, cols);
        let cpu_u2 =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_u2_i8_row(&u2, r, dst).unwrap());
        let gpu_u2 = dev.read_f32(&g_out).unwrap();
        assert!(max_abs_diff(&gpu_u2, &cpu_u2) < 2e-2);
        uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
            &dev, &g_u2_b2, &g_u2_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, false,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 0.12);

        // U2_I8_64
        let u2_64 = dubu_core::quantize_u2_i8_64(&w, rows, cols).unwrap();
        let g_u2_64_b2 = dev.create_u32(&u2_64.plane_b2);
        let g_u2_64_sc = dev.create_u32(&u2_64.scales);
        uma_quant_v3_kernels::gemv_u2_i8_64(
            &dev,
            &g_u2_64_b2,
            &g_u2_64_sc,
            &g_xr,
            &g_out,
            rows,
            cols,
        );
        let cpu_u2_64 =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_u2_i8_64_row(&u2_64, r, dst).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 2e-2);
        uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
            &dev,
            &g_u2_64_b2,
            &g_u2_64_sc,
            &g_qs,
            &g_xsc,
            &g_xsm,
            &g_out,
            rows,
            cols,
            true,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2_64) < 0.12);

        // U3_SLICED (2b prefix + 3b full)
        let u3 = dubu_core::quantize_u3_sliced(&w, rows, cols).unwrap();
        let g_u3_b2 = dev.create_u32(&u3.plane_b2);
        let g_u3_b1 = dev.create_u32(&u3.plane_b1);
        let g_u3_sc = dev.create_u32(&u3.scales);
        for prefix_2b in [true, false] {
            uma_quant_v3_kernels::gemv_u3_sliced(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, prefix_2b,
            );
            let cpu_u3 = matvec_cpu(&mut |r, dst| {
                dubu_core::dequantize_u3_sliced_row(&u3, r, dst, prefix_2b).unwrap()
            });
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 2e-2);
            uma_quant_v3_kernels::gemv_u3_sliced_q8_1_dp4a(
                &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols,
                prefix_2b,
            );
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 0.15);
        }

        // U_SPQ3_LDLQ
        let spq = dubu_core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
        let g_spq_b2 = dev.create_u32(&spq.dense.plane_b2);
        let g_spq_b1 = dev.create_u32(&spq.dense.plane_b1);
        let g_spq_sc = dev.create_u32(&spq.dense.scales);
        let g_spq_out = dev.create_u32(&spq.outliers);
        uma_quant_v3_kernels::gemv_uspq3_ldlq(
            &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_xr, &g_out, rows, cols,
        );
        let cpu_spq =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_uspq3_ldlq_row(&spq, r, dst).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 2e-2);
        uma_quant_v3_kernels::gemv_uspq3_ldlq_q8_1_dp4a(
            &dev, &g_spq_b2, &g_spq_b1, &g_spq_sc, &g_spq_out, &g_qs, &g_xsc, &g_xsm, &g_out, rows,
            cols,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_spq) < 0.18);

        // U_RES24 (draft + full)
        let r24 = dubu_core::quantize_ures24(&w, rows, cols).unwrap();
        let g_r24_pb = dev.create_u32(&r24.plane_base);
        let g_r24_sb = dev.create_u32(&r24.scales_base);
        let g_r24_pr = dev.create_u32(&r24.plane_res);
        let g_r24_sr = dev.create_u32(&r24.scales_res);
        uma_quant_v3_kernels::gemv_ures24_draft(
            &dev, &g_r24_pb, &g_r24_sb, &g_xr, &g_out, rows, cols,
        );
        let cpu_r24_d =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_ures24_row(&r24, r, dst, true).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_d) < 2e-2);
        uma_quant_v3_kernels::gemv_ures24(
            &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_xr, &g_out, rows, cols,
        );
        let cpu_r24_f = matvec_cpu(&mut |r, dst| {
            dubu_core::dequantize_ures24_row(&r24, r, dst, false).unwrap()
        });
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 2e-2);
        uma_quant_v3_kernels::gemv_ures24_q8_1_dp4a(
            &dev, &g_r24_pb, &g_r24_sb, &g_r24_pr, &g_r24_sr, &g_qs, &g_xsc, &g_xsm, &g_out, rows,
            cols,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_r24_f) < 0.25);

        // U_PROG45 (4b + 5b)
        let p45 = dubu_core::quantize_uprog45(&w, rows, cols).unwrap();
        let g_45_b4 = dev.create_u32(&p45.plane_b4);
        let g_45_b1 = dev.create_u32(&p45.plane_b1);
        let g_45_sc = dev.create_u32(&p45.scales);
        for p4 in [true, false] {
            uma_quant_v3_kernels::gemv_uprog45(
                &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_xr, &g_out, rows, cols, p4,
            );
            let cpu_45 = matvec_cpu(&mut |r, dst| {
                dubu_core::dequantize_uprog45_row(&p45, r, dst, p4).unwrap()
            });
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 2e-2);
            uma_quant_v3_kernels::gemv_uprog45_q8_1_dp4a(
                &dev, &g_45_b4, &g_45_b1, &g_45_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, p4,
            );
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_45) < 0.25);
        }

        // U_PROG46 (4b / 5b / 6b)
        let p46 = dubu_core::quantize_uprog46(&w, rows, cols).unwrap();
        let g_46_b4 = dev.create_u32(&p46.plane_b4);
        let g_46_b2 = dev.create_u32(&p46.plane_b2);
        let g_46_sc = dev.create_u32(&p46.scales);
        for pb in [4u8, 5, 6] {
            uma_quant_v3_kernels::gemv_uprog46(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, pb,
            );
            let cpu_46 = matvec_cpu(&mut |r, dst| {
                dubu_core::dequantize_uprog46_row(&p46, r, dst, pb).unwrap()
            });
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 2e-2);
            uma_quant_v3_kernels::gemv_uprog46_q8_1_dp4a(
                &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_qs, &g_xsc, &g_xsm, &g_out, rows, cols, pb,
            );
            assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_46) < 0.25);
        }

        // U8_H
        let u8h = dubu_core::quantize_u8_h(&w, rows, cols).unwrap();
        let g_u8_qs = dev.create_u32(&u8h.qs);
        let g_u8_sc = dev.create_u32(&u8h.scales);
        uma_quant_v3_kernels::gemv_u8_h(&dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols);
        let cpu_u8 =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_u8_h_row(&u8h, r, dst).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 2e-2);
        uma_quant_v3_kernels::gemv_u8_h_q8_1_dp4a(
            &dev, &g_u8_qs, &g_u8_sc, &g_qs, &g_xsc, &g_out, rows, cols,
        );
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u8) < 0.25);

        // U_XSH_TCQ
        let xsh = dubu_core::quantize_uxsh_tcq(&w, rows, cols).unwrap();
        let g_xsh_tw = dev.create_u32(&xsh.trellis_words);
        let g_xsh_sc = dev.create_u32(&xsh.scales);
        uma_quant_v3_kernels::gemv_uxsh_tcq(&dev, &g_xsh_tw, &g_xsh_sc, &g_xr, &g_out, rows, cols);
        let cpu_xsh =
            matvec_cpu(&mut |r, dst| dubu_core::dequantize_uxsh_tcq_row(&xsh, r, dst).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_xsh) < 2e-2);
    }

    #[test]
    fn v3_prefill_gemm_all_formats_parity() {
        let dev = test_device();
        let (batch, rows, cols) = (32usize, 32usize, 128usize);
        let mut w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 31 + 11) % 83) as f32 - 41.0) * 0.02)
            .collect();
        for r in 0..rows {
            w[r * cols + (r * 3) % cols] = if r % 2 == 0 { 2.5 } else { -2.5 };
        }
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 9) % 59) as f32 - 29.0) * 0.022)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut x_rot).unwrap();
        let g_xr = dev.create_f32(&x_rot);
        let g_out = dev.empty_f32(batch * rows);

        let matmul_cpu = |deq_row: &mut dyn FnMut(usize, &mut [f32])| -> Vec<f32> {
            let mut w_full = vec![0.0f32; rows * cols];
            for r in 0..rows {
                deq_row(r, &mut w_full[r * cols..(r + 1) * cols]);
            }
            let mut out = vec![0.0f32; batch * rows];
            for b in 0..batch {
                for r in 0..rows {
                    out[b * rows + r] = w_full[r * cols..(r + 1) * cols]
                        .iter()
                        .zip(x[b * cols..(b + 1) * cols].iter())
                        .map(|(a, c)| a * c)
                        .sum();
                }
            }
            out
        };

        let u2 = dubu_core::quantize_u2_i8(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_u2_i8(
            &dev,
            &dev.create_u32(&u2.plane_b2),
            &dev.create_u32(&u2.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_u2 = matmul_cpu(&mut |r, d| dubu_core::dequantize_u2_i8_row(&u2, r, d).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2) < 5e-2);

        let u2_64 = dubu_core::quantize_u2_i8_64(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_u2_i8_64(
            &dev,
            &dev.create_u32(&u2_64.plane_b2),
            &dev.create_u32(&u2_64.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_u2_64 =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_u2_i8_64_row(&u2_64, r, d).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u2_64) < 5e-2);

        let u3 = dubu_core::quantize_u3_sliced(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_u3_sliced(
            &dev,
            &dev.create_u32(&u3.plane_b2),
            &dev.create_u32(&u3.plane_b1),
            &dev.create_u32(&u3.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_u3 =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_u3_sliced_row(&u3, r, d, false).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u3) < 5e-2);

        let spq = dubu_core::quantize_uspq3_ldlq(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_uspq3_ldlq(
            &dev,
            &dev.create_u32(&spq.dense.plane_b2),
            &dev.create_u32(&spq.dense.plane_b1),
            &dev.create_u32(&spq.dense.scales),
            &dev.create_u32(&spq.outliers),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_spq =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_uspq3_ldlq_row(&spq, r, d).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_spq) < 5e-2);

        let r24 = dubu_core::quantize_ures24(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_ures24(
            &dev,
            &dev.create_u32(&r24.plane_base),
            &dev.create_u32(&r24.scales_base),
            &dev.create_u32(&r24.plane_res),
            &dev.create_u32(&r24.scales_res),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_r24 =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_ures24_row(&r24, r, d, false).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_r24) < 5e-2);

        let p45 = dubu_core::quantize_uprog45(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_uprog45(
            &dev,
            &dev.create_u32(&p45.plane_b4),
            &dev.create_u32(&p45.plane_b1),
            &dev.create_u32(&p45.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_p45 =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_uprog45_row(&p45, r, d, false).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p45) < 5e-2);

        let p46 = dubu_core::quantize_uprog46(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_uprog46(
            &dev,
            &dev.create_u32(&p46.plane_b4),
            &dev.create_u32(&p46.plane_b2),
            &dev.create_u32(&p46.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_p46 =
            matmul_cpu(&mut |r, d| dubu_core::dequantize_uprog46_row(&p46, r, d, 6).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_p46) < 5e-2);

        let u8h = dubu_core::quantize_u8_h(&w, rows, cols).unwrap();
        uma_quant_v3_kernels::gemm_u8_h(
            &dev,
            &dev.create_u32(&u8h.qs),
            &dev.create_u32(&u8h.scales),
            &g_xr,
            &g_out,
            batch,
            rows,
            cols,
        );
        let c_u8h = matmul_cpu(&mut |r, d| dubu_core::dequantize_u8_h_row(&u8h, r, d).unwrap());
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &c_u8h) < 5e-2);
    }

    #[test]
    fn v3_and_uprog24_batch_sweep_parity() {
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
                uma_quant_v3_kernels::gemv_uprog46(
                    &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, rows, cols, 6,
                );
            } else {
                uma_quant_v3_kernels::gemm_uprog46(
                    &dev, &g_46_b4, &g_46_b2, &g_46_sc, &g_xr, &g_out, batch, rows, cols,
                );
            }
            let d46 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&w46));
            assert!(d46 < 6e-2, "uprog46 batch={batch} diff={d46}");

            if batch == 1 {
                uma_quant_v3_kernels::gemv_u3_sliced(
                    &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, rows, cols, false,
                );
            } else {
                uma_quant_v3_kernels::gemm_u3_sliced(
                    &dev, &g_u3_b2, &g_u3_b1, &g_u3_sc, &g_xr, &g_out, batch, rows, cols,
                );
            }
            let du3 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu3));
            assert!(du3 < 6e-2, "u3_sliced batch={batch} diff={du3}");

            if batch == 1 {
                uma_quant_v3_kernels::gemv_u8_h(
                    &dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, rows, cols,
                );
            } else {
                uma_quant_v3_kernels::gemm_u8_h(
                    &dev, &g_u8_qs, &g_u8_sc, &g_xr, &g_out, batch, rows, cols,
                );
            }
            let du8 = max_abs_diff(&dev.read_f32(&g_out).unwrap(), &ref_mm(&wu8));
            assert!(du8 < 6e-2, "u8_h batch={batch} diff={du8}");
        }
    }

    #[test]
    fn moe_v3_u3_sliced_u2_i8_and_spec_budget_parity() {
        // 1. MoE-Spec expert budget pruning verification.
        let top_idx = [0u32, 1, 2, 3, 4, 5, 0, 6]; // 4 tokens x K=2 = 7 unique experts
        let top_w = [0.7f32, 0.3, 0.6, 0.4, 0.8, 0.2, 0.9, 0.1];
        let (p_idx, p_w, unique_cnt) = moe::prune_moe_batch_to_expert_budget(
            &top_idx,
            &top_w,
            4,
            2,
            moe::MoESpecBudgetConfig {
                expert_budget: 4,
                renormalize_weights: true,
            },
        );
        assert!(unique_cnt <= 4);
        assert_eq!(p_idx.len(), 8);
        assert_eq!(p_w.len(), 8);

        // 2. GPU parity for moe_forward_u3_sliced and moe_forward_u2_i8.
        let dev = test_device();
        let (batch, n_exp, h, d_ff, k_used) = (2usize, 3usize, 64usize, 64usize, 2usize);
        let x: Vec<f32> = (0..batch * h)
            .map(|i| (((i * 29 + 5) % 41) as f32 - 20.0) * 0.03)
            .collect();
        let mut x_rot = x.clone();
        dubu_core::fwht_blocks32(&mut x_rot).unwrap();
        let e_idx = [0u32, 2, 1, 0];
        let e_w = [0.65f32, 0.35, 0.55, 0.45];

        let mut g_u3_b2 = Vec::new();
        let mut g_u3_b1 = Vec::new();
        let mut g_u3_sc = Vec::new();
        let mut u_u3_b2 = Vec::new();
        let mut u_u3_b1 = Vec::new();
        let mut u_u3_sc = Vec::new();
        let mut d_u3_b2 = Vec::new();
        let mut d_u3_b1 = Vec::new();
        let mut d_u3_sc = Vec::new();

        let mut g_u2_b2 = Vec::new();
        let mut g_u2_sc = Vec::new();
        let mut u_u2_b2 = Vec::new();
        let mut u_u2_sc = Vec::new();
        let mut d_u2_b2 = Vec::new();
        let mut d_u2_sc = Vec::new();

        let mut gw_deq_u3 = vec![vec![0.0f32; d_ff * h]; n_exp];
        let mut uw_deq_u3 = vec![vec![0.0f32; d_ff * h]; n_exp];
        let mut dw_deq_u3 = vec![vec![0.0f32; h * d_ff]; n_exp];
        let mut gw_deq_u2 = vec![vec![0.0f32; d_ff * h]; n_exp];
        let mut uw_deq_u2 = vec![vec![0.0f32; d_ff * h]; n_exp];
        let mut dw_deq_u2 = vec![vec![0.0f32; h * d_ff]; n_exp];

        for e in 0..n_exp {
            let gw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 13) * 19 % 61) as f32 - 30.0) * 0.02)
                .collect();
            let uw: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i + e * 7) * 23 % 53) as f32 - 26.0) * 0.02)
                .collect();
            let dw: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i + e * 11) * 17 % 47) as f32 - 23.0) * 0.02)
                .collect();

            let qg3 = dubu_core::quantize_u3_sliced(&gw, d_ff, h).unwrap();
            let qu3 = dubu_core::quantize_u3_sliced(&uw, d_ff, h).unwrap();
            let qd3 = dubu_core::quantize_u3_sliced(&dw, h, d_ff).unwrap();
            g_u3_b2.extend_from_slice(&qg3.plane_b2);
            g_u3_b1.extend_from_slice(&qg3.plane_b1);
            g_u3_sc.extend_from_slice(&qg3.scales);
            u_u3_b2.extend_from_slice(&qu3.plane_b2);
            u_u3_b1.extend_from_slice(&qu3.plane_b1);
            u_u3_sc.extend_from_slice(&qu3.scales);
            d_u3_b2.extend_from_slice(&qd3.plane_b2);
            d_u3_b1.extend_from_slice(&qd3.plane_b1);
            d_u3_sc.extend_from_slice(&qd3.scales);

            let qg2 = dubu_core::quantize_u2_i8(&gw, d_ff, h).unwrap();
            let qu2 = dubu_core::quantize_u2_i8(&uw, d_ff, h).unwrap();
            let qd2 = dubu_core::quantize_u2_i8(&dw, h, d_ff).unwrap();
            g_u2_b2.extend_from_slice(&qg2.plane_b2);
            g_u2_sc.extend_from_slice(&qg2.scales);
            u_u2_b2.extend_from_slice(&qu2.plane_b2);
            u_u2_sc.extend_from_slice(&qu2.scales);
            d_u2_b2.extend_from_slice(&qd2.plane_b2);
            d_u2_sc.extend_from_slice(&qd2.scales);

            for r in 0..d_ff {
                dubu_core::dequantize_u3_sliced_row(
                    &qg3,
                    r,
                    &mut gw_deq_u3[e][r * h..(r + 1) * h],
                    false,
                )
                .unwrap();
                dubu_core::dequantize_u3_sliced_row(
                    &qu3,
                    r,
                    &mut uw_deq_u3[e][r * h..(r + 1) * h],
                    false,
                )
                .unwrap();
                dubu_core::dequantize_u2_i8_row(&qg2, r, &mut gw_deq_u2[e][r * h..(r + 1) * h])
                    .unwrap();
                dubu_core::dequantize_u2_i8_row(&qu2, r, &mut uw_deq_u2[e][r * h..(r + 1) * h])
                    .unwrap();
            }
            for r in 0..h {
                dubu_core::dequantize_u3_sliced_row(
                    &qd3,
                    r,
                    &mut dw_deq_u3[e][r * d_ff..(r + 1) * d_ff],
                    false,
                )
                .unwrap();
                dubu_core::dequantize_u2_i8_row(
                    &qd2,
                    r,
                    &mut dw_deq_u2[e][r * d_ff..(r + 1) * d_ff],
                )
                .unwrap();
            }
        }

        let cpu_moe = |gw: &[Vec<f32>], uw: &[Vec<f32>], dw: &[Vec<f32>]| -> Vec<f32> {
            let mut out = vec![0.0f32; batch * h];
            for t in 0..batch {
                for s in 0..k_used {
                    let e = e_idx[t * k_used + s] as usize;
                    let wt = e_w[t * k_used + s];
                    let mut act = vec![0.0f32; d_ff];
                    for r in 0..d_ff {
                        let gv: f32 = gw[e][r * h..(r + 1) * h]
                            .iter()
                            .zip(&x[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        let uv: f32 = uw[e][r * h..(r + 1) * h]
                            .iter()
                            .zip(&x[t * h..(t + 1) * h])
                            .map(|(a, b)| a * b)
                            .sum();
                        act[r] = (gv / (1.0 + (-gv).exp())) * uv;
                    }
                    for r in 0..h {
                        let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                            .iter()
                            .zip(&act)
                            .map(|(a, b)| a * b)
                            .sum();
                        out[t * h + r] += wt * dv;
                    }
                }
            }
            out
        };

        let g_xr = dev.create_f32(&x_rot);
        let g_idx = dev.create_u32(&e_idx);
        let g_w = dev.create_f32(&e_w);
        let g_act = dev.empty_f32(batch * k_used * d_ff);
        let g_act_r = dev.empty_f32(batch * k_used * d_ff);
        let g_out = dev.empty_f32(batch * h);

        moe::moe_forward_u3_sliced(
            &dev,
            &dev.create_u32(&g_u3_b2),
            &dev.create_u32(&g_u3_b1),
            &dev.create_u32(&g_u3_sc),
            &dev.create_u32(&u_u3_b2),
            &dev.create_u32(&u_u3_b1),
            &dev.create_u32(&u_u3_sc),
            &dev.create_u32(&d_u3_b2),
            &dev.create_u32(&d_u3_b1),
            &dev.create_u32(&d_u3_sc),
            &g_xr,
            &g_idx,
            &g_w,
            &g_act,
            &g_act_r,
            None,
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            false,
            1.702,
            7.0,
        );
        let cpu_u3 = cpu_moe(&gw_deq_u3, &uw_deq_u3, &dw_deq_u3);
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 2e-2);

        moe::moe_forward_u2_i8(
            &dev,
            &dev.create_u32(&g_u2_b2),
            &dev.create_u32(&g_u2_sc),
            &dev.create_u32(&u_u2_b2),
            &dev.create_u32(&u_u2_sc),
            &dev.create_u32(&d_u2_b2),
            &dev.create_u32(&d_u2_sc),
            &g_xr,
            &g_idx,
            &g_w,
            &g_act,
            &g_act_r,
            None,
            &g_out,
            batch,
            h,
            d_ff,
            k_used,
            false,
            1.702,
            7.0,
        );
        let cpu_u2 = cpu_moe(&gw_deq_u2, &uw_deq_u2, &dw_deq_u2);
        assert!(max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 2e-2);

        if dev.supports_native_dp4a && dev.supports_f16 && dev.plane_size_min >= 16 {
            let g_x_orig = dev.create_f32(&x);
            let g_xqs = dev.empty_u32((batch * h / 4).next_multiple_of(4));
            let g_xsc = dev.empty_f32(batch * h / 32);
            let g_xsm = dev.empty_u32(batch * h / 32);
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                &dev,
                &g_x_orig,
                &g_xqs,
                &g_xsc,
                &g_xsm,
                batch * h,
            );
            let g_aqs = dev.empty_u32((batch * k_used * d_ff / 4).next_multiple_of(4));
            let g_asc = dev.empty_f32(batch * k_used * d_ff / 32);
            let g_asm = dev.empty_u32(batch * k_used * d_ff / 32);
            moe::moe_forward_u3_sliced_q8_1_blocksum(
                &dev,
                &dev.create_u32(&g_u3_b2),
                &dev.create_u32(&g_u3_b1),
                &dev.create_u32(&g_u3_sc),
                &dev.create_u32(&u_u3_b2),
                &dev.create_u32(&u_u3_b1),
                &dev.create_u32(&u_u3_sc),
                &dev.create_u32(&d_u3_b2),
                &dev.create_u32(&d_u3_b1),
                &dev.create_u32(&d_u3_sc),
                &g_xqs,
                &g_xsc,
                &g_xsm,
                &g_idx,
                &g_w,
                &g_aqs,
                &g_asc,
                &g_asm,
                None,
                None,
                &g_out,
                batch,
                h,
                d_ff,
                k_used,
                1.702,
                7.0,
                0,
            );
            assert!(
                max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u3) < 0.2,
                "moe_forward_u3_sliced_q8_1_blocksum parity"
            );

            moe::moe_forward_u2_i8_q8_1_blocksum(
                &dev,
                &dev.create_u32(&g_u2_b2),
                &dev.create_u32(&g_u2_sc),
                &dev.create_u32(&u_u2_b2),
                &dev.create_u32(&u_u2_sc),
                &dev.create_u32(&d_u2_b2),
                &dev.create_u32(&d_u2_sc),
                &g_xqs,
                &g_xsc,
                &g_xsm,
                &g_idx,
                &g_w,
                &g_aqs,
                &g_asc,
                &g_asm,
                None,
                None,
                &g_out,
                batch,
                h,
                d_ff,
                k_used,
                1.702,
                7.0,
                0,
            );
            assert!(
                max_abs_diff(&dev.read_f32(&g_out).unwrap(), &cpu_u2) < 0.2,
                "moe_forward_u2_i8_q8_1_blocksum parity"
            );
        }
    }

    #[test]
    fn asymmetric_k4v3h_and_k4v2h_split_flash_attention_parity() {
        let dev = test_device();
        let (n_heads, n_kv_heads, hd) = (4usize, 2usize, 128usize);
        let block_size = 16usize;
        let kv_len = 40usize;
        let n_blocks = kv_len.div_ceil(block_size);
        let k_stride_u32 = 17usize;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let q_vec: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i as f32) * 0.09).sin() * 0.5)
            .collect();
        let mut q_rot = q_vec.clone();
        dubu_core::fwht_blocks32(&mut q_rot).unwrap();
        let bt: Vec<u32> = (0..n_blocks as u32).collect();
        let g_qr = dev.create_f32(&q_rot);
        let g_bt = dev.create_u32(&bt);

        for is_v2 in [false, true] {
            let v_stride_u32 = if is_v2 { 9usize } else { 13usize };
            let mut k_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * k_stride_u32);
            let mut v_raw = Vec::with_capacity(n_blocks * block_size * n_kv_heads * v_stride_u32);
            let mut k_rec = vec![0.0f32; kv_len * n_kv_heads * hd];
            let mut v_rec = vec![0.0f32; kv_len * n_kv_heads * hd];

            for pos in 0..(n_blocks * block_size) {
                for kh in 0..n_kv_heads {
                    let kf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 13 + kh * 7 + d) as f32) * 0.05).sin() * 0.7)
                        .collect();
                    let vf: Vec<f32> = (0..hd)
                        .map(|d| (((pos * 17 + kh * 11 + d) as f32) * 0.04).cos() * 0.6)
                        .collect();
                    let kq = dubu_core::quantize_kv_q4_h_row(&kf).unwrap();
                    let vq = if is_v2 {
                        dubu_core::quantize_kv_q2_h_row(&vf).unwrap()
                    } else {
                        dubu_core::quantize_kv_q3_h_row(&vf).unwrap()
                    };
                    k_raw.extend_from_slice(&kq);
                    v_raw.extend_from_slice(&vq);
                    if pos < kv_len {
                        let base = (pos * n_kv_heads + kh) * hd;
                        dubu_core::dequantize_kv_q4_h_row(&kq, &mut k_rec[base..base + hd])
                            .unwrap();
                        if is_v2 {
                            dubu_core::dequantize_kv_q2_h_row(&vq, &mut v_rec[base..base + hd])
                                .unwrap();
                        } else {
                            dubu_core::dequantize_kv_q3_h_row(&vq, &mut v_rec[base..base + hd])
                                .unwrap();
                        }
                    }
                }
            }

            let g_kc = dev.create_u32(&k_raw);
            let g_vc = dev.create_u32(&v_raw);
            let n_splits = 4usize;
            let g_pout = dev.empty_f32(n_heads * n_splits * hd);
            let g_pml = dev.empty_f32(n_heads * n_splits * 2);
            let g_or = dev.empty_f32(n_heads * hd);
            let g_o = dev.empty_f32(n_heads * hd);
            if is_v2 {
                uma_quant_v3_kernels::flash_attention_kv_k4v2h_split(
                    &dev,
                    &g_qr,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_pout,
                    &g_pml,
                    &g_or,
                    1,
                    kv_len - 1,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    n_splits,
                );
            } else {
                uma_quant_v3_kernels::flash_attention_kv_k4v3h_split(
                    &dev,
                    &g_qr,
                    &g_bt,
                    &g_kc,
                    &g_vc,
                    &g_pout,
                    &g_pml,
                    &g_or,
                    1,
                    kv_len - 1,
                    n_heads,
                    n_kv_heads,
                    hd,
                    block_size,
                    k_stride_u32,
                    v_stride_u32,
                    scale,
                    n_splits,
                );
            }
            uma_quant_kernels::fwht_block32_shared(&dev, &g_or, &g_o, n_heads * hd);
            let gpu_fa = dev.read_f32(&g_o).unwrap();

            let mut cpu_fa = vec![0.0f32; n_heads * hd];
            for h in 0..n_heads {
                let kh = h / (n_heads / n_kv_heads);
                let mut scores = vec![0.0f32; kv_len];
                let mut mx = f32::NEG_INFINITY;
                for (pos, sc_slot) in scores.iter_mut().enumerate().take(kv_len) {
                    let kb = (pos * n_kv_heads + kh) * hd;
                    let dot: f32 = (0..hd).map(|d| q_vec[h * hd + d] * k_rec[kb + d]).sum();
                    *sc_slot = dot * scale;
                    mx = mx.max(*sc_slot);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (pos, &ev) in exps.iter().enumerate().take(kv_len) {
                    let p = ev / sum;
                    let vb = (pos * n_kv_heads + kh) * hd;
                    for d in 0..hd {
                        cpu_fa[h * hd + d] += p * v_rec[vb + d];
                    }
                }
            }
            assert!(
                max_abs_diff(&gpu_fa, &cpu_fa) < 1e-3,
                "k4v{}h split fa diff={}",
                if is_v2 { 2 } else { 3 },
                max_abs_diff(&gpu_fa, &cpu_fa)
            );
        }
    }

    #[test]
    fn test_kv_k4v3h_k4v2h_roundtrip() {
        let dev = test_device();
        let (n_heads, n_kv_heads, hd) = (4usize, 2usize, 128usize);
        let block_size = 16usize;
        let k_stride_u32 = 17usize;
        let scale = 1.0f32 / (hd as f32).sqrt();
        let rcfg = rope::RopeConfig {
            rot_dim: hd,
            rope_offset: 0,
            theta: 10000.0,
            neox: true,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: true,
            tie_k_v: false,
            write_kv: true,
        };

        for (v_bits, min_cos) in [(3u32, 0.975f32), (2u32, 0.90f32)] {
            let v_stride_u32 = if v_bits == 2 { 9usize } else { 13usize };
            let n_blocks = 1usize;
            let total_slots = n_blocks * block_size * n_kv_heads;
            let g_bt = dev.create_u32(&[0u32]);
            let g_kc = dev.empty_u32(total_slots * k_stride_u32);
            let g_vc = dev.empty_u32(total_slots * v_stride_u32);
            let g_po = dev.empty_f32(4 * n_heads * 4 * hd);
            let g_pm = dev.empty_f32(4 * n_heads * 4 * 2);

            let total_t = 5usize; // 4 prefill + 1 decode
            let q_all: Vec<f32> = (0..total_t * n_heads * hd)
                .map(|i| ((i as f32) * 1.37 + ((i * i) % 17) as f32 * 0.29).sin() * 0.8)
                .collect();
            let k_all: Vec<f32> = (0..total_t * n_kv_heads * hd)
                .map(|i| ((i as f32) * 1.53 + ((i * i) % 23) as f32 * 0.31).cos() * 0.7)
                .collect();
            let v_all: Vec<f32> = (0..total_t * n_kv_heads * hd)
                .map(|i| ((i as f32) * 1.73 + ((i * i) % 19) as f32 * 0.37).sin() * 0.6)
                .collect();

            // Write prefill batch=4 at pos=0 and decode batch=1 at pos=4 via fused_rope_fwht_kv_asym_write_ex
            let g_qp = dev.create_f32(&q_all[..4 * n_heads * hd]);
            let g_kp = dev.create_f32(&k_all[..4 * n_kv_heads * hd]);
            let g_vp = dev.create_f32(&v_all[..4 * n_kv_heads * hd]);
            rope::fused_rope_fwht_kv_asym_write_ex(
                &dev,
                &g_qp,
                &g_kp,
                &g_vp,
                None,
                None,
                &g_bt,
                &g_kc,
                &g_vc,
                0,
                4,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                k_stride_u32,
                v_stride_u32,
                1e-6,
                rcfg,
                v_bits,
            );

            let g_qd = dev.create_f32(&q_all[4 * n_heads * hd..]);
            let g_kd = dev.create_f32(&k_all[4 * n_kv_heads * hd..]);
            let g_vd = dev.create_f32(&v_all[4 * n_kv_heads * hd..]);
            rope::fused_rope_fwht_kv_asym_write_ex(
                &dev,
                &g_qd,
                &g_kd,
                &g_vd,
                None,
                None,
                &g_bt,
                &g_kc,
                &g_vc,
                4,
                1,
                n_heads,
                n_kv_heads,
                hd,
                block_size,
                k_stride_u32,
                v_stride_u32,
                1e-6,
                rcfg,
                v_bits,
            );

            // Compute exact unquantized F32 post-RoPE/post-V-RMSNorm vectors on CPU
            let rms_norm_unit = |src: &[f32]| -> Vec<f32> {
                let ss: f32 = src.iter().map(|x| x * x).sum::<f32>() / (src.len() as f32);
                let inv = 1.0f32 / (ss + 1e-6f32).sqrt();
                src.iter().map(|&x| x * inv).collect()
            };
            let mut q_rot_ref = vec![0.0f32; total_t * n_heads * hd];
            let mut k_ref = vec![0.0f32; total_t * n_kv_heads * hd];
            let mut v_ref = vec![0.0f32; total_t * n_kv_heads * hd];
            let half = hd / 2;
            for t in 0..total_t {
                for h in 0..n_heads {
                    let s = &q_all[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                    let d = &mut q_rot_ref[(t * n_heads + h) * hd..(t * n_heads + h + 1) * hd];
                    for p in 0..half {
                        let ang = (t as f32) / 10000.0f32.powf((2 * p) as f32 / (hd as f32));
                        let (sa, ca) = ang.sin_cos();
                        d[p] = s[p] * ca - s[p + half] * sa;
                        d[p + half] = s[p + half] * ca + s[p] * sa;
                    }
                }
                for kh in 0..n_kv_heads {
                    let ks = &k_all[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                    let kd = &mut k_ref[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                    for p in 0..half {
                        let ang = (t as f32) / 10000.0f32.powf((2 * p) as f32 / (hd as f32));
                        let (sa, ca) = ang.sin_cos();
                        kd[p] = ks[p] * ca - ks[p + half] * sa;
                        kd[p + half] = ks[p + half] * ca + ks[p] * sa;
                    }
                    let vs = &v_all[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd];
                    let vn = rms_norm_unit(vs);
                    v_ref[(t * n_kv_heads + kh) * hd..(t * n_kv_heads + kh + 1) * hd]
                        .copy_from_slice(&vn);
                }
            }

            let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
                let mut dot = 0.0f64;
                let mut na = 0.0f64;
                let mut nb = 0.0f64;
                for (&x, &y) in a.iter().zip(b.iter()) {
                    dot += (x as f64) * (y as f64);
                    na += (x as f64) * (x as f64);
                    nb += (y as f64) * (y as f64);
                }
                (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
            };

            // Verify GPU-written KV cache decodes via dubu_core CPU helpers and matches quantized attention
            let kc_host = dev.read_u32(&g_kc).unwrap();
            let vc_host = dev.read_u32(&g_vc).unwrap();
            let mut k_dec_host = vec![0.0f32; total_t * n_kv_heads * hd];
            let mut v_dec_host = vec![0.0f32; total_t * n_kv_heads * hd];
            for pos in 0..total_t {
                for kh in 0..n_kv_heads {
                    let slot_head = pos * n_kv_heads + kh;
                    let ks = &kc_host[slot_head * k_stride_u32..(slot_head + 1) * k_stride_u32];
                    let vs = &vc_host[slot_head * v_stride_u32..(slot_head + 1) * v_stride_u32];
                    let base = slot_head * hd;
                    dubu_core::dequantize_kv_q4_h_row(ks, &mut k_dec_host[base..base + hd])
                        .unwrap();
                    if v_bits == 2 {
                        dubu_core::dequantize_kv_q2_h_row(vs, &mut v_dec_host[base..base + hd])
                            .unwrap();
                    } else {
                        dubu_core::dequantize_kv_q3_h_row(vs, &mut v_dec_host[base..base + hd])
                            .unwrap();
                    }
                }
            }

            for win_size in [0usize, 4usize] {
                // Verify both decode (batch=1 at pos=4) and prefill (batch=4 at pos=0)
                let g_out_d_rot = dev.empty_f32(n_heads * hd);
                let g_out_d = dev.empty_f32(n_heads * hd);
                if v_bits == 3 {
                    uma_quant_v3_kernels::flash_attention_kv_k4v3h_ex(
                        &dev,
                        &g_qd,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_out_d_rot,
                        Some(&g_po),
                        Some(&g_pm),
                        1,
                        4,
                        n_heads,
                        n_kv_heads,
                        hd,
                        block_size,
                        k_stride_u32,
                        v_stride_u32,
                        scale,
                        win_size,
                    );
                } else {
                    uma_quant_v3_kernels::flash_attention_kv_k4v2h_ex(
                        &dev,
                        &g_qd,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_out_d_rot,
                        Some(&g_po),
                        Some(&g_pm),
                        1,
                        4,
                        n_heads,
                        n_kv_heads,
                        hd,
                        block_size,
                        k_stride_u32,
                        v_stride_u32,
                        scale,
                        win_size,
                    );
                }
                uma_quant_kernels::fwht_rows_block32(&dev, &g_out_d_rot, &g_out_d, n_heads * hd);
                let gpu_dec = dev.read_f32(&g_out_d).unwrap();

                let mut cpu_dec = vec![0.0f32; n_heads * hd];
                let mut cpu_dec_q = vec![0.0f32; n_heads * hd];
                let min_pos = if win_size > 0 {
                    usize::saturating_sub(4usize, win_size - 1)
                } else {
                    0
                };
                for h in 0..n_heads {
                    let kh = h / (n_heads / n_kv_heads);
                    let mut scores = Vec::new();
                    let mut scores_q = Vec::new();
                    let mut mx = f32::NEG_INFINITY;
                    let mut mx_q = f32::NEG_INFINITY;
                    for pos in min_pos..=4 {
                        let kb = (pos * n_kv_heads + kh) * hd;
                        let qb = (4 * n_heads + h) * hd;
                        let dot: f32 = (0..hd).map(|d| q_rot_ref[qb + d] * k_ref[kb + d]).sum();
                        let s = dot * scale;
                        scores.push((pos, s));
                        mx = mx.max(s);
                        let dot_q: f32 = (0..hd)
                            .map(|d| q_rot_ref[qb + d] * k_dec_host[kb + d])
                            .sum();
                        let sq = dot_q * scale;
                        scores_q.push((pos, sq));
                        mx_q = mx_q.max(sq);
                    }
                    let sum: f32 = scores.iter().map(|(_, s)| (s - mx).exp()).sum();
                    for (pos, s) in scores {
                        let p = (s - mx).exp() / sum;
                        let vb = (pos * n_kv_heads + kh) * hd;
                        for d in 0..hd {
                            cpu_dec[h * hd + d] += p * v_ref[vb + d];
                        }
                    }
                    let sum_q: f32 = scores_q.iter().map(|(_, s)| (s - mx_q).exp()).sum();
                    for (pos, s) in scores_q {
                        let p = (s - mx_q).exp() / sum_q;
                        let vb = (pos * n_kv_heads + kh) * hd;
                        for d in 0..hd {
                            cpu_dec_q[h * hd + d] += p * v_dec_host[vb + d];
                        }
                    }
                }
                let cd = cos_sim(&gpu_dec, &cpu_dec);
                assert!(
                    cd >= min_cos,
                    "k4v{v_bits}h decode roundtrip win={win_size} cos={cd} < {min_cos}"
                );
                let dec_q_diff = max_abs_diff(&gpu_dec, &cpu_dec_q);
                assert!(
                    dec_q_diff < 1e-3,
                    "k4v{v_bits}h decode exact parity win={win_size} diff={dec_q_diff}"
                );

                // Prefill batch=4 at pos=0 (fresh causal pass using g_qp from fused_rope)
                let g_out_p_rot = dev.empty_f32(4 * n_heads * hd);
                let g_out_p = dev.empty_f32(4 * n_heads * hd);
                if v_bits == 3 {
                    uma_quant_v3_kernels::flash_attention_kv_k4v3h_ex(
                        &dev,
                        &g_qp,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_out_p_rot,
                        Some(&g_po),
                        Some(&g_pm),
                        4,
                        0,
                        n_heads,
                        n_kv_heads,
                        hd,
                        block_size,
                        k_stride_u32,
                        v_stride_u32,
                        scale,
                        win_size,
                    );
                } else {
                    uma_quant_v3_kernels::flash_attention_kv_k4v2h_ex(
                        &dev,
                        &g_qp,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_out_p_rot,
                        Some(&g_po),
                        Some(&g_pm),
                        4,
                        0,
                        n_heads,
                        n_kv_heads,
                        hd,
                        block_size,
                        k_stride_u32,
                        v_stride_u32,
                        scale,
                        win_size,
                    );
                }
                uma_quant_kernels::fwht_rows_block32(
                    &dev,
                    &g_out_p_rot,
                    &g_out_p,
                    4 * n_heads * hd,
                );
                let gpu_pre = dev.read_f32(&g_out_p).unwrap();

                let mut cpu_pre = vec![0.0f32; 4 * n_heads * hd];
                for t in 0..4 {
                    let p_min = if win_size > 0 {
                        usize::saturating_sub(t + 1, win_size)
                    } else {
                        0
                    };
                    for h in 0..n_heads {
                        let kh = h / (n_heads / n_kv_heads);
                        let mut scores = Vec::new();
                        let mut mx = f32::NEG_INFINITY;
                        for pos in p_min..=t {
                            let kb = (pos * n_kv_heads + kh) * hd;
                            let qb = (t * n_heads + h) * hd;
                            let dot: f32 = (0..hd).map(|d| q_rot_ref[qb + d] * k_ref[kb + d]).sum();
                            let s = dot * scale;
                            scores.push((pos, s));
                            mx = mx.max(s);
                        }
                        let sum: f32 = scores.iter().map(|(_, s)| (s - mx).exp()).sum();
                        for (pos, s) in scores {
                            let p = (s - mx).exp() / sum;
                            let vb = (pos * n_kv_heads + kh) * hd;
                            for d in 0..hd {
                                cpu_pre[(t * n_heads + h) * hd + d] += p * v_ref[vb + d];
                            }
                        }
                    }
                }
                let cp = cos_sim(&gpu_pre, &cpu_pre);
                assert!(
                    cp >= min_cos,
                    "k4v{v_bits}h prefill roundtrip win={win_size} cos={cp} < {min_cos}"
                );
            }
        }
    }

    #[test]
    fn v3_uprog24_hc_collapse_fwht_and_moe_down_flattened_parity() {
        let dev = test_device();
        let cos_sim = |a: &[f32], b: &[f32]| -> f32 {
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            (dot / (na.sqrt() * nb.sqrt() + 1e-12)) as f32
        };
        if dev.plane_size_min < 32 {
            return;
        }

        let hc = 4usize;
        let h = 128usize;
        let hc_lr = 256usize;
        let eps = 1e-6f32;
        let streams: Vec<f32> = (0..hc * h)
            .map(|i| (((i * 23 + 5) % 43) as f32 - 21.0) * 0.04)
            .collect();
        let norm_w: Vec<f32> = (0..hc * h).map(|i| 0.8 + (i % 7) as f32 * 0.05).collect();
        let g_streams = dev.create_f32(&streams);
        let g_nw = dev.create_f32(&norm_w);
        let g_xn = dev.empty_f32(hc * h);
        let g_qs = dev.empty_u32((hc * h / 4).next_multiple_of(4));
        let g_sc = dev.empty_f32(hc * h / 32);
        let g_sm = dev.empty_u32(hc * h / 32);
        hyperconn::grouped_rms_norm_fwht_q8_1_blocksum(
            &dev,
            &g_streams,
            &g_nw,
            Some(&g_xn),
            &g_qs,
            &g_sc,
            &g_sm,
            1,
            hc,
            h,
            eps,
        );
        let gpu_xn = dev.read_f32(&g_xn).unwrap();
        let mut cpu_xn = vec![0.0f32; hc * h];
        for s in 0..hc {
            let mut ss = 0.0f32;
            for d in 0..h {
                let v = streams[s * h + d];
                ss += v * v;
            }
            let inv = 1.0f32 / (ss / h as f32 + eps).sqrt();
            for d in 0..h {
                cpu_xn[s * h + d] = streams[s * h + d] * inv * norm_w[s * h + d];
            }
        }
        assert!(
            max_abs_diff(&gpu_xn, &cpu_xn) < 1e-4,
            "grouped_rms_norm_fwht diff={}",
            max_abs_diff(&gpu_xn, &cpu_xn)
        );

        let g_lo_inj = dev.create_f32(
            &(0..hc_lr + hc)
                .map(|i| (((i * 13 + 2) % 31) as f32 - 15.0) * 0.08)
                .collect::<Vec<_>>(),
        );
        let g_inj = dev.empty_f32(hc);
        let g_alt_qs = dev.empty_u32((hc_lr / 4).next_multiple_of(4));
        let g_alt_sc = dev.empty_f32(hc_lr / 32);
        let g_alt_sm = dev.empty_u32(hc_lr / 32);
        hyperconn::qwen4_hc_silu_scale_fwht_q8_1_blocksum(
            &dev, &g_lo_inj, &g_inj, &g_alt_qs, &g_alt_sc, &g_alt_sm, 1, hc_lr, hc, hc,
        );

        if !(dev.supports_native_dp4a && dev.supports_f16) {
            return;
        }

        // Verify gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1 vs gemv_uprog24_full_q8_1_blocksum_dp4a
        let up_rows = hc * h;
        let w_up: Vec<f32> = (0..up_rows * hc_lr)
            .map(|i| (((i * 17 + 9) % 47) as f32 - 23.0) * 0.025)
            .collect();
        let q_up = dubu_core::quantize_uprog24(&w_up, up_rows, hc_lr).unwrap();
        let mut w_up_deq = vec![0.0f32; up_rows * hc_lr];
        for r in 0..up_rows {
            dubu_core::dequantize_uprog24_row(
                &q_up,
                r,
                &mut w_up_deq[r * hc_lr..(r + 1) * hc_lr],
                false,
            )
            .unwrap();
        }
        let g_phi = dev.create_u32(bytemuck::cast_slice(&q_up.plane_hi));
        let g_plo = dev.create_u32(bytemuck::cast_slice(&q_up.plane_lo));
        let g_psc = dev.create_u32(bytemuck::cast_slice(&q_up.scales));

        let lo_inj_host = dev.read_f32(&g_lo_inj).unwrap();
        let inv_hc = 1.0f32 / hc as f32;
        let mut lo_silu = vec![0.0f32; hc_lr];
        for i in 0..hc_lr {
            let v = lo_inj_host[i] * inv_hc;
            lo_silu[i] = v / (1.0 + (-v).exp());
        }
        let mut cpu_cur = vec![0.0f32; h];
        for d in 0..h {
            let mut acc = 0.0f32;
            for s in 0..hc {
                let row = s * h + d;
                let g: f32 = (0..hc_lr)
                    .map(|k| w_up_deq[row * hc_lr + k] * lo_silu[k])
                    .sum();
                let sig = 1.0 / (1.0 + (-g).exp());
                acc += cpu_xn[s * h + d] * sig;
            }
            cpu_cur[d] = acc * inv_hc;
        }

        let g_cur = dev.empty_f32(h);
        let g_plain_qs = dev.empty_u32((h / 4).next_multiple_of(4));
        let g_plain_sc = dev.empty_f32(h / 32);
        let g_fwht_qs = dev.empty_u32((h / 4).next_multiple_of(4));
        let g_fwht_sc = dev.empty_f32(h / 32);
        let g_fwht_sm = dev.empty_u32(h / 32);
        uma_quant_kernels::gemv_uprog24_q8_1_hc_up_collapse_fwht_blocksum_b1(
            &dev,
            &g_phi,
            &g_plo,
            &g_psc,
            &g_alt_qs,
            &g_alt_sc,
            &g_alt_sm,
            &g_xn,
            Some(&g_cur),
            Some((&g_plain_qs, &g_plain_sc)),
            Some((&g_fwht_qs, &g_fwht_sc, Some(&g_fwht_sm))),
            hc,
            h,
            hc_lr,
        );
        let gpu_cur = dev.read_f32(&g_cur).unwrap();
        assert!(
            cos_sim(&gpu_cur, &cpu_cur) > 0.999 && max_abs_diff(&gpu_cur, &cpu_cur) < 0.05,
            "gemv_uprog24_q8_1_hc_up_collapse mismatch: cos={} mad={}",
            cos_sim(&gpu_cur, &cpu_cur),
            max_abs_diff(&gpu_cur, &cpu_cur)
        );

        // Verify emitted FWHT Q8_1 matches downstream DP4A GEMV on H cols.
        let g_probe_out = dev.empty_f32(h);
        let q_probe = dubu_core::quantize_uprog24(
            &(0..h * h)
                .map(|i| (((i * 11 + 3) % 29) as f32 - 14.0) * 0.03)
                .collect::<Vec<_>>(),
            h,
            h,
        )
        .unwrap();
        let g_p_hi = dev.create_u32(bytemuck::cast_slice(&q_probe.plane_hi));
        let g_p_lo = dev.create_u32(bytemuck::cast_slice(&q_probe.plane_lo));
        let g_p_sc = dev.create_u32(bytemuck::cast_slice(&q_probe.scales));
        uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
            &dev,
            &g_p_hi,
            &g_p_lo,
            &g_p_sc,
            &g_fwht_qs,
            &g_fwht_sc,
            &g_fwht_sm,
            &g_probe_out,
            h,
            h,
        );
        let gpu_probe = dev.read_f32(&g_probe_out).unwrap();
        let mut w_probe_deq = vec![0.0f32; h * h];
        for r in 0..h {
            dubu_core::dequantize_uprog24_row(
                &q_probe,
                r,
                &mut w_probe_deq[r * h..(r + 1) * h],
                false,
            )
            .unwrap();
        }
        let cpu_probe = dubu_core::cpu_matvec_f32(&w_probe_deq, &gpu_cur, h, h, 1);
        assert!(
            cos_sim(&gpu_probe, &cpu_probe) > 0.999,
            "hc_up emitted fwht q8_1 downstream dp4a cos={}",
            cos_sim(&gpu_probe, &cpu_probe)
        );

        // Verify flattened `ku * bpr` moe_down_weighted_uprog24_blocksum_dp4a_rp_kernel (d_ff=256 < 32*32)
        let n_exp = 6usize;
        let k_used = 4usize;
        let d_ff = 256usize;
        let m_h = 128usize;
        let mut g_b = Vec::new();
        let mut g_lo_b = Vec::new();
        let mut g_sc_b = Vec::new();
        let mut u_b = Vec::new();
        let mut u_lo_b = Vec::new();
        let mut u_sc_b = Vec::new();
        let mut d_b = Vec::new();
        let mut d_lo_b = Vec::new();
        let mut d_sc_b = Vec::new();
        let mut gw = Vec::new();
        let mut uw = Vec::new();
        let mut dw = Vec::new();
        for e in 0..n_exp {
            let mg: Vec<f32> = (0..d_ff * m_h)
                .map(|i| (((i + e * 7) % 31) as f32 - 15.0) * 0.03)
                .collect();
            let mu: Vec<f32> = (0..d_ff * m_h)
                .map(|i| (((i + e * 13) % 37) as f32 - 18.0) * 0.025)
                .collect();
            let md: Vec<f32> = (0..m_h * d_ff)
                .map(|i| (((i + e * 19) % 29) as f32 - 14.0) * 0.03)
                .collect();
            let qmg = dubu_core::quantize_uprog24(&mg, d_ff, m_h).unwrap();
            let qmu = dubu_core::quantize_uprog24(&mu, d_ff, m_h).unwrap();
            let qmd = dubu_core::quantize_uprog24(&md, m_h, d_ff).unwrap();
            g_b.extend_from_slice(bytemuck::cast_slice(&qmg.plane_hi));
            g_lo_b.extend_from_slice(bytemuck::cast_slice(&qmg.plane_lo));
            g_sc_b.extend_from_slice(bytemuck::cast_slice(&qmg.scales));
            u_b.extend_from_slice(bytemuck::cast_slice(&qmu.plane_hi));
            u_lo_b.extend_from_slice(bytemuck::cast_slice(&qmu.plane_lo));
            u_sc_b.extend_from_slice(bytemuck::cast_slice(&qmu.scales));
            d_b.extend_from_slice(bytemuck::cast_slice(&qmd.plane_hi));
            d_lo_b.extend_from_slice(bytemuck::cast_slice(&qmd.plane_lo));
            d_sc_b.extend_from_slice(bytemuck::cast_slice(&qmd.scales));
            let mut g_deq = vec![0.0f32; d_ff * m_h];
            let mut u_deq = vec![0.0f32; d_ff * m_h];
            let mut d_deq = vec![0.0f32; m_h * d_ff];
            for r in 0..d_ff {
                dubu_core::dequantize_uprog24_row(
                    &qmg,
                    r,
                    &mut g_deq[r * m_h..(r + 1) * m_h],
                    false,
                )
                .unwrap();
                dubu_core::dequantize_uprog24_row(
                    &qmu,
                    r,
                    &mut u_deq[r * m_h..(r + 1) * m_h],
                    false,
                )
                .unwrap();
            }
            for r in 0..m_h {
                dubu_core::dequantize_uprog24_row(
                    &qmd,
                    r,
                    &mut d_deq[r * d_ff..(r + 1) * d_ff],
                    false,
                )
                .unwrap();
            }
            gw.push(g_deq);
            uw.push(u_deq);
            dw.push(d_deq);
        }
        let mx: Vec<f32> = (0..m_h).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
        let top_idx = [1u32, 3, 5, 0];
        let top_w = [0.4f32, 0.3, 0.2, 0.1];
        let mut cpu_moe = vec![0.0f32; m_h];
        for s in 0..k_used {
            let e = top_idx[s] as usize;
            let wt = top_w[s];
            let mut act = vec![0.0f32; d_ff];
            for r in 0..d_ff {
                let gv: f32 = gw[e][r * m_h..(r + 1) * m_h]
                    .iter()
                    .zip(&mx)
                    .map(|(a, b)| a * b)
                    .sum();
                let uv: f32 = uw[e][r * m_h..(r + 1) * m_h]
                    .iter()
                    .zip(&mx)
                    .map(|(a, b)| a * b)
                    .sum();
                act[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for r in 0..m_h {
                let dv: f32 = dw[e][r * d_ff..(r + 1) * d_ff]
                    .iter()
                    .zip(&act)
                    .map(|(a, b)| a * b)
                    .sum();
                cpu_moe[r] += wt * dv;
            }
        }
        let gm_x = dev.create_f32(&mx);
        let gm_qs = dev.empty_u32((m_h / 4).next_multiple_of(4));
        let gm_sc = dev.empty_f32(m_h / 32);
        let gm_sm = dev.empty_u32(m_h / 32);
        uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
            &dev, &gm_x, &gm_qs, &gm_sc, &gm_sm, m_h,
        );
        let gm_aqs = dev.empty_u32((k_used * d_ff / 4).next_multiple_of(4));
        let gm_asc = dev.empty_f32(k_used * d_ff / 32);
        let gm_asm = dev.empty_u32(k_used * d_ff / 32);
        let gm_out = dev.empty_f32(m_h);
        moe::moe_forward_uprog24_q8_1_blocksum(
            &dev,
            &dev.create_u32(&g_b),
            &dev.create_u32(&g_lo_b),
            &dev.create_u32(&g_sc_b),
            &dev.create_u32(&u_b),
            &dev.create_u32(&u_lo_b),
            &dev.create_u32(&u_sc_b),
            &dev.create_u32(&d_b),
            &dev.create_u32(&d_lo_b),
            &dev.create_u32(&d_sc_b),
            &gm_qs,
            &gm_sc,
            &gm_sm,
            &dev.create_u32(&top_idx),
            &dev.create_f32(&top_w),
            &gm_aqs,
            &gm_asc,
            &gm_asm,
            None,
            None,
            &gm_out,
            1,
            m_h,
            d_ff,
            k_used,
            0.0,
            0.0,
            0,
        );
        let gpu_moe = dev.read_f32(&gm_out).unwrap();
        assert!(
            cos_sim(&gpu_moe, &cpu_moe) > 0.999 && max_abs_diff(&gpu_moe, &cpu_moe) < 0.08,
            "flattened moe_down uprog24 mismatch: cos={} mad={}",
            cos_sim(&gpu_moe, &cpu_moe),
            max_abs_diff(&gpu_moe, &cpu_moe)
        );
    }
}
