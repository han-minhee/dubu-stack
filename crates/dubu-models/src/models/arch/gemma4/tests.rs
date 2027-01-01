#[cfg(all(feature = "hip", target_os = "linux"))]
struct Rng(u64);

#[cfg(all(feature = "hip", target_os = "linux"))]
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as u32
    }

    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32(scale)).collect()
    }

    fn norm_vec(&mut self, len: usize) -> Vec<f32> {
        (0..len)
            .map(|_| 0.8 + 0.4 * ((self.next_u32() as f32) / (u32::MAX as f32)))
            .collect()
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
mod hip_fp16_128_tests {
    use super::Rng;
    use crate::models::arch::gemma4::helpers::{
        can_linear_pre_fwht_fp16_128, try_linear_pre_fwht_fp16_128,
    };
    use crate::models::scratch::WeightMatrix;
    use dubu_kernels::kernels::hiprtc::{
        can_use_hiprtc, try_fwht32_f32_to_f16, try_geglu_fwht32_f32_to_f16, try_gemm_rq_128x128,
    };
    use dubu_kernels::kernels::{BackendPreference, Device};

    fn cpu_fwht32(v: &mut [f32; 32]) {
        let mut h = 1;
        while h < 32 {
            let mut i = 0;
            while i < 32 {
                for j in 0..h {
                    let a = v[i + j];
                    let b = v[i + j + h];
                    v[i + j] = a + b;
                    v[i + j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        let s = 1.0f32 / (32.0f32).sqrt();
        for x in v.iter_mut() {
            *x *= s;
        }
    }

    fn cpu_gelu_tanh(x: f32) -> f32 {
        let k = (2.0f32 / std::f32::consts::PI).sqrt();
        0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())
    }

    fn unpack_f16_words(words: &[u32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(words.len() * 2);
        for &w in words {
            out.push(half::f16::from_bits((w & 0xFFFF) as u16).to_f32());
            out.push(half::f16::from_bits((w >> 16) as u16).to_f32());
        }
        out
    }

    #[test]
    fn gemma4_fp16_128_fwht_and_geglu_parity() {
        let Ok(dev) = Device::init(BackendPreference::Hip) else {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but HIP Device::init failed");
            }
            return;
        };
        if !can_use_hiprtc(&dev) {
            return;
        }

        let mut rng = Rng::new(5150);
        let batch = 128usize;
        let cols = 128usize;
        let n_blocks = batch * (cols / 32);
        let gate_h = rng.vec(batch * cols, 1.5);
        let up_h = rng.vec(batch * cols, 1.5);

        // 1. Standalone fwht32_f32_to_f16 (write_rot=true)
        let src_g = dev.create_f32(&gate_h);
        let dst_f16 = dev.empty_u32(batch * (cols / 2));
        let dst_rot = dev.empty_f32(batch * cols);
        assert!(try_fwht32_f32_to_f16(
            &dev,
            &src_g,
            &dst_f16,
            Some(&dst_rot),
            batch,
            cols
        ));
        let got_rot = dev.read_f32(&dst_rot).unwrap();
        let got_f16 = unpack_f16_words(&dev.read_u32(&dst_f16).unwrap());
        let mut max_rot_err = 0.0f32;
        let mut max_f16_err = 0.0f32;
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 32];
            blk.copy_from_slice(&gate_h[b * 32..(b + 1) * 32]);
            cpu_fwht32(&mut blk);
            for i in 0..32 {
                let idx = b * 32 + i;
                max_rot_err = max_rot_err.max((got_rot[idx] - blk[i]).abs());
                let exp_h = half::f16::from_f32(blk[i]).to_f32();
                max_f16_err = max_f16_err.max((got_f16[idx] - exp_h).abs());
            }
        }
        assert!(
            max_rot_err < 1e-4,
            "fwht32_f32_to_f16 f32 rot err={max_rot_err}"
        );
        assert!(
            max_f16_err < 2e-3,
            "fwht32_f32_to_f16 f16 err={max_f16_err}"
        );

        // 2. Fused geglu_fwht32_f32_to_f16 (write_rot=true)
        let gate_g = dev.create_f32(&gate_h);
        let up_g = dev.create_f32(&up_h);
        let geglu_f16 = dev.empty_u32(batch * (cols / 2));
        assert!(try_geglu_fwht32_f32_to_f16(
            &dev, &gate_g, &up_g, &geglu_f16, batch, cols, true
        ));
        let got_geglu_rot = dev.read_f32(&gate_g).unwrap();
        let got_geglu_f16 = unpack_f16_words(&dev.read_u32(&geglu_f16).unwrap());
        let mut max_g_rot = 0.0f32;
        let mut max_g_f16 = 0.0f32;
        for b in 0..n_blocks {
            let mut blk = [0.0f32; 32];
            for i in 0..32 {
                let idx = b * 32 + i;
                blk[i] = cpu_gelu_tanh(gate_h[idx]) * up_h[idx];
            }
            cpu_fwht32(&mut blk);
            for i in 0..32 {
                let idx = b * 32 + i;
                max_g_rot = max_g_rot.max((got_geglu_rot[idx] - blk[i]).abs());
                let exp_h = half::f16::from_f32(blk[i]).to_f32();
                max_g_f16 = max_g_f16.max((got_geglu_f16[idx] - exp_h).abs());
            }
        }
        assert!(
            max_g_rot < 5e-4,
            "geglu_fwht32_f32_to_f16 f32 rot err={max_g_rot}"
        );
        assert!(
            max_g_f16 < 5e-3,
            "geglu_fwht32_f32_to_f16 f16 err={max_g_f16}"
        );
    }

    #[test]
    fn gemma4_fp16_128_wmma_all_formats_parity() {
        let Ok(dev) = Device::init(BackendPreference::Hip) else {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but HIP Device::init failed");
            }
            return;
        };
        if !can_use_hiprtc(&dev) {
            return;
        }

        let mut rng = Rng::new(5151);
        let batch = 128usize;
        let rows = 128usize;
        for cols in [128usize, 256usize, 2048usize] {
            let x_h = rng.vec(batch * cols, 0.5);
            let w_h = rng.vec(rows * cols, 0.25);

            let x_g = dev.create_f32(&x_h);
            let x_f16_stride = if cols.is_multiple_of(2048) {
                cols + 64
            } else {
                cols
            };
            let x_f16 = dev.empty_u32(batch * (x_f16_stride / 2));
            let x_rot = dev.empty_f32(batch * cols);
            assert!(try_fwht32_f32_to_f16(
                &dev,
                &x_g,
                &x_f16,
                Some(&x_rot),
                batch,
                cols
            ));

            let rep_up = dubu_core::core::quantize_uprog24(&w_h, rows, cols).unwrap();
            let rep_u3 = dubu_core::core::quantize_u3_sliced(&w_h, rows, cols).unwrap();
            let rep_spq3 = dubu_core::core::quantize_uspq3_ldlq(&w_h, rows, cols).unwrap();
            let rep_u45 = dubu_core::core::quantize_uprog45(&w_h, rows, cols).unwrap();
            let rep_u46 = dubu_core::core::quantize_uprog46(&w_h, rows, cols).unwrap();
            let rep_u8h = dubu_core::core::quantize_u8_h(&w_h, rows, cols).unwrap();

            let cases: [(&str, WeightMatrix); 6] = [
                (
                    "DQ4",
                    WeightMatrix::UProg24 {
                        plane_hi: dev.create_u32(&rep_up.plane_hi),
                        plane_lo: dev.create_u32(&rep_up.plane_lo),
                        scales: dev.create_u32(&rep_up.scales),
                        rows,
                        cols,
                        padded_rows: rep_up.padded_rows,
                    },
                ),
                (
                    "DQ3",
                    WeightMatrix::U3Sliced {
                        plane_b2: dev.create_u32(&rep_u3.plane_b2),
                        plane_b1: dev.create_u32(&rep_u3.plane_b1),
                        scales: dev.create_u32(&rep_u3.scales),
                        rows,
                        cols,
                        padded_rows: rep_u3.padded_rows,
                    },
                ),
                (
                    "DQ3X",
                    WeightMatrix::USpq3Ldlq {
                        plane_b2: dev.create_u32(&rep_spq3.dense.plane_b2),
                        plane_b1: dev.create_u32(&rep_spq3.dense.plane_b1),
                        scales: dev.create_u32(&rep_spq3.dense.scales),
                        outliers: dev.create_u32(&rep_spq3.outliers),
                        rows,
                        cols,
                        padded_rows: rep_spq3.dense.padded_rows,
                    },
                ),
                (
                    "DQ5",
                    WeightMatrix::UProg45 {
                        plane_b4: dev.create_u32(&rep_u45.plane_b4),
                        plane_b1: dev.create_u32(&rep_u45.plane_b1),
                        scales: dev.create_u32(&rep_u45.scales),
                        rows,
                        cols,
                        padded_rows: rep_u45.padded_rows,
                    },
                ),
                (
                    "DQ6",
                    WeightMatrix::UProg46 {
                        plane_b4: dev.create_u32(&rep_u46.plane_b4),
                        plane_b2: dev.create_u32(&rep_u46.plane_b2),
                        scales: dev.create_u32(&rep_u46.scales),
                        rows,
                        cols,
                        padded_rows: rep_u46.padded_rows,
                    },
                ),
                (
                    "U8H",
                    WeightMatrix::U8H {
                        qs: dev.create_u32(&rep_u8h.qs),
                        scales: dev.create_u32(&rep_u8h.scales),
                        rows,
                        cols,
                        padded_rows: rep_u8h.padded_rows,
                    },
                ),
            ];

            for (label, mat) in &cases {
                assert!(
                    can_linear_pre_fwht_fp16_128(&dev, mat, batch),
                    "expected can_linear_pre_fwht_fp16_128=true for {label}"
                );

                // Reference: dequantized matrix multiply in f64 on CPU
                let w_deq = mat.to_host_f32(&dev).unwrap();
                let mut ref_h = vec![0.0f32; batch * rows];
                for m in 0..batch {
                    for r in 0..rows {
                        let mut acc = 0.0f64;
                        for c in 0..cols {
                            acc += (x_h[m * cols + c] as f64) * (w_deq[r * cols + c] as f64);
                        }
                        ref_h[m * rows + r] = acc as f32;
                    }
                }

                // Candidate: new pure-FP16 128x128x64 path consuming pre-packed x_f16
                let out_new = dev.empty_f32(batch * rows);
                assert!(
                    try_linear_pre_fwht_fp16_128(&dev, mat, Some(&x_rot), &x_f16, &out_new, batch),
                    "try_linear_pre_fwht_fp16_128 returned false for {label}"
                );
                let new_h = dev.read_f32(&out_new).unwrap();

                let mut num = 0.0f64;
                let mut den = 0.0f64;
                for (&a, &b) in new_h.iter().zip(ref_h.iter()) {
                    assert!(a.is_finite(), "{label}: non-finite output {a}");
                    let d = (a - b) as f64;
                    num += d * d;
                    den += (b as f64) * (b as f64);
                }
                let rel_l2 = (num / den.max(1e-12)).sqrt();
                assert!(
                    rel_l2 < 0.005,
                    "{label} fp16_128 vs f64 ref rel_l2={rel_l2:.6} too high"
                );

                // Also verify direct `try_gemm_rq_128x128` for new fmt_id 1 and 5
                match mat {
                    WeightMatrix::U3Sliced {
                        plane_b2,
                        plane_b1,
                        scales,
                        ..
                    } => {
                        let out_rq = dev.empty_f32(batch * rows);
                        assert!(try_gemm_rq_128x128(
                            &dev, plane_b2, plane_b1, scales, scales, &x_rot, &out_rq, batch, rows,
                            cols, 1,
                        ));
                        let rq_h = dev.read_f32(&out_rq).unwrap();
                        let max_diff = new_h
                            .iter()
                            .zip(rq_h.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-3,
                            "fmt1 try_gemm_rq_128x128 vs _f16 max_diff={max_diff}"
                        );
                    }
                    WeightMatrix::U8H { qs, scales, .. } => {
                        let out_rq = dev.empty_f32(batch * rows);
                        assert!(try_gemm_rq_128x128(
                            &dev, qs, qs, scales, scales, &x_rot, &out_rq, batch, rows, cols, 5,
                        ));
                        let rq_h = dev.read_f32(&out_rq).unwrap();
                        let max_diff = new_h
                            .iter()
                            .zip(rq_h.iter())
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            max_diff < 1e-3,
                            "fmt5 try_gemm_rq_128x128 vs _f16 max_diff={max_diff}"
                        );
                    }
                    _ => {}
                }
            }
        }
    }
}
