use dubu_core::core::{DType, f16_bits_to_f32, f32_to_f16_bits};
use rayon::prelude::*;

use crate::npu::backend::{DraftTokenSource, GemmExecutor};
use crate::npu::error::{NpuError, Result};

/// Parallel CPU reference NPU GEMM executor operating directly on DUBU's `Q8_0SoA` and `Q4_0SoA`
/// weight buffers. Used for numerical parity verification and deterministic fallback testing.
pub struct ReferenceNpuGemm;

impl GemmExecutor for ReferenceNpuGemm {
    fn name(&self) -> &'static str {
        "reference-npu"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F16 | DType::Q8_0 | DType::Q4_0)
    }

    fn supports_f16_gemm(&self) -> bool {
        true
    }

    fn gemm_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<u16>> {
        let x_f32: Vec<f32> = x_f16.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
        let y_f32 = self.gemm_f32_with_f16_weights(&x_f32, w_kn_f16, batch, cols, rows)?;
        Ok(y_f32.par_iter().map(|&v| f32_to_f16_bits(v)).collect())
    }

    fn gemm_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        if x_f32.len() < batch * cols || w_kn_f16.len() < cols * rows {
            return Err(NpuError::ShapeMismatch(format!(
                "reference f16 GEMM buffer mismatch for [{batch}x{cols}x{rows}]"
            )));
        }
        let mut out = vec![0.0f32; batch * rows];
        out.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(b_idx, out_row)| {
                let x_row = &x_f32[b_idx * cols..(b_idx + 1) * cols];
                out_row.fill(0.0);
                for (k_idx, &xv) in x_row.iter().enumerate() {
                    let w_row = &w_kn_f16[k_idx * rows..(k_idx + 1) * rows];
                    for (dst, &wb) in out_row.iter_mut().zip(w_row.iter()) {
                        *dst += xv * f16_bits_to_f32(wb);
                    }
                }
            });
        Ok(out)
    }

    fn gemm_q8_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    ) -> Result<Vec<f32>> {
        if !cols.is_multiple_of(32) {
            return Err(NpuError::ShapeMismatch(format!(
                "Q8_0 cols must be divisible by 32, got {cols}"
            )));
        }
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "x_f32 len {} < batch*cols ({}*{}={})",
                x_f32.len(),
                batch,
                cols,
                batch * cols
            )));
        }
        let blocks_per_row = cols / 32;
        if qs_row_stride_u32 < blocks_per_row * 8
            || scales_per_row_u32 < blocks_per_row.div_ceil(2)
            || qs_u32.len() < rows * qs_row_stride_u32
            || scales_u32.len() < rows * scales_per_row_u32
        {
            return Err(NpuError::ShapeMismatch(
                "Q8_0SoA buffer smaller than declared matrix".into(),
            ));
        }

        let mut out = vec![0.0f32; batch * rows];
        out.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(b_idx, out_row)| {
                let x_row = &x_f32[b_idx * cols..(b_idx + 1) * cols];
                for (r, dst) in out_row.iter_mut().enumerate() {
                    let q_row = &qs_u32[r * qs_row_stride_u32..];
                    let s_row = &scales_u32[r * scales_per_row_u32..];
                    let mut sum = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let sw = s_row[blk / 2];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let x_blk = &x_row[blk * 32..(blk + 1) * 32];
                        let mut blk_dot = 0.0f32;
                        for w in 0..8 {
                            let bytes = q_row[blk * 8 + w].to_le_bytes();
                            let base = w * 4;
                            blk_dot += (bytes[0] as i8) as f32 * x_blk[base];
                            blk_dot += (bytes[1] as i8) as f32 * x_blk[base + 1];
                            blk_dot += (bytes[2] as i8) as f32 * x_blk[base + 2];
                            blk_dot += (bytes[3] as i8) as f32 * x_blk[base + 3];
                        }
                        sum += d * blk_dot;
                    }
                    *dst = sum;
                }
            });
        Ok(out)
    }

    fn gemm_q4_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    ) -> Result<Vec<f32>> {
        if !cols.is_multiple_of(32) {
            return Err(NpuError::ShapeMismatch(format!(
                "Q4_0 cols must be divisible by 32, got {cols}"
            )));
        }
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "x_f32 len {} < batch*cols ({}*{}={})",
                x_f32.len(),
                batch,
                cols,
                batch * cols
            )));
        }
        let blocks_per_row = cols / 32;
        if scales_per_row_u32 < blocks_per_row.div_ceil(2)
            || qs_u32.len() < rows * blocks_per_row * 4
            || scales_u32.len() < rows * scales_per_row_u32
        {
            return Err(NpuError::ShapeMismatch(
                "Q4_0SoA buffer smaller than declared matrix".into(),
            ));
        }

        let mut out = vec![0.0f32; batch * rows];
        out.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(b_idx, out_row)| {
                let x_row = &x_f32[b_idx * cols..(b_idx + 1) * cols];
                for (r, dst) in out_row.iter_mut().enumerate() {
                    let q_row = &qs_u32[r * blocks_per_row * 4..];
                    let s_row = &scales_u32[r * scales_per_row_u32..];
                    let mut sum = 0.0f32;
                    for blk in 0..blocks_per_row {
                        let sw = s_row[blk / 2];
                        let s_bits = if blk % 2 == 0 {
                            (sw & 0xFFFF) as u16
                        } else {
                            (sw >> 16) as u16
                        };
                        let d = f16_bits_to_f32(s_bits);
                        let x_blk = &x_row[blk * 32..(blk + 1) * 32];
                        let mut blk_dot = 0.0f32;
                        for w in 0..4 {
                            let bytes = q_row[blk * 4 + w].to_le_bytes();
                            for (j, byte) in bytes.into_iter().enumerate() {
                                let idx = w * 4 + j;
                                let lo = ((byte & 0x0F) as i32 - 8) as f32;
                                let hi = ((byte >> 4) as i32 - 8) as f32;
                                blk_dot += lo * x_blk[idx] + hi * x_blk[idx + 16];
                            }
                        }
                        sum += d * blk_dot;
                    }
                    *dst = sum;
                }
            });
        Ok(out)
    }
}

/// Prompt n-gram lookup drafter implementing [`DraftTokenSource`] as a zero-weight fallback.
#[derive(Debug, Clone)]
pub struct NgramDraftSource {
    pub ngram_n: usize,
}

impl Default for NgramDraftSource {
    fn default() -> Self {
        Self { ngram_n: 3 }
    }
}

impl DraftTokenSource for NgramDraftSource {
    fn name(&self) -> &'static str {
        "ngram-lookup"
    }

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>> {
        let n = self.ngram_n.max(1);
        if history.len() <= n || max_k == 0 {
            return Ok(Vec::new());
        }
        let needle = &history[history.len() - n..];
        let limit = history.len() - n;
        for start in (0..limit).rev() {
            if &history[start..start + n] == needle {
                let avail = (limit - start).min(max_k);
                return Ok(history[start + n..start + n + avail].to_vec());
            }
        }
        Ok(Vec::new())
    }

    fn reset(&mut self) {}

    fn weights_bytes(&self) -> u64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::{
        NpuMode, NpuOffloadConfig, dequantize_q4_0_row, dequantize_q8_0_row, quantize_q4_0_row,
        quantize_q8_0_row, repack_q4_0, repack_q8_0,
    };

    #[test]
    fn reference_npu_gemm_matches_dequant_matmul_q8_0_and_q4_0() {
        let rows = 16;
        let cols = 128;
        let batch = 4;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.019).sin() * 0.8)
            .collect();
        let x_f32: Vec<f32> = (0..batch * cols)
            .map(|i| ((i as f32) * 0.031).cos() * 0.6)
            .collect();

        // Q8_0
        let mut raw_q8 = Vec::new();
        let mut deq_q8 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let rq = quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap();
            dequantize_q8_0_row(&rq, &mut deq_q8[r * cols..(r + 1) * cols]).unwrap();
            raw_q8.extend_from_slice(&rq);
        }
        let rep_q8 = repack_q8_0(&raw_q8, rows, cols).unwrap();
        let exec = ReferenceNpuGemm;
        let got_q8 = exec
            .gemm_q8_0_soa(
                &rep_q8.qs,
                &rep_q8.scales,
                &x_f32,
                batch,
                rows,
                cols,
                (cols / 32) * 8,
                rep_q8.scales_per_row_u32,
            )
            .unwrap();

        for b in 0..batch {
            for r in 0..rows {
                let expected: f32 = (0..cols)
                    .map(|c| deq_q8[r * cols + c] * x_f32[b * cols + c])
                    .sum();
                let diff = (got_q8[b * rows + r] - expected).abs();
                assert!(diff < 1e-4, "q8 diff={diff}");
            }
        }

        // Q4_0
        let mut raw_q4 = Vec::new();
        let mut deq_q4 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let rq = quantize_q4_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap();
            dequantize_q4_0_row(&rq, &mut deq_q4[r * cols..(r + 1) * cols]).unwrap();
            raw_q4.extend_from_slice(&rq);
        }
        let rep_q4 = repack_q4_0(&raw_q4, rows, cols).unwrap();
        let got_q4 = exec
            .gemm_q4_0_soa(
                &rep_q4.qs,
                &rep_q4.scales,
                &x_f32,
                batch,
                rows,
                cols,
                rep_q4.scales_per_row_u32,
            )
            .unwrap();

        for b in 0..batch {
            for r in 0..rows {
                let expected: f32 = (0..cols)
                    .map(|c| deq_q4[r * cols + c] * x_f32[b * cols + c])
                    .sum();
                let diff = (got_q4[b * rows + r] - expected).abs();
                assert!(diff < 1e-4, "q4 diff={diff}");
            }
        }
    }

    #[test]
    fn session_offload_and_graceful_fallback() {
        let cfg = NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        };
        let session = crate::npu::NpuSession::with_reference_executor(cfg);
        assert!(session.should_offload_prefill_gemm(DType::Q8_0, 16, 64, 64));
        assert!(!session.should_offload_prefill_gemm(DType::Q8_0, 8, 64, 64));

        // Bad shape triggers recorded fallback returning None rather than panicking.
        let res = session.try_gemm_q8_0_soa(&[], &[], &[], 16, 64, 64, 16, 1);
        assert!(res.is_none());
        let stats = session.stats();
        assert_eq!(stats.fallback_count, 1);
        assert!(stats.fallback_reason.is_some());
        assert!(!stats.circuit_open);

        // Second consecutive failure with max_consecutive_fallbacks=2 opens the circuit breaker.
        let cfg2 = NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 16,
            max_consecutive_fallbacks: 2,
            ..NpuOffloadConfig::default()
        };
        let s2 = crate::npu::NpuSession::with_reference_executor(cfg2);
        assert!(
            s2.try_gemm_q8_0_soa(&[], &[], &[], 16, 64, 64, 16, 1)
                .is_none()
        );
        assert!(!s2.is_circuit_open());
        assert!(
            s2.try_gemm_q8_0_soa(&[], &[], &[], 16, 64, 64, 16, 1)
                .is_none()
        );
        assert!(s2.is_circuit_open());
        assert!(!s2.should_offload_prefill_gemm(DType::Q8_0, 16, 64, 64));

        s2.reset_circuit();
        assert!(!s2.is_circuit_open());
        assert!(s2.should_offload_prefill_gemm(DType::Q8_0, 16, 64, 64));
    }

    #[test]
    fn host_fp16_cache_pins_without_thrashing_when_full() {
        let cfg = NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            max_npu_ram_bytes: Some(16), // Fits 8 u16 values total
            ..NpuOffloadConfig::default()
        };
        let session = crate::npu::NpuSession::with_reference_executor(cfg);
        let mut builds = 0usize;

        let w1 = session
            .get_or_pin_f16_weights(1, 8, || {
                builds += 1;
                Ok(vec![1u16; 4])
            })
            .unwrap()
            .unwrap();
        assert_eq!(w1.len(), 4);
        assert_eq!(builds, 1);

        let w2 = session
            .get_or_pin_f16_weights(2, 8, || {
                builds += 1;
                Ok(vec![2u16; 4])
            })
            .unwrap()
            .unwrap();
        assert_eq!(w2.len(), 4);
        assert_eq!(builds, 2);

        // Cache is now full (16/16 bytes); key 3 must return Ok(None) WITHOUT calling build
        // or evicting keys 1 and 2.
        let w3 = session
            .get_or_pin_f16_weights(3, 8, || {
                builds += 1;
                Ok(vec![3u16; 4])
            })
            .unwrap();
        assert!(w3.is_none());
        assert_eq!(builds, 2);

        // Key 1 remains pinned.
        let w1_hit = session
            .get_or_pin_f16_weights(1, 8, || {
                builds += 1;
                Ok(vec![9u16; 4])
            })
            .unwrap()
            .unwrap();
        assert_eq!(*w1_hit, vec![1u16; 4]);
        assert_eq!(builds, 2);
    }

    #[test]
    fn hybrid_parallel_split_respects_calibration_min_batch_and_mac_floor() {
        let cfg = NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            prefill_min_batch: 32,
            parallel_split: true,
            ..NpuOffloadConfig::default()
        };
        let session = crate::npu::NpuSession::with_reference_executor(cfg);
        session.set_calibration(dubu_core::core::NpuCalibration {
            hardware_fingerprint: "test".into(),
            gpu_prefill_gflops: 1200.0,
            npu_prefill_gflops: 1100.0,
            handoff_overhead_us: 180.0,
            recommended_prefill_min_batch: 128,
            ..dubu_core::core::NpuCalibration::default()
        });

        // Below calibrated min_batch (64 < 128) -> skipped in Hybrid even for large matrices.
        assert!(!session.should_parallel_split_gemm(DType::Q8_0, 64, 4096, 4096));
        // At calibrated min_batch (128) but tiny shared-expert matrix (128*512*2048 < 128*2048*2048) -> skipped.
        assert!(!session.should_parallel_split_gemm(DType::Q8_0, 128, 512, 2048));
        // At calibrated min_batch (128) and meeting the MAC floor (>= 128*2048*2048) -> enabled.
        assert!(session.should_parallel_split_gemm(DType::Q8_0, 128, 2048, 2048));
        assert!(session.should_parallel_split_gemm(DType::Q8_0, 128, 4096, 4096));
    }
}
