use std::sync::atomic::Ordering;

use rayon::prelude::*;

use super::super::{dequant_q4_packed_to_f16_kn, dequant_q8_to_f16_kn, quant_graphs_enabled};
use super::can_run_direct;
use super::exec::IntelOpenVinoNpuExecutor;
use crate::npu::backend::GemmExecutor;
use crate::npu::error::{NpuError, Result};
use dubu_core::core::{DType, f16_bits_to_f32, f32_to_f16_bits};

impl GemmExecutor for IntelOpenVinoNpuExecutor {
    fn name(&self) -> &'static str {
        "intel-openvino-npu"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::F16 | DType::Q8_0 | DType::Q4_0)
    }

    fn supports_f16_gemm(&self) -> bool {
        true
    }

    fn supports_quantized_gemm(&self, dtype: DType) -> bool {
        if !quant_graphs_enabled() {
            return false;
        }
        match dtype {
            DType::Q4_0 => !self.quant_q4_unsupported.load(Ordering::Relaxed),
            DType::Q8_0 => !self.quant_q8_unsupported.load(Ordering::Relaxed),
            _ => false,
        }
    }

    fn gemm_f32_with_q4_weights(
        &self,
        x_f32: &[f32],
        w_q4_packed: &[u8],
        w_scales_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
        block_size: usize,
    ) -> Result<Vec<f32>> {
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "x_f32 len {} < batch*cols ({batch}*{cols})",
                x_f32.len()
            )));
        }
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        let bs = block_size.max(16);
        let n_blocks = cols.div_ceil(bs);
        let block_bytes = (bs * 4).div_ceil(8);
        if w_q4_packed.len() < rows * n_blocks * block_bytes || w_scales_f16.len() < rows * n_blocks
        {
            return Err(NpuError::ShapeMismatch(format!(
                "Q4 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
            )));
        }
        if quant_graphs_enabled() && !self.quant_q4_unsupported.load(Ordering::Relaxed) {
            match self.try_run_q4a16(x_f32, w_q4_packed, w_scales_f16, batch, cols, rows, bs) {
                Ok(out) => return Ok(out),
                Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                Err(e) => {
                    if !self.quant_q4_unsupported.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            "Intel OpenVINO NPU rejected W4A16 DequantizeLinear graph ({e}); falling back to FP16 dequant path"
                        );
                    }
                }
            }
        }
        let w_kn = dequant_q4_packed_to_f16_kn(w_q4_packed, w_scales_f16, cols, rows, bs)?;
        self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
    }

    fn gemm_f32_with_q8_weights(
        &self,
        x_f32: &[f32],
        w_q8: &[i8],
        w_scales_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
        block_size: usize,
    ) -> Result<Vec<f32>> {
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "x_f32 len {} < batch*cols ({batch}*{cols})",
                x_f32.len()
            )));
        }
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        let bs = block_size.max(16);
        let n_blocks = cols.div_ceil(bs);
        if w_q8.len() < rows * cols || w_scales_f16.len() < rows * n_blocks {
            return Err(NpuError::ShapeMismatch(format!(
                "Q8 weight/scale buffer too small for [{rows}x{cols}] block_size={bs}"
            )));
        }
        // `build_w8a8_matmul_model` uses per-channel (`axis=1`) weight scales; bypass lossy
        // requantization for block-quantized inputs (`n_blocks > 1`) to preserve exact parity.
        if n_blocks == 1
            && quant_graphs_enabled()
            && !self.quant_q8_unsupported.load(Ordering::Relaxed)
        {
            match self.try_run_w8a8(x_f32, w_q8, w_scales_f16, batch, cols, rows, bs) {
                Ok(out) => return Ok(out),
                Err(e @ NpuError::ShapeMismatch(_)) => return Err(e),
                Err(e) => {
                    if !self.quant_q8_unsupported.swap(true, Ordering::Relaxed) {
                        tracing::warn!(
                            "Intel OpenVINO NPU rejected W8A8 DequantizeLinear graph ({e}); falling back to FP16 dequant path"
                        );
                    }
                }
            }
        }
        let w_kn = dequant_q8_to_f16_kn(w_q8, w_scales_f16, cols, rows, bs)?;
        self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
    }

    fn gemm_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<u16>> {
        self.execute_f16(x_f16, w_kn_f16, batch, cols, rows)
    }

    fn gemm_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        let need = batch * cols;
        if x_f32.len() < need {
            return Err(NpuError::ShapeMismatch(format!(
                "x_f32 len {} < batch*cols ({batch}*{cols})",
                x_f32.len()
            )));
        }
        if need == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let s = &mut *scratch;
        if s.x_f16.len() < need {
            s.x_f16.resize(need, 0);
        }
        let x_f16 = &mut s.x_f16[..need];
        if need >= 32_768 {
            x_f16
                .par_iter_mut()
                .zip(x_f32[..need].par_iter())
                .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
        } else {
            for (d, &v) in x_f16.iter_mut().zip(&x_f32[..need]) {
                *d = f32_to_f16_bits(v);
            }
        }

        if batch <= 256 && can_run_direct(cols, rows) {
            return self.run_single_bucket_f16_with(
                x_f16,
                w_kn_f16,
                batch,
                cols,
                rows,
                &mut s.x_padded,
                |y_slice| y_slice.par_iter().map(|&b| f16_bits_to_f32(b)).collect(),
            );
        }
        let y_f16 = self.execute_f16_inner(
            x_f16,
            w_kn_f16,
            batch,
            cols,
            rows,
            &mut s.x_padded,
            &mut s.x_tile_f16,
            &mut s.w_tile_f16,
        )?;
        Ok(y_f16.par_iter().map(|&b| f16_bits_to_f32(b)).collect())
    }

    fn gemm_dual_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if batch <= 256 && can_run_direct(cols, rows) {
            let need = batch * cols;
            if x_f32.len() < need || w0_kn_f16.len() < cols * rows || w1_kn_f16.len() < cols * rows
            {
                return Err(NpuError::ShapeMismatch(
                    "dual Intel NPU GEMM buffer too small".into(),
                ));
            }
            if need == 0 || rows == 0 {
                return Ok((Vec::new(), Vec::new()));
            }
            let mut scratch = self
                .scratch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let s = &mut *scratch;
            if s.x_f16.len() < need {
                s.x_f16.resize(need, 0);
            }
            let x_f16 = &mut s.x_f16[..need];
            if need >= 32_768 {
                x_f16
                    .par_iter_mut()
                    .zip(x_f32[..need].par_iter())
                    .for_each(|(d, &v)| *d = f32_to_f16_bits(v));
            } else {
                for (d, &v) in x_f16.iter_mut().zip(&x_f32[..need]) {
                    *d = f32_to_f16_bits(v);
                }
            }
            return self.run_dual_bucket_f16_with(
                x_f16,
                w0_kn_f16,
                w1_kn_f16,
                batch,
                cols,
                rows,
                &mut s.x_padded,
                |y0_h, y1_h| {
                    let y0 = y0_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                    let y1 = y1_h.par_iter().map(|&b| f16_bits_to_f32(b)).collect();
                    (y0, y1)
                },
            );
        }
        let y0 = self.gemm_f32_with_f16_weights(x_f32, w0_kn_f16, batch, cols, rows)?;
        let y1 = self.gemm_f32_with_f16_weights(x_f32, w1_kn_f16, batch, cols, rows)?;
        Ok((y0, y1))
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
        let mut w_kn = vec![0u16; cols * rows];
        w_kn.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(c, dst_row)| {
                let blk = c / 32;
                let within = c % 32;
                let word_idx = blk * 8 + (within / 4);
                let byte_shift = (within % 4) * 8;
                for (r, dst) in dst_row.iter_mut().enumerate() {
                    let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                    let s_bits = if blk % 2 == 0 {
                        (sw & 0xFFFF) as u16
                    } else {
                        (sw >> 16) as u16
                    };
                    let d = f16_bits_to_f32(s_bits);
                    let q_word = qs_u32[r * qs_row_stride_u32 + word_idx];
                    let q = ((q_word >> byte_shift) as u8) as i8;
                    *dst = f32_to_f16_bits(d * (q as f32));
                }
            });
        self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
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
        let blocks_per_row = cols / 32;
        if scales_per_row_u32 < blocks_per_row.div_ceil(2)
            || qs_u32.len() < rows * blocks_per_row * 4
            || scales_u32.len() < rows * scales_per_row_u32
        {
            return Err(NpuError::ShapeMismatch(
                "Q4_0SoA buffer smaller than declared matrix".into(),
            ));
        }
        let mut w_kn = vec![0u16; cols * rows];
        w_kn.par_chunks_mut(rows)
            .enumerate()
            .for_each(|(c, dst_row)| {
                let blk = c / 32;
                let within = c % 32;
                let half_idx = within & 15;
                let word_idx = blk * 4 + (half_idx / 4);
                let byte_shift = (half_idx % 4) * 8;
                let hi_nibble = within >= 16;
                for (r, dst) in dst_row.iter_mut().enumerate() {
                    let sw = scales_u32[r * scales_per_row_u32 + (blk / 2)];
                    let s_bits = if blk % 2 == 0 {
                        (sw & 0xFFFF) as u16
                    } else {
                        (sw >> 16) as u16
                    };
                    let d = f16_bits_to_f32(s_bits);
                    let byte =
                        ((qs_u32[r * blocks_per_row * 4 + word_idx] >> byte_shift) & 0xFF) as u8;
                    let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                    *dst = f32_to_f16_bits(d * ((nib as i32 - 8) as f32));
                }
            });
        self.gemm_f32_with_f16_weights(x_f32, &w_kn, batch, cols, rows)
    }
}
