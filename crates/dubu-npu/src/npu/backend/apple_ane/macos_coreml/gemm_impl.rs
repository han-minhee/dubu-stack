use half::f16;
use rayon::prelude::*;

use crate::npu::backend::GemmExecutor;
use crate::npu::error::{NpuError, Result};
use dubu_core::core::DType;

use super::super::AneConversionScratch;
use super::{AppleAneCoreMlExecutor, extract_tile};

impl GemmExecutor for AppleAneCoreMlExecutor {
    fn name(&self) -> &'static str {
        "apple-ane-coreml"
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
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        if x_f16.len() < batch * cols || w_kn_f16.len() < cols * rows {
            return Err(NpuError::ShapeMismatch(format!(
                "ANE gemm_f16 buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
            )));
        }
        if batch <= super::super::ANE_MAX_M_TILE
            && cols <= super::super::ANE_MAX_SURFACE_DIM
            && rows <= super::super::ANE_MAX_SURFACE_DIM
        {
            return self.run_tile_f16(x_f16, w_kn_f16, batch, cols, rows);
        }
        let m_tiles = super::super::ane_tile_ranges(batch, super::super::ANE_MAX_M_TILE);
        let k_tiles = super::super::ane_tile_ranges(cols, super::super::ANE_MAX_SURFACE_DIM);
        let n_tiles = super::super::ane_tile_ranges(rows, super::super::ANE_MAX_SURFACE_DIM);
        if k_tiles.len() == 1 {
            let mut out = vec![0u16; batch * rows];
            for &(m0, m_len) in &m_tiles {
                let x_sub = &x_f16[m0 * cols..(m0 + m_len) * cols];
                for &(n0, n_len) in &n_tiles {
                    let w_sub = extract_tile(w_kn_f16, rows, 0, cols, n0, n_len);
                    let y_sub = self.run_tile_f16(x_sub, &w_sub, m_len, cols, n_len)?;
                    for r in 0..m_len {
                        let dst_off = (m0 + r) * rows + n0;
                        out[dst_off..dst_off + n_len]
                            .copy_from_slice(&y_sub[r * n_len..(r + 1) * n_len]);
                    }
                }
            }
            return Ok(out);
        }
        let mut acc = vec![0.0f32; batch * rows];
        for &(m0, m_len) in &m_tiles {
            for &(k0, k_len) in &k_tiles {
                let x_sub = extract_tile(x_f16, cols, m0, m_len, k0, k_len);
                for &(n0, n_len) in &n_tiles {
                    let w_sub = extract_tile(w_kn_f16, rows, k0, k_len, n0, n_len);
                    let y_sub = self.run_tile_f16(&x_sub, &w_sub, m_len, k_len, n_len)?;
                    for r in 0..m_len {
                        let dst_off = (m0 + r) * rows + n0;
                        let src_off = r * n_len;
                        for c in 0..n_len {
                            acc[dst_off + c] += f16::from_bits(y_sub[src_off + c]).to_f32();
                        }
                    }
                }
            }
        }
        Ok(acc
            .into_iter()
            .map(|v| f16::from_f32(v).to_bits())
            .collect())
    }

    fn gemm_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        if x_f32.len() < batch * cols || w_kn_f16.len() < cols * rows {
            return Err(NpuError::ShapeMismatch(format!(
                "ANE gemm_f32_with_f16_weights buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
            )));
        }
        if batch <= super::super::ANE_MAX_M_TILE
            && cols <= super::super::ANE_MAX_SURFACE_DIM
            && rows <= super::super::ANE_MAX_SURFACE_DIM
        {
            return self.run_tile_f32_f16(x_f32, w_kn_f16, batch, cols, rows);
        }
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
        let s = &mut *scratch;
        self.exec_f32_with_f16_weights_tiled(
            x_f32,
            w_kn_f16,
            batch,
            cols,
            rows,
            &mut s.x_f32,
            &mut s.w0_f16,
            &mut s.y0_f32,
        )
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
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if x_f32.len() < batch * cols
            || w0_kn_f16.len() < cols * rows
            || w1_kn_f16.len() < cols * rows
        {
            return Err(NpuError::ShapeMismatch(format!(
                "ANE dual gemm buffer too small for [{batch}x{cols}] * 2x[{cols}x{rows}]"
            )));
        }
        if batch <= super::super::ANE_MAX_M_TILE
            && cols <= super::super::ANE_MAX_SURFACE_DIM
            && rows <= super::super::ANE_MAX_SURFACE_DIM
        {
            return self.run_tile_dual_f32_f16(x_f32, w0_kn_f16, w1_kn_f16, batch, cols, rows);
        }
        let m_tiles = super::super::ane_tile_ranges(batch, super::super::ANE_MAX_M_TILE);
        let k_tiles = super::super::ane_tile_ranges(cols, super::super::ANE_MAX_SURFACE_DIM);
        let n_tiles = super::super::ane_tile_ranges(rows, super::super::ANE_MAX_SURFACE_DIM);
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
        let s = &mut *scratch;
        let mut y0 = vec![0.0f32; batch * rows];
        let mut y1 = vec![0.0f32; batch * rows];
        for &(m0, m_len) in &m_tiles {
            for &(k0, k_len) in &k_tiles {
                let x_sub: &[f32] = if k0 == 0 && k_len == cols {
                    &x_f32[m0 * cols..(m0 + m_len) * cols]
                } else {
                    AneConversionScratch::copy_tile_into(
                        &mut s.x_f32,
                        x_f32,
                        cols,
                        m0,
                        m_len,
                        k0,
                        k_len,
                    );
                    s.x_f32.as_slice()
                };
                for &(n0, n_len) in &n_tiles {
                    let (w0_sub, w1_sub): (&[u16], &[u16]) = if n0 == 0 && n_len == rows {
                        (
                            &w0_kn_f16[k0 * rows..(k0 + k_len) * rows],
                            &w1_kn_f16[k0 * rows..(k0 + k_len) * rows],
                        )
                    } else {
                        AneConversionScratch::copy_tile_into(
                            &mut s.w0_f16,
                            w0_kn_f16,
                            rows,
                            k0,
                            k_len,
                            n0,
                            n_len,
                        );
                        AneConversionScratch::copy_tile_into(
                            &mut s.w1_f16,
                            w1_kn_f16,
                            rows,
                            k0,
                            k_len,
                            n0,
                            n_len,
                        );
                        (s.w0_f16.as_slice(), s.w1_f16.as_slice())
                    };
                    AneConversionScratch::resize_zeroed(&mut s.y0_f32, m_len * n_len);
                    AneConversionScratch::resize_zeroed(&mut s.y1_f32, m_len * n_len);
                    self.run_tile_dual_f32_f16_into(
                        x_sub,
                        w0_sub,
                        w1_sub,
                        &mut s.y0_f32,
                        &mut s.y1_f32,
                        m_len,
                        k_len,
                        n_len,
                    )?;
                    for r in 0..m_len {
                        let dst_off = (m0 + r) * rows + n0;
                        let src_off = r * n_len;
                        if k0 == 0 {
                            y0[dst_off..dst_off + n_len]
                                .copy_from_slice(&s.y0_f32[src_off..src_off + n_len]);
                            y1[dst_off..dst_off + n_len]
                                .copy_from_slice(&s.y1_f32[src_off..src_off + n_len]);
                        } else {
                            for c in 0..n_len {
                                y0[dst_off + c] += s.y0_f32[src_off + c];
                                y1[dst_off + c] += s.y1_f32[src_off + c];
                            }
                        }
                    }
                }
            }
        }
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
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
        let s = &mut *scratch;
        AneConversionScratch::resize_zeroed(&mut s.dequant_w_f16, cols * rows);
        s.dequant_w_f16
            .par_chunks_mut(rows)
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
                    let d = f16::from_bits(s_bits).to_f32();
                    let q_word = qs_u32[r * qs_row_stride_u32 + word_idx];
                    let q = ((q_word >> byte_shift) as u8) as i8;
                    *dst = f16::from_f32(d * (q as f32)).to_bits();
                }
            });
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "ANE gemm_q8_0_soa buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
            )));
        }
        if batch <= super::super::ANE_MAX_M_TILE
            && cols <= super::super::ANE_MAX_SURFACE_DIM
            && rows <= super::super::ANE_MAX_SURFACE_DIM
        {
            return self.run_tile_f32_f16(x_f32, &s.dequant_w_f16, batch, cols, rows);
        }
        self.exec_f32_with_f16_weights_tiled(
            x_f32,
            &s.dequant_w_f16,
            batch,
            cols,
            rows,
            &mut s.x_f32,
            &mut s.w0_f16,
            &mut s.y0_f32,
        )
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
        let mut scratch = self
            .scratch
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("ANE scratch mutex poisoned".into()))?;
        let s = &mut *scratch;
        AneConversionScratch::resize_zeroed(&mut s.dequant_w_f16, cols * rows);
        s.dequant_w_f16
            .par_chunks_mut(rows)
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
                    let d = f16::from_bits(s_bits).to_f32();
                    let byte =
                        ((qs_u32[r * blocks_per_row * 4 + word_idx] >> byte_shift) & 0xFF) as u8;
                    let nib = if hi_nibble { byte >> 4 } else { byte & 0x0F };
                    *dst = f16::from_f32(d * ((nib as i32 - 8) as f32)).to_bits();
                }
            });
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        if x_f32.len() < batch * cols {
            return Err(NpuError::ShapeMismatch(format!(
                "ANE gemm_q4_0_soa buffer too small for [{batch}x{cols}] * [{cols}x{rows}]"
            )));
        }
        if batch <= super::super::ANE_MAX_M_TILE
            && cols <= super::super::ANE_MAX_SURFACE_DIM
            && rows <= super::super::ANE_MAX_SURFACE_DIM
        {
            return self.run_tile_f32_f16(x_f32, &s.dequant_w_f16, batch, cols, rows);
        }
        self.exec_f32_with_f16_weights_tiled(
            x_f32,
            &s.dequant_w_f16,
            batch,
            cols,
            rows,
            &mut s.x_f32,
            &mut s.w0_f16,
            &mut s.y0_f32,
        )
    }
}
