use crate::npu::backend::GemmExecutor;
use crate::npu::error::Result;
use dubu_core::core::DType;

use super::exec::AmdXrtGemmExecutor;

impl GemmExecutor for AmdXrtGemmExecutor {
    fn name(&self) -> &'static str {
        "amd-xrt-xdna2-bfp16"
    }

    fn supports_dtype(&self, dtype: DType) -> bool {
        matches!(dtype, DType::BF16 | DType::F16 | DType::Q8_0 | DType::Q4_0)
    }

    fn supports_f16_gemm(&self) -> bool {
        true
    }

    #[cfg(feature = "hip")]
    fn supports_gpu_buffer_gemm(&self) -> bool {
        true
    }

    #[cfg(feature = "hip")]
    fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
        AmdXrtGemmExecutor::zero_copy_profile(self)
    }

    #[cfg(feature = "hip")]
    fn try_gemm_gpu_buffers(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Option<bool> {
        match self.try_exec_hip_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
            Ok(ran) => Some(ran),
            Err(_) => Some(false),
        }
    }

    #[cfg(feature = "hip")]
    fn try_gemm_gpu_buffers_ex(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> crate::npu::backend::ZeroCopyGemmStatus {
        match self.try_exec_hip_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
            Ok(true) => crate::npu::backend::ZeroCopyGemmStatus::Executed,
            Ok(false) => crate::npu::backend::ZeroCopyGemmStatus::Unavailable,
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("outlier guard") || msg.contains("bfp16ebs8") {
                    crate::npu::backend::ZeroCopyGemmStatus::NumericalDecline
                } else {
                    crate::npu::backend::ZeroCopyGemmStatus::Unavailable
                }
            }
        }
    }

    fn gemm_f16(
        &self,
        x_f16: &[u16],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<u16>> {
        let x_f32: Vec<f32> = x_f16
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect();
        let y_f32 = self.exec_f32_kn_f16(&x_f32, w_kn_f16, batch, cols, rows)?;
        Ok(y_f32
            .into_iter()
            .map(|v| half::f16::from_f32(v).to_bits())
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
        self.exec_f32_kn_f16(x_f32, w_kn_f16, batch, cols, rows)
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
        let blocks = cols / 32;
        let mut w_kn_f16 = vec![0u16; cols * rows];
        for r in 0..rows {
            for b in 0..blocks {
                let s_word = scales_u32[r * scales_per_row_u32 + b / 2];
                let scale_bits = if b % 2 == 0 {
                    (s_word & 0xFFFF) as u16
                } else {
                    (s_word >> 16) as u16
                };
                let scale = half::f16::from_bits(scale_bits).to_f32();
                let q_base = r * qs_row_stride_u32 + b * 8;
                for wi in 0..8 {
                    let w = qs_u32[q_base + wi];
                    for bi in 0..4 {
                        let q = ((w >> (bi * 8)) & 0xFF) as u8 as i8 as f32;
                        let k = b * 32 + wi * 4 + bi;
                        w_kn_f16[k * rows + r] = half::f16::from_f32(q * scale).to_bits();
                    }
                }
            }
        }
        self.exec_f32_kn_f16(x_f32, &w_kn_f16, batch, cols, rows)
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
        let blocks = cols / 32;
        let mut w_kn_f16 = vec![0u16; cols * rows];
        for r in 0..rows {
            for b in 0..blocks {
                let s_word = scales_u32[r * scales_per_row_u32 + b / 2];
                let scale_bits = if b % 2 == 0 {
                    (s_word & 0xFFFF) as u16
                } else {
                    (s_word >> 16) as u16
                };
                let scale = half::f16::from_bits(scale_bits).to_f32();
                let q_base = r * (blocks * 4) + b * 4;
                for wi in 0..4 {
                    let w = qs_u32[q_base + wi];
                    for bi in 0..4 {
                        let byte = ((w >> (bi * 8)) & 0xFF) as i32;
                        let lo = ((byte & 0x0F) - 8) as f32 * scale;
                        let hi = ((byte >> 4) - 8) as f32 * scale;
                        let k_lo = b * 32 + wi * 4 + bi;
                        let k_hi = k_lo + 16;
                        w_kn_f16[k_lo * rows + r] = half::f16::from_f32(lo).to_bits();
                        w_kn_f16[k_hi * rows + r] = half::f16::from_f32(hi).to_bits();
                    }
                }
            }
        }
        self.exec_f32_kn_f16(x_f32, &w_kn_f16, batch, cols, rows)
    }
}
