//! Vendor-agnostic [`AcceleratorBackend`] trait and capability descriptor for
//! device-table-free GPU||NPU||CPU power-Pareto scheduling.

use std::sync::Arc;

use dubu_core::core::{DType, NpuBackendKind, NpuCapability, NpuPowerProfile, NpuZeroCopyKind};
use serde::{Deserialize, Serialize};

use crate::npu::backend::GemmExecutor;

/// Native or hardware-accelerated element encodings exposed by an accelerator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccelNativeDType {
    F16,
    Bf16,
    Bfp16Ebs8,
    MxFp4,
    NvFp4,
    Int8,
    Int4,
    Fp8E4M3,
    Q4_0,
    Q8_0,
}

impl AccelNativeDType {
    pub const BIT_F16: u32 = 1 << 0;
    pub const BIT_BF16: u32 = 1 << 1;
    pub const BIT_BFP16_EBS8: u32 = 1 << 2;
    pub const BIT_MXFP4: u32 = 1 << 3;
    pub const BIT_NVFP4: u32 = 1 << 4;
    pub const BIT_INT8: u32 = 1 << 5;
    pub const BIT_INT4: u32 = 1 << 6;
    pub const BIT_FP8_E4M3: u32 = 1 << 7;
    pub const BIT_Q4_0: u32 = 1 << 8;
    pub const BIT_Q8_0: u32 = 1 << 9;

    pub fn from_mask(mask: u32) -> Vec<Self> {
        let mut out = Vec::new();
        for (bit, dt) in [
            (Self::BIT_F16, Self::F16),
            (Self::BIT_BF16, Self::Bf16),
            (Self::BIT_BFP16_EBS8, Self::Bfp16Ebs8),
            (Self::BIT_MXFP4, Self::MxFp4),
            (Self::BIT_NVFP4, Self::NvFp4),
            (Self::BIT_INT8, Self::Int8),
            (Self::BIT_INT4, Self::Int4),
            (Self::BIT_FP8_E4M3, Self::Fp8E4M3),
            (Self::BIT_Q4_0, Self::Q4_0),
            (Self::BIT_Q8_0, Self::Q8_0),
        ] {
            if mask & bit != 0 {
                out.push(dt);
            }
        }
        out
    }

    pub const fn bit(self) -> u32 {
        match self {
            Self::F16 => Self::BIT_F16,
            Self::Bf16 => Self::BIT_BF16,
            Self::Bfp16Ebs8 => Self::BIT_BFP16_EBS8,
            Self::MxFp4 => Self::BIT_MXFP4,
            Self::NvFp4 => Self::BIT_NVFP4,
            Self::Int8 => Self::BIT_INT8,
            Self::Int4 => Self::BIT_INT4,
            Self::Fp8E4M3 => Self::BIT_FP8_E4M3,
            Self::Q4_0 => Self::BIT_Q4_0,
            Self::Q8_0 => Self::BIT_Q8_0,
        }
    }

    pub fn to_mask(dtypes: &[Self]) -> u32 {
        dtypes.iter().fold(0u32, |acc, d| acc | d.bit())
    }

    pub fn from_core_dtype(dtype: DType) -> Option<Self> {
        match dtype {
            DType::F16 => Some(Self::F16),
            DType::BF16 => Some(Self::Bf16),
            DType::Q4_0 => Some(Self::Q4_0),
            DType::Q8_0 => Some(Self::Q8_0),
            DType::MXFP4 => Some(Self::MxFp4),
            DType::NVFP4 => Some(Self::NvFp4),
            _ => None,
        }
    }
}

/// Capability-driven hardware & scheduling descriptor for any built-in or plugin accelerator.
///
/// Replaces closed vendor switches in `plan_hetero_m_split` so arbitrary future NPUs/neural tiles
/// plug into GPU||NPU||CPU power-Pareto scheduling without modifying scheduler tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcceleratorDescriptor {
    pub backend_id: String,
    pub vendor_tag: String,
    pub arch_id: String,
    pub estimated_tops: f64,
    pub native_dtypes: Vec<AccelNativeDType>,
    /// Maximum single-dispatch static GEMM dimension (`0` = unbounded / driver-managed).
    pub max_direct_gemm_dim: usize,
    pub supports_zero_copy_dmabuf: bool,
    pub supports_usm: bool,
    /// On-die scratchpad/VTCM capacity in bytes (`0` = unknown / UMA-managed).
    pub vtcm_bytes: usize,
    /// Whether the backend supports persistent fixed-shape audio sessions (`P1_audio`).
    pub persistent_audio_session: bool,
    /// Preferred `M` token alignment for split dispatches when batch is large.
    pub recommended_align_m: usize,
    /// Preferred `M` alignment for large batches (`>= 64`).
    pub large_batch_align_m: usize,
    /// Maximum `M` rows per chunk (`0` = unbounded).
    pub max_chunk_m: usize,
    /// Baseline zero-copy dispatch overhead in microseconds.
    pub zero_copy_handoff_us: f64,
    /// Host-copy bandwidth penalty in microseconds per MiB.
    pub host_copy_us_per_mb: f64,
}

impl Default for AcceleratorDescriptor {
    fn default() -> Self {
        Self {
            backend_id: "unknown".to_owned(),
            vendor_tag: "generic".to_owned(),
            arch_id: String::new(),
            estimated_tops: 0.0,
            native_dtypes: vec![AccelNativeDType::F16],
            max_direct_gemm_dim: 0,
            supports_zero_copy_dmabuf: false,
            supports_usm: false,
            vtcm_bytes: 0,
            persistent_audio_session: false,
            recommended_align_m: 16,
            large_batch_align_m: 16,
            max_chunk_m: 0,
            zero_copy_handoff_us: 25.0,
            host_copy_us_per_mb: 40.0,
        }
    }
}

impl AcceleratorDescriptor {
    /// Derive scheduling parameters from a probed [`NpuCapability`].
    pub fn from_capability(cap: &NpuCapability) -> Self {
        let mut native_dtypes: Vec<AccelNativeDType> = cap
            .supported_dtypes
            .iter()
            .filter_map(|&d| AccelNativeDType::from_core_dtype(d))
            .collect();
        match cap.backend {
            NpuBackendKind::AmdXrt => {
                if !native_dtypes.contains(&AccelNativeDType::Bfp16Ebs8) {
                    native_dtypes.push(AccelNativeDType::Bfp16Ebs8);
                }
                Self {
                    backend_id: "amd-xrt".to_owned(),
                    vendor_tag: "amd".to_owned(),
                    arch_id: cap.arch_id.clone(),
                    estimated_tops: cap.estimated_tops,
                    native_dtypes,
                    max_direct_gemm_dim: 0,
                    supports_zero_copy_dmabuf: matches!(cap.zero_copy, NpuZeroCopyKind::DmaBufSva),
                    supports_usm: false,
                    vtcm_bytes: 0,
                    persistent_audio_session: true,
                    recommended_align_m: 16,
                    large_batch_align_m: 64,
                    max_chunk_m: 0,
                    zero_copy_handoff_us: 20.0,
                    host_copy_us_per_mb: 40.0,
                }
            }
            NpuBackendKind::AppleCoreMl => Self {
                backend_id: "apple-coreml".to_owned(),
                vendor_tag: "apple".to_owned(),
                arch_id: cap.arch_id.clone(),
                estimated_tops: cap.estimated_tops,
                native_dtypes,
                max_direct_gemm_dim: 0,
                supports_zero_copy_dmabuf: false,
                supports_usm: true,
                vtcm_bytes: 0,
                persistent_audio_session: true,
                recommended_align_m: 16,
                large_batch_align_m: 16,
                max_chunk_m: 256,
                zero_copy_handoff_us: 18.0,
                host_copy_us_per_mb: 35.0,
            },
            NpuBackendKind::IntelOpenVino => Self {
                backend_id: "intel-openvino".to_owned(),
                vendor_tag: "intel".to_owned(),
                arch_id: cap.arch_id.clone(),
                estimated_tops: cap.estimated_tops,
                native_dtypes: {
                    if !native_dtypes.contains(&AccelNativeDType::Int8) {
                        native_dtypes.push(AccelNativeDType::Int8);
                    }
                    native_dtypes
                },
                max_direct_gemm_dim: 5376,
                supports_zero_copy_dmabuf: matches!(cap.zero_copy, NpuZeroCopyKind::DmaBufSva),
                supports_usm: true,
                vtcm_bytes: 0,
                persistent_audio_session: true,
                recommended_align_m: 32,
                large_batch_align_m: 32,
                max_chunk_m: 256,
                zero_copy_handoff_us: 30.0,
                host_copy_us_per_mb: 45.0,
            },
            NpuBackendKind::QualcommQnnHtp | NpuBackendKind::WindowsMlQnn => Self {
                backend_id: "qualcomm-qnn-htp".to_owned(),
                vendor_tag: "qualcomm".to_owned(),
                arch_id: cap.arch_id.clone(),
                estimated_tops: cap.estimated_tops,
                native_dtypes: {
                    if !native_dtypes.contains(&AccelNativeDType::Int8) {
                        native_dtypes.push(AccelNativeDType::Int8);
                    }
                    if !native_dtypes.contains(&AccelNativeDType::Int4) {
                        native_dtypes.push(AccelNativeDType::Int4);
                    }
                    native_dtypes
                },
                max_direct_gemm_dim: 0,
                supports_zero_copy_dmabuf: false,
                supports_usm: false,
                vtcm_bytes: 8 * 1024 * 1024,
                persistent_audio_session: true,
                recommended_align_m: 32,
                large_batch_align_m: 32,
                max_chunk_m: 256,
                zero_copy_handoff_us: 25.0,
                host_copy_us_per_mb: 40.0,
            },
            _ => Self {
                backend_id: if cap.fingerprint.is_empty() {
                    "plugin".to_owned()
                } else {
                    cap.fingerprint.clone()
                },
                vendor_tag: format!("{:?}", cap.vendor).to_ascii_lowercase(),
                arch_id: cap.arch_id.clone(),
                estimated_tops: cap.estimated_tops,
                native_dtypes,
                supports_zero_copy_dmabuf: matches!(cap.zero_copy, NpuZeroCopyKind::DmaBufSva),
                ..Self::default()
            },
        }
    }

    /// Resolve effective `(align_m, max_chunk_m, handoff_us, handoff_us_per_mb)` for `batch`.
    #[inline]
    pub fn split_params(
        &self,
        batch: usize,
        zero_copy: bool,
        calibrated_handoff_us: f64,
    ) -> (usize, usize, f64, f64) {
        let align = if batch >= 64 {
            self.large_batch_align_m.max(1)
        } else if batch >= 32 {
            self.recommended_align_m.max(1)
        } else {
            1
        };
        let (h_us, h_mb) = if zero_copy {
            (self.zero_copy_handoff_us.max(0.0), 0.0)
        } else {
            (
                calibrated_handoff_us.max(0.0),
                self.host_copy_us_per_mb.max(0.0),
            )
        };
        (align, self.max_chunk_m, h_us, h_mb)
    }

    #[inline]
    pub fn supports_native_dtype(&self, dtype: AccelNativeDType) -> bool {
        self.native_dtypes.contains(&dtype)
    }
}

/// Unified trait implemented by both built-in NPU backends and dynamically loaded
/// `DUBU_ACCEL_ABI_V1` (+ optional extended capability descriptor) plugins.
pub trait AcceleratorBackend: Send + Sync {
    fn descriptor(&self) -> &AcceleratorDescriptor;

    fn gemm_executor(&self) -> Option<Arc<dyn GemmExecutor>>;

    fn set_power_profile(&self, _profile: NpuPowerProfile) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_core::core::NpuVendor;

    #[test]
    fn dtype_mask_round_trips_all_variants() {
        let all = vec![
            AccelNativeDType::F16,
            AccelNativeDType::Bf16,
            AccelNativeDType::Bfp16Ebs8,
            AccelNativeDType::MxFp4,
            AccelNativeDType::NvFp4,
            AccelNativeDType::Int8,
            AccelNativeDType::Int4,
            AccelNativeDType::Fp8E4M3,
            AccelNativeDType::Q4_0,
            AccelNativeDType::Q8_0,
        ];
        let mask = AccelNativeDType::to_mask(&all);
        assert_eq!(AccelNativeDType::from_mask(mask), all);
    }

    #[test]
    fn descriptor_from_capability_sets_intel_5376_and_xdna_dmabuf() {
        let intel = NpuCapability {
            available: true,
            vendor: NpuVendor::IntelNpu,
            backend: NpuBackendKind::IntelOpenVino,
            device_name: "Intel NPU 5000".into(),
            arch_id: "5000".into(),
            estimated_tops: 50.0,
            supported_dtypes: vec![DType::F16],
            supports_raw_gemm: true,
            supports_stateful_kv: false,
            zero_copy: NpuZeroCopyKind::None,
            runtime_path: None,
            unavailable_reason: None,
            fingerprint: "intel-5000".into(),
        };
        let d_intel = AcceleratorDescriptor::from_capability(&intel);
        assert_eq!(d_intel.max_direct_gemm_dim, 5376);
        assert!(d_intel.supports_usm);
        assert!(d_intel.persistent_audio_session);
        assert!(d_intel.supports_native_dtype(AccelNativeDType::Int8));

        let xdna = NpuCapability {
            vendor: NpuVendor::AmdXdna,
            backend: NpuBackendKind::AmdXrt,
            arch_id: "aie2p".into(),
            zero_copy: NpuZeroCopyKind::DmaBufSva,
            ..intel
        };
        let d_xdna = AcceleratorDescriptor::from_capability(&xdna);
        assert!(d_xdna.supports_zero_copy_dmabuf);
        assert!(d_xdna.supports_native_dtype(AccelNativeDType::Bfp16Ebs8));
        assert_eq!(d_xdna.split_params(128, true, 300.0).0, 64);
    }
}
