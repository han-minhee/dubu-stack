#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::config::ModelConfig;
#[allow(unused_imports)]
use dubu_core::DType;
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice, embedding, gemm, gemv, sampling, uma_quant_kernels};

/// Device-resident weight matrix supporting zero-copy F32/F16/BF16, Direct GGUF Q4_K,
/// UMA SoA Q4_K/Q4_0/Q8_0, and canonical UMA Row-Quad/Row-Pair quants.
pub enum WeightMatrix {
    F32 {
        buf: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    F16Packed {
        buf: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Bf16Packed {
        buf: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q4_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    },
    Q8_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    Q4KSoA {
        qs: GpuBuffer,
        scales_mins: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q5KSoA {
        qs: GpuBuffer,
        qh: GpuBuffer,
        scales_mins: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q6KSoA {
        ql: GpuBuffer,
        qh: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q6KDirect {
        raw_u32: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q4KDirect {
        raw_u32: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    UProg24 {
        plane_hi: GpuBuffer,
        plane_lo: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8_64 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Sliced {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    USpq3Ldlq {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        outliers: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    URes24 {
        plane_base: GpuBuffer,
        scales_base: GpuBuffer,
        plane_res: GpuBuffer,
        scales_res: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UProg45 {
        plane_b4: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UProg46 {
        plane_b4: GpuBuffer,
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U8H {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    RowChunked {
        chunks: Vec<WeightMatrix>,
        rows: usize,
        cols: usize,
        dtype: DType,
    },
    /// 2D matrix spilled to OS process Host RAM outside WDDM's GPU commit cap,
    /// streamed on demand into `UmaDevice`'s reusable staging slots (`0..4`).
    HostSpilled(Box<HostSpilledMatrix>),
}

/// Layout tag describing how plane byte buffers in [`HostSpilledMatrix`] map back to a GPU [`WeightMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMatrixLayout {
    F32,
    F16Packed,
    Bf16Packed,
    Q4_0SoA {
        scales_per_row_u32: usize,
    },
    Q8_0SoA {
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    Q4KSoA,
    Q5KSoA,
    Q6KSoA,
    Q6KDirect,
    Q4KDirect,
    UProg24,
    U2I8,
    U2I8_64,
    U3Sliced,
    USpq3Ldlq,
    URes24,
    UProg45,
    UProg46,
    U8H,
}

impl HostMatrixLayout {
    pub fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16Packed => DType::F16,
            Self::Bf16Packed => DType::BF16,
            Self::Q4_0SoA { .. } => DType::Q4_0,
            Self::Q8_0SoA { .. } => DType::Q8_0,
            Self::Q4KSoA | Self::Q4KDirect => DType::Q4_K,
            Self::Q5KSoA => DType::Q5_K,
            Self::Q6KSoA { .. } | Self::Q6KDirect { .. } => DType::Q6_K,
            Self::UProg24 => DType::DQ4,
            Self::U2I8 => DType::DQ2,
            Self::U2I8_64 => DType::DQ2_64,
            Self::U3Sliced => DType::DQ3,
            Self::USpq3Ldlq => DType::DQ3X,
            Self::URes24 => DType::DQ4R,
            Self::UProg45 => DType::DQ5,
            Self::UProg46 => DType::DQ6,
            Self::U8H => DType::DQ8,
        }
    }

    pub fn expects_fwht_input(self) -> bool {
        matches!(
            self,
            Self::UProg24
                | Self::U2I8
                | Self::U2I8_64
                | Self::U3Sliced
                | Self::USpq3Ldlq
                | Self::URes24
                | Self::UProg45
                | Self::UProg46
                | Self::U8H
        )
    }
}

/// Host-RAM-backed 2D matrix planes streamed into reusable GPU staging slots during forward execution.
#[derive(Debug, Clone)]
pub struct HostSpilledMatrix {
    pub layout: HostMatrixLayout,
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub planes: Vec<Vec<u8>>,
}

impl HostSpilledMatrix {
    pub fn host_bytes(&self) -> u64 {
        self.planes.iter().map(|p| p.len() as u64).sum()
    }

    /// Stage this host matrix's plane bytes into `dev` reusable staging slots (`0..planes.len()`).
    pub fn materialize_staged(&self, dev: &UmaDevice) -> WeightMatrix {
        let mut bufs: Vec<GpuBuffer> = self
            .planes
            .iter()
            .enumerate()
            .map(|(i, p)| dev.stage_u32_bytes(i, p))
            .collect();
        let mut next = || bufs.remove(0);
        let rows = self.rows;
        let cols = self.cols;
        let padded_rows = self.padded_rows;
        match self.layout {
            HostMatrixLayout::F32 => WeightMatrix::F32 {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::F16Packed => WeightMatrix::F16Packed {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Bf16Packed => WeightMatrix::Bf16Packed {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q4_0SoA { scales_per_row_u32 } => WeightMatrix::Q4_0SoA {
                qs: next(),
                scales: next(),
                rows,
                cols,
                scales_per_row_u32,
            },
            HostMatrixLayout::Q8_0SoA {
                qs_row_stride_u32,
                scales_per_row_u32,
            } => WeightMatrix::Q8_0SoA {
                qs: next(),
                scales: next(),
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            HostMatrixLayout::Q4KSoA => WeightMatrix::Q4KSoA {
                qs: next(),
                scales_mins: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q5KSoA => WeightMatrix::Q5KSoA {
                qs: next(),
                qh: next(),
                scales_mins: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q6KSoA => WeightMatrix::Q6KSoA {
                ql: next(),
                qh: next(),
                scales: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q6KDirect => WeightMatrix::Q6KDirect {
                raw_u32: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q4KDirect => WeightMatrix::Q4KDirect {
                raw_u32: next(),
                rows,
                cols,
            },
            HostMatrixLayout::UProg24 => WeightMatrix::UProg24 {
                plane_hi: next(),
                plane_lo: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U2I8 => WeightMatrix::U2I8 {
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U2I8_64 => WeightMatrix::U2I8_64 {
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U3Sliced => WeightMatrix::U3Sliced {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::USpq3Ldlq => WeightMatrix::USpq3Ldlq {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                outliers: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::URes24 => WeightMatrix::URes24 {
                plane_base: next(),
                scales_base: next(),
                plane_res: next(),
                scales_res: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UProg45 => WeightMatrix::UProg45 {
                plane_b4: next(),
                plane_b1: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UProg46 => WeightMatrix::UProg46 {
                plane_b4: next(),
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U8H => WeightMatrix::U8H {
                qs: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
        }
    }
}

pub fn use_dp4a_gemv(dev: &UmaDevice) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("DUBU_GEMV_DP4A")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("false") | Some("no") => Some(false),
            Some("1") | Some("true") | Some("yes") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(dev.supports_native_dp4a) && dev.supports_f16
}

/// Returns whether unfused `batch == 1` `Q8_0` projections (`wo`, `ffn_down`) should run
/// explicit `quantize_f32_to_q8_1` + `dp4a` GEMV (`DUBU_GEMV_DP4A_UNFUSED=0` uses `f16s` directly).
pub fn use_dp4a_unfused_gemv(dev: &UmaDevice) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("DUBU_GEMV_DP4A_UNFUSED")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("false") | Some("no") => Some(false),
            Some("1") | Some("true") | Some("yes") => Some(true),
            _ => None,
        }
    });
    use_dp4a_gemv(dev) && ov.unwrap_or(true)
}
