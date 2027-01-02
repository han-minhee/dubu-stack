//! Apple Silicon Neural Engine (`CoreML` / `MILSpec` v7 + 64B-aligned `IOSurface`) executor
//! and Metal 4 MPP canary contract.
//!
//! - Cross-platform pure-Rust `CoreML.Specification.Model` (`specificationVersion = 7`,
//!   `MLProgram` `CoreML6` opset) FP16 `matmul` & `dual_matmul` protobuf builder (zero Python).
//! - On macOS (`target_os = "macos"`), `AppleAneCoreMlExecutor` compiles `.mlmodel` -> `.mlmodelc`
//!   in-process via `CoreML.framework`, persists compiled `.mlmodelc` artifacts under
//!   `<ArtifactCache>/coreml/`, caches byte-bounded `IOSurface`-backed execution plans with
//!   `MLPredictionOptions.outputBackings`, and implements [`crate::npu::backend::GemmExecutor`].

#[cfg(target_os = "macos")]
pub mod macos_coreml;
mod mil;
mod mpp_canary;

#[cfg(test)]
mod metal_mpp_canary_tests;
#[cfg(test)]
mod tests;

pub use mil::{build_coreml_fp16_dual_matmul_model, build_coreml_fp16_matmul_model};
pub use mpp_canary::*;

/// Standard static sequence-length buckets for CoreML / Apple Neural Engine `.mlmodelc` functions.
pub const ANE_STATIC_BUCKETS: &[usize] = &[1, 64, 128];

/// Required byte alignment per row for zero-copy `IOSurface` <-> ANE / Metal buffer sharing.
pub const IOSURFACE_ROW_ALIGN_BYTES: usize = 64;

/// Maximum 2D `IOSurface` width/height on Apple Silicon (`IOSurfaceGetPropertyMaximum` = 16384;
/// max `bytesPerRow` = 32768 = 16384 FP16 elements). Projections exceeding this bound along `K`
/// or `N` (e.g. Gemma-4-31B `inter = 21504`) are tiled evenly into `<= 16384` sub-plans.
pub const ANE_MAX_SURFACE_DIM: usize = 16384;

/// Maximum token-batch (`M`) tile dispatched per CoreML ANE plan.
///
/// Matches the Intel NPU and Qualcomm HTP caps so long prompts (`M = 490+`) chunk cleanly into
/// reusable `.mlmodelc` plans instead of sending oversized graphs that can stall `ANE_ProgramSendRequest`.
pub const ANE_MAX_M_TILE: usize = 256;

/// Split `dim` into balanced `(offset, len)` tiles each `<= max_tile`.
///
/// Using balanced splits ensures common LLM dimensions such as `21504` (`2 × 10752`) or `28672`
/// (`2 × 14336`) reuse a single compiled `.mlmodelc` plan rather than compiling two distinct shapes.
pub fn ane_tile_ranges(dim: usize, max_tile: usize) -> Vec<(usize, usize)> {
    crate::npu::backend::balanced_tile_ranges(dim, max_tile)
}

/// CoreML `ArrayFeatureType.ArrayDataType.FLOAT16`.
pub(super) const COREML_ARRAY_DTYPE_FLOAT16: u64 = 65552;
/// CoreML `MILSpec.DataType.BOOL`.
pub(super) const MIL_DTYPE_BOOL: u64 = 1;
/// CoreML `MILSpec.DataType.FLOAT16`.
pub(super) const MIL_DTYPE_FLOAT16: u64 = 10;

/// Compute the `IOSurface`-aligned row stride in bytes for `cols` elements of `elem_bytes` each.
pub fn ane_aligned_stride(cols: usize, elem_bytes: usize) -> usize {
    let raw = cols.saturating_mul(elem_bytes);
    let rem = raw % IOSURFACE_ROW_ALIGN_BYTES;
    if rem == 0 {
        raw.max(IOSURFACE_ROW_ALIGN_BYTES)
    } else {
        raw + (IOSURFACE_ROW_ALIGN_BYTES - rem)
    }
}

/// Select the smallest static CoreML ANE prefill/decode bucket `>= seq_len`.
pub fn select_ane_bucket(seq_len: usize) -> Option<usize> {
    ANE_STATIC_BUCKETS.iter().copied().find(|&b| b >= seq_len)
}

/// Surface slot indices matching `dubu_ane_surface_metal_texture` in `apple_ane_bridge.m`.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AneSurfaceSlot {
    X = 0,
    W0 = 1,
    Y0 = 2,
    W1 = 3,
    Y1 = 4,
}

/// Reusable host scratch buffers for ANE tile extraction, FP16 conversion, and dequantization.
#[cfg(any(test, target_os = "macos"))]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
#[derive(Default)]
struct AneConversionScratch {
    w0_f16: Vec<u16>,
    w1_f16: Vec<u16>,
    dequant_w_f16: Vec<u16>,
    x_f32: Vec<f32>,
    y0_f32: Vec<f32>,
    y1_f32: Vec<f32>,
}

#[cfg(any(test, target_os = "macos"))]
impl AneConversionScratch {
    fn copy_tile_into<T: Copy>(
        dst: &mut Vec<T>,
        src: &[T],
        src_cols: usize,
        r0: usize,
        r_len: usize,
        c0: usize,
        c_len: usize,
    ) {
        dst.clear();
        let needed = r_len * c_len;
        if dst.capacity() < needed {
            dst.reserve(needed);
        }
        for r in r0..r0 + r_len {
            let base = r * src_cols + c0;
            dst.extend_from_slice(&src[base..base + c_len]);
        }
    }

    fn resize_zeroed<T: Copy + Default>(dst: &mut Vec<T>, needed: usize) {
        dst.clear();
        if dst.capacity() < needed {
            dst.reserve(needed);
        }
        dst.resize(needed, T::default());
    }
}
