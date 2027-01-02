use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use dubu_core::core::DType;

use super::ZeroCopyGemmStatus;
use crate::npu::error::Result;

/// Coarse-grained NPU matrix multiplication executor (`out[batch, rows] = x[batch, cols] * W[rows, cols]^T`).
///
/// Designed for compute-bound prefill GEMM offloading (`batch >= prefill_min_batch`), where
/// dispatch overhead is amortized across many tokens.
pub trait GemmExecutor: Send + Sync {
    fn name(&self) -> &'static str;

    fn supports_dtype(&self, dtype: DType) -> bool;

    fn supports_f16_gemm(&self) -> bool {
        false
    }

    /// Returns `true` when this executor implements direct GPU-buffer execution via
    /// [`Self::try_gemm_gpu_buffers`] / [`Self::try_gemm_gpu_buffers_ex`] (zero host round-trip).
    fn supports_gpu_buffer_gemm(&self) -> bool {
        false
    }

    /// Optional zero-copy GPU-buffer fast path (`out = x * W_kn^T` directly from GPU memory without
    /// host `read_f32`/`create_f32` round-trips). Returns `Some(true)` on execution, `Some(false)`
    /// on safe decline/fallback to host path, or `None` when not supported by this backend.
    #[allow(clippy::too_many_arguments)]
    fn try_gemm_gpu_buffers(
        &self,
        _dev: &dubu_kernels::kernels::Device,
        _x: &dubu_kernels::kernels::GpuBuffer,
        _out: &dubu_kernels::kernels::GpuBuffer,
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Option<bool> {
        None
    }

    /// Extended zero-copy GPU-buffer path distinguishing numerical guard declines from backend
    /// unavailability so callers can avoid wasted GPU->CPU readbacks.
    #[allow(clippy::too_many_arguments)]
    fn try_gemm_gpu_buffers_ex(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> ZeroCopyGemmStatus {
        match self.try_gemm_gpu_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
            Some(true) => ZeroCopyGemmStatus::Executed,
            Some(false) | None => ZeroCopyGemmStatus::Unavailable,
        }
    }

    /// Optional cumulative zero-copy profiling counters `(ops, pack_us, exec_us, unpack_us)`.
    fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    /// Returns `true` when this executor supports native quantized weight graphs (`W4A16` / `INT4` / `W8A8`).
    fn supports_quantized_gemm(&self, _dtype: DType) -> bool {
        false
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * dequant(W_q4)^T` using block-quantized 4-bit weights.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32_with_q4_weights(
        &self,
        _x_f32: &[f32],
        _w_q4_packed: &[u8],
        _w_scales_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
        _block_size: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "native Q4 quantized GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * dequant(W_q8)^T` using block-quantized INT8 weights.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32_with_q8_weights(
        &self,
        _x_f32: &[f32],
        _w_q8: &[i8],
        _w_scales_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
        _block_size: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "native Q8 quantized GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * W[cols, rows]` in IEEE-754 `f16` bits (`u16`).
    fn gemm_f16(
        &self,
        _x_f16: &[u16],
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Result<Vec<u16>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "f16 GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute `Y[batch, rows] = X[batch, cols] * W[cols, rows]` taking `f32` activations and
    /// `[cols, rows]` `f16` weights.
    fn gemm_f32_with_f16_weights(
        &self,
        _x_f32: &[f32],
        _w_kn_f16: &[u16],
        _batch: usize,
        _cols: usize,
        _rows: usize,
    ) -> Result<Vec<f32>> {
        Err(crate::npu::error::NpuError::UnsupportedDType(
            "f32x f16 GEMM not supported by this NPU executor".into(),
        ))
    }

    /// Execute two projections sharing input `X[batch, cols]`: `W0[cols, rows]` and `W1[cols, rows]`.
    fn gemm_dual_f32_with_f16_weights(
        &self,
        x_f32: &[f32],
        w0_kn_f16: &[u16],
        w1_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let y0 = self.gemm_f32_with_f16_weights(x_f32, w0_kn_f16, batch, cols, rows)?;
        let y1 = self.gemm_f32_with_f16_weights(x_f32, w1_kn_f16, batch, cols, rows)?;
        Ok((y0, y1))
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<Vec<f32>>;

    #[allow(clippy::too_many_arguments)]
    fn gemm_q4_0_soa(
        &self,
        qs_u32: &[u32],
        scales_u32: &[u32],
        x_f32: &[f32],
        batch: usize,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    ) -> Result<Vec<f32>>;
}

/// Source of speculative draft tokens (either an NPU-hosted draft model or lightweight host drafter).
pub trait DraftTokenSource: Send {
    fn name(&self) -> &'static str;

    fn propose(&mut self, history: &[u32], max_k: usize) -> Result<Vec<u32>>;

    fn on_accepted(&mut self, _accepted: &[u32]) {}

    fn prefetch(&mut self, _predicted_history: &[u32], _max_k: usize) {}

    fn reset(&mut self);

    fn weights_bytes(&self) -> u64;
}

/// Bounded host-RAM LRU cache of transposed `[K, N]` FP16 weight buffers for NPU prefill
/// and WDDM-overflow execution. Freed automatically when the owning `NpuSession` drops.
pub struct HostFp16WeightCache {
    max_bytes: u64,
    used_bytes: u64,
    entries: HashMap<u64, Arc<Vec<u16>>>,
    order: VecDeque<u64>,
}

impl HostFp16WeightCache {
    pub fn new(max_bytes: u64) -> Self {
        Self {
            max_bytes,
            used_bytes: 0,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    pub fn has_room_for(&self, bytes: u64) -> bool {
        self.max_bytes > 0 && self.used_bytes.saturating_add(bytes) <= self.max_bytes
    }

    pub fn get(&mut self, key: u64) -> Option<Arc<Vec<u16>>> {
        let val = self.entries.get(&key).map(Arc::clone)?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
            self.order.push_back(key);
        }
        Some(val)
    }

    /// Pin `weights` for `key` without evicting previously pinned weights if the budget is full.
    pub fn insert_no_evict(&mut self, key: u64, weights: Arc<Vec<u16>>) -> bool {
        if self.entries.contains_key(&key) {
            return true;
        }
        let bytes = (weights.len() * 2) as u64;
        if !self.has_room_for(bytes) {
            return false;
        }
        self.used_bytes = self.used_bytes.saturating_add(bytes);
        self.entries.insert(key, weights);
        self.order.push_back(key);
        true
    }

    pub fn insert(&mut self, key: u64, weights: Arc<Vec<u16>>) {
        let bytes = (weights.len() * 2) as u64;
        if self.max_bytes == 0 || bytes > self.max_bytes {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub((prev.len() * 2) as u64);
            if let Some(pos) = self.order.iter().position(|&k| k == key) {
                self.order.remove(pos);
            }
        }
        while self.used_bytes + bytes > self.max_bytes {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if let Some(removed) = self.entries.remove(&oldest) {
                self.used_bytes = self.used_bytes.saturating_sub((removed.len() * 2) as u64);
            }
        }
        self.used_bytes += bytes;
        self.entries.insert(key, weights);
        self.order.push_back(key);
    }
}
