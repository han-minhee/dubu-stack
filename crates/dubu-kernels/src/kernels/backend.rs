use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

pub use cubecl::client::Graph as GpuGraph;
use cubecl::prelude::*;
use cubecl::server::Handle;
use dubu_core::core::{DType, DeviceProfile, HardwareCalibration};
use dubu_core::hal::QueueKind;
use dubu_core::ledger::{
    AllocationKind, BudgetLedger, PhysicalAllocId, ReservationOp, ReservationReceipt,
    ReservationTxn,
};
use dubu_core::objects::FenceToken;
use dubu_core::topo::{AllocDomainId, ComputeNodeId, ResourceGraph};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernels::hal::{
    CubeclHalDevice, CubeclHalProgress, CubeclQueue, RetiredHandleQueue, TRANSFER_H2D_QUEUE,
};

mod init;
mod memory;
mod recipe_graph;

const NUM_STAGING_SLOTS: usize = 16;

struct FencedStagingSlot {
    handle: Handle,
    cap: usize,
    last_use_fence: FenceToken,
    generation: u32,
}

#[derive(Default)]
struct StagingPool {
    slots: Vec<Option<FencedStagingSlot>>,
    retired: RetiredHandleQueue<Handle>,
}

struct LedgerWeightHook {
    ledger: Arc<Mutex<BudgetLedger>>,
    domain: AllocDomainId,
    receipts: Vec<ReservationReceipt>,
}

struct GpuWeightBudgetState {
    cap_bytes: AtomicU64,
    allocated_gpu_bytes: AtomicU64,
    host_spilled_bytes: AtomicU64,
    spilled_tensor_count: AtomicU64,
    next_phys_id: AtomicU64,
    ledger_hook: Mutex<Option<LedgerWeightHook>>,
}

impl Default for GpuWeightBudgetState {
    fn default() -> Self {
        Self {
            cap_bytes: AtomicU64::new(u64::MAX),
            allocated_gpu_bytes: AtomicU64::new(0),
            host_spilled_bytes: AtomicU64::new(0),
            spilled_tensor_count: AtomicU64::new(0),
            next_phys_id: AtomicU64::new(1),
            ledger_hook: Mutex::new(None),
        }
    }
}

/// Scoped guard tracking persistent GPU weight reservations and Host-RAM overflow spills.
pub struct GpuWeightBudgetGuard {
    state: Arc<GpuWeightBudgetState>,
}

impl GpuWeightBudgetGuard {
    /// Returns `(gpu_reserved_bytes, host_spilled_bytes, spilled_tensor_count)`.
    pub fn stats(&self) -> (u64, u64, u64) {
        (
            self.state.allocated_gpu_bytes.load(Ordering::Relaxed),
            self.state.host_spilled_bytes.load(Ordering::Relaxed),
            self.state.spilled_tensor_count.load(Ordering::Relaxed),
        )
    }
}

impl Drop for GpuWeightBudgetGuard {
    fn drop(&mut self) {
        self.state.cap_bytes.store(u64::MAX, Ordering::SeqCst);
        if let Ok(mut guard) = self.state.ledger_hook.lock()
            && let Some(hook) = guard.take()
            && let Ok(mut ledger) = hook.ledger.lock()
        {
            for receipt in hook.receipts {
                ledger.release(receipt);
            }
        }
    }
}

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("no suitable CubeCL compute device available: {0}")]
    NoDevice(String),
    #[error("CubeCL server error: {0}")]
    Server(String),
    #[error("invalid kernel argument or shape: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, KernelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendPreference {
    Auto,
    Vulkan,
    Dx12,
    Metal,
    MetalNative,
    Hip,
    Cuda,
    Wgpu,
    Cpu,
}

impl BackendPreference {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "vulkan" | "vk" => Ok(Self::Vulkan),
            "dx12" | "d3d12" => Ok(Self::Dx12),
            "metal" | "msl" => Ok(Self::Metal),
            "metal-native" => Ok(Self::MetalNative),
            "hip" | "rocm" => Ok(Self::Hip),
            "cuda" | "ptx" => Ok(Self::Cuda),
            "wgpu" => Ok(Self::Wgpu),
            "cpu" => Ok(Self::Cpu),
            other => Err(KernelError::InvalidArg(format!(
                "unknown backend preference: {other}"
            ))),
        }
    }
}

/// Active CubeCL device handle + calibrated UMA profile.
#[derive(Clone)]
pub struct Device {
    pub client: Client,
    pub profile: DeviceProfile,
    pub max_alloc_bytes: u64,
    pub max_units_per_cube: u32,
    pub plane_size_min: u32,
    pub supports_f16: bool,
    pub supports_cmma_f16_f32: bool,
    pub supports_cmma8_f16_f32: bool,
    pub supports_cmma_bf16_f32: bool,
    pub supports_cmma_i8_i32: bool,
    pub supports_cmma_xmx_f16_f32: bool,
    pub supports_cmma_xmx_bf16_f32: bool,
    pub supports_cmma_xmx_i8_i32: bool,
    pub supports_metal4_tensor_ops: bool,
    pub supports_native_dp4a: bool,
    pub supports_copy_async: bool,
    pub cuda_sm_version: Option<u32>,
    pub fingerprint: String,
    pub launch_count: Arc<AtomicU64>,
    sync_handle: Handle,
    iq_tables: Arc<std::sync::OnceLock<GpuBuffer>>,
    staging_pool: Arc<Mutex<StagingPool>>,
    staging_bytes_written: Arc<AtomicU64>,
    hiprtc_scratch: Arc<Mutex<Option<(Handle, usize)>>>,
    recipe_flags: Arc<AtomicU64>,
    active_recipe: Arc<std::sync::RwLock<dubu_core::core::ExecutionRecipe>>,
    hal_progress: Arc<CubeclHalProgress>,
    weight_budget: Arc<GpuWeightBudgetState>,
}

// Device profile defaults can exceed the space left after a matrix operation reservation.
#[inline]
fn shared_memory_limit_for(
    profile_limit: usize,
    reserved_shared_memory: usize,
    shared_memory_budget: usize,
) -> usize {
    if reserved_shared_memory == 0 {
        profile_limit
    } else {
        profile_limit.min(shared_memory_budget)
    }
}

#[inline]
fn auto_prefers_cmma_i8_for(
    supports_cmma_i8_i32: bool,
    supports_cmma_f16_f32: bool,
    family: dubu_core::core::TargetFamily,
    plane_dim: u32,
) -> bool {
    supports_cmma_i8_i32
        && family != dubu_core::core::TargetFamily::NvidiaGpu
        && !(family == dubu_core::core::TargetFamily::AmdRdnaUma
            && plane_dim == 32
            && supports_cmma_f16_f32)
}

/// Whether Q4_K SoA `dp4a` kernels can target this device: Qualcomm Adreno with 64-wide
/// planes on the `wgpu` Vulkan-WGSL path (native `dot4I8Packed` -> `OpSDot`), excluding wasm.
/// Scoped to Q4_K SoA so global `supports_native_dp4a`/decode paths stay untouched.
pub fn q4k_soa_dp4a_supported(
    family: dubu_core::core::TargetFamily,
    plane_dim: u32,
    backend_label: &str,
    is_wasm: bool,
) -> bool {
    family == dubu_core::core::TargetFamily::QualcommAdreno
        && plane_dim == 64
        && backend_label.starts_with("wgpu")
        && !is_wasm
}

/// Device-resident GPU buffer handle with logical element length (`f32` or `u32` words).
#[derive(Clone, Debug)]
pub struct GpuBuffer {
    pub handle: Handle,
    pub len: usize,
    pub dtype: DType,
}

impl GpuBuffer {
    pub fn byte_len(&self) -> usize {
        self.len * 4
    }

    /// Return a sub-buffer view covering `count` 32-bit elements starting at `start_elem`.
    pub fn slice_elems(&self, start_elem: usize, count: usize) -> GpuBuffer {
        assert!(
            start_elem + count <= self.len,
            "slice_elems [{start_elem}..{}) out of bounds for len {}",
            start_elem + count,
            self.len
        );
        let mut handle = self.handle.clone();
        if start_elem > 0 {
            handle = handle.offset_start((start_elem * 4) as u64);
        }
        let tail = self.len - (start_elem + count);
        if tail > 0 {
            handle = handle.offset_end((tail * 4) as u64);
        }
        GpuBuffer {
            handle,
            len: count,
            dtype: self.dtype,
        }
    }

    pub fn as_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len) }
    }

    /// View this buffer as a slice of 64-bit `Vector<T, Const<2>>` elements.
    pub fn as_vec2_arg(&self) -> BufferArg {
        debug_assert!(
            self.len.is_multiple_of(2),
            "vec2 buffer len {} not divisible by 2",
            self.len
        );
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len / 2) }
    }

    /// View this buffer as a slice of 128-bit `Vector<T, Const<4>>` elements.
    pub fn as_vec4_arg(&self) -> BufferArg {
        debug_assert!(
            self.len.is_multiple_of(4),
            "vec4 buffer len {} not divisible by 4",
            self.len
        );
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len / 4) }
    }

    /// View a packed `u32` buffer (2x `f16` per `u32`) as `self.len * 2` native `half::f16` elements.
    pub fn as_f16_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len * 2) }
    }

    /// View a packed `u32` buffer (2x `bf16` per `u32`) as `self.len * 2` native `half::bf16` elements.
    pub fn as_bf16_arg(&self) -> BufferArg {
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len * 2) }
    }

    /// View a packed `u32` buffer (2x `f16` per `u32`, `len` even) as `self.len / 2` `Vector<half::f16, Const<4>>` elements.
    pub fn as_f16_vec4_arg(&self) -> BufferArg {
        debug_assert!(
            self.len.is_multiple_of(2),
            "f16 vec4 buffer len {} not divisible by 2",
            self.len
        );
        unsafe { BufferArg::from_raw_parts(self.handle.clone(), self.len / 2) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_memory_limit_respects_matrix_reservations() {
        assert_eq!(shared_memory_limit_for(65536, 0, 32768), 65536);
        assert_eq!(shared_memory_limit_for(65536, 4096, 28672), 28672);
        assert_eq!(shared_memory_limit_for(16384, 4096, 28672), 16384);
    }

    #[test]
    fn auto_prefers_cmma_i8_skips_amd_wave32_when_f16_wmma_available() {
        use dubu_core::core::TargetFamily::{AmdRdnaUma, IntelGpu, NvidiaGpu};
        assert!(!auto_prefers_cmma_i8_for(true, true, AmdRdnaUma, 32));
        assert!(auto_prefers_cmma_i8_for(true, true, AmdRdnaUma, 64));
        assert!(auto_prefers_cmma_i8_for(true, false, AmdRdnaUma, 32));
        assert!(auto_prefers_cmma_i8_for(true, true, IntelGpu, 32));
        assert!(!auto_prefers_cmma_i8_for(true, true, NvidiaGpu, 32));
        assert!(!auto_prefers_cmma_i8_for(true, false, NvidiaGpu, 32));
        assert!(!auto_prefers_cmma_i8_for(false, true, AmdRdnaUma, 64));
    }

    #[test]
    fn q4k_soa_dp4a_predicate_is_adreno_x2_wgpu_only() {
        use dubu_core::core::TargetFamily::{AmdRdnaUma, AppleSilicon, IntelGpu, QualcommAdreno};
        // Auto Vulkan-WGSL label `wgpu` and explicit `wgpu-vulkan` on Adreno X2 (64-wide wave).
        assert!(q4k_soa_dp4a_supported(QualcommAdreno, 64, "wgpu", false));
        assert!(q4k_soa_dp4a_supported(
            QualcommAdreno,
            64,
            "wgpu-vulkan",
            false
        ));
        // Non-Adreno families stay off even on wgpu/Wave64.
        for fam in [
            AmdRdnaUma,
            IntelGpu,
            AppleSilicon,
            dubu_core::core::TargetFamily::GenericGpu,
            dubu_core::core::TargetFamily::Cpu,
        ] {
            assert!(!q4k_soa_dp4a_supported(fam, 64, "wgpu", false), "{fam:?}");
        }
        // Adreno Wave32 and non-wgpu backends stay off.
        assert!(!q4k_soa_dp4a_supported(QualcommAdreno, 32, "wgpu", false));
        for backend in ["rocm-hip", "cuda", "metal-native", "cpu"] {
            assert!(!q4k_soa_dp4a_supported(QualcommAdreno, 64, backend, false));
        }
        // wasm never enables the native WGSL dp4a path.
        assert!(!q4k_soa_dp4a_supported(QualcommAdreno, 64, "wgpu", true));
    }

    #[test]
    fn gpu_weight_budget_guard_reserves_and_resets_on_drop() {
        let dev = Device::init(BackendPreference::Auto).expect("GPU device");
        assert!(dev.try_reserve_gpu_weight_bytes(1024));
        {
            let guard = dev.begin_weight_budget(Some(1000));
            assert!(dev.try_reserve_gpu_weight_bytes(600));
            assert!(!dev.try_reserve_gpu_weight_bytes(500));
            assert!(dev.try_reserve_gpu_weight_bytes(400));
            dev.record_host_spilled_bytes(500);
            assert_eq!(guard.stats(), (1000, 500, 1));
        }
        // Unlimited again after drop.
        assert!(dev.try_reserve_gpu_weight_bytes(10_000_000_000));
    }

    #[test]
    fn staging_pool_reuses_slots_across_dispatches_without_sync_corruption() {
        let dev = Device::init(BackendPreference::Auto).expect("GPU device");
        let rows = 4usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let gx = dev.create_f32(&x);
        let mut outs = Vec::new();
        let mut expected = Vec::new();

        // Dispatch 8 matvecs back-to-back using the SAME staging slot 0, with both smaller and larger sizes.
        for step in 0..8usize {
            let r_step = if step % 2 == 0 { rows } else { rows * 2 };
            let w: Vec<f32> = (0..r_step * cols)
                .map(|i| (((i + step * 37) as f32) * 0.017).cos())
                .collect();
            let staged_w = dev.stage_u32_bytes(0, f32::as_bytes(&w));
            let gout = dev.empty_f32(r_step);
            crate::kernels::gemv::gemv_f32(&dev, &staged_w, &gx, &gout, r_step, cols, 1);
            outs.push((gout, r_step));
            let mut exp = vec![0.0f32; r_step];
            for r in 0..r_step {
                exp[r] = w[r * cols..(r + 1) * cols]
                    .iter()
                    .zip(x.iter())
                    .map(|(a, b)| a * b)
                    .sum();
            }
            expected.push(exp);
        }

        let pool_cap_after = dev.staging_pool_bytes();
        assert!(pool_cap_after >= 1024 * 1024);
        for ((gout, r_step), exp) in outs.into_iter().zip(expected) {
            let got = dev.read_f32(&gout).unwrap();
            assert_eq!(got.len(), r_step);
            let max_err = got
                .iter()
                .zip(exp.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-3, "staging reuse mismatch: max_err={max_err}");
        }
    }
}
