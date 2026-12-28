use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::core::{DType, DeviceProfile, HardwareCalibration};
use crate::hal::QueueKind;
use crate::ledger::{
    AllocationKind, BudgetLedger, PhysicalAllocId, ReservationOp, ReservationReceipt,
    ReservationTxn,
};
use crate::objects::FenceToken;
use crate::topo::{AllocDomainId, ComputeNodeId, ResourceGraph};
pub use cubecl::client::Graph as GpuGraph;
use cubecl::prelude::*;
use cubecl::server::Handle;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::kernels::hal::{
    CubeclHalDevice, CubeclHalProgress, CubeclQueue, RetiredHandleQueue, TRANSFER_H2D_QUEUE,
};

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
    active_recipe: Arc<std::sync::RwLock<crate::core::ExecutionRecipe>>,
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
    family: crate::core::TargetFamily,
    plane_dim: u32,
) -> bool {
    supports_cmma_i8_i32
        && family != crate::core::TargetFamily::NvidiaGpu
        && !(family == crate::core::TargetFamily::AmdRdnaUma
            && plane_dim == 32
            && supports_cmma_f16_f32)
}

/// Whether Q4_K SoA `dp4a` kernels can target this device: Qualcomm Adreno with 64-wide
/// planes on the `wgpu` Vulkan-WGSL path (native `dot4I8Packed` -> `OpSDot`), excluding wasm.
/// Scoped to Q4_K SoA so global `supports_native_dp4a`/decode paths stay untouched.
pub(crate) fn q4k_soa_dp4a_supported(
    family: crate::core::TargetFamily,
    plane_dim: u32,
    backend_label: &str,
    is_wasm: bool,
) -> bool {
    family == crate::core::TargetFamily::QualcommAdreno
        && plane_dim == 64
        && backend_label.starts_with("wgpu")
        && !is_wasm
}

impl Device {
    /// Whether auto-dispatched Q8_0 prefill GEMMs should prefer INT8 CMMA over FP16/BF16 WMMA.
    /// On RDNA Wave32 (HIP `gfx1151`), the `BK=32` INT8 CMMA path is ~38% slower than FP16 WMMA;
    /// Wave64 (`wgpu`/Vulkan) uses the vectorized `BK=64` `w64` INT8 CMMA kernels.
    #[inline]
    pub fn auto_prefers_cmma_i8(&self) -> bool {
        auto_prefers_cmma_i8_for(
            self.supports_cmma_i8_i32,
            self.supports_cmma_f16_f32,
            self.profile.family,
            self.profile.plane_dim,
        )
    }
    /// Initialize the best UMA compute device according to `pref`.
    pub fn init(pref: BackendPreference) -> Result<Self> {
        let (device, backend_label): (cubecl::Device, &'static str) = match pref {
            BackendPreference::Auto => Self::select_auto()?,
            BackendPreference::Vulkan => (Self::select_wgpu_vulkan()?, "wgpu-vulkan"),
            BackendPreference::Dx12 => (
                cubecl::Device::dx12(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
                    .or_else(|_| {
                        cubecl::Device::dx12(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                    })
                    .or_else(|_| cubecl::Device::dx12(cubecl::device::WgpuDeviceKind::default()))
                    .map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "wgpu-dx12",
            ),
            BackendPreference::Metal => (
                cubecl::Device::metal_msl(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
                    .or_else(|_| {
                        cubecl::Device::metal_msl(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                    })
                    .map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "wgpu-metal",
            ),
            BackendPreference::MetalNative => (
                cubecl::Device::metal(cubecl::device::MetalDevice::IntegratedGpu(0))
                    .or_else(|_| cubecl::Device::metal(cubecl::device::MetalDevice::DiscreteGpu(0)))
                    .map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "metal-native",
            ),
            BackendPreference::Hip => (
                cubecl::Device::rocm(0).map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "rocm-hip",
            ),
            BackendPreference::Cuda => (
                cubecl::Device::cuda(0).map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "cuda",
            ),
            BackendPreference::Wgpu => (
                cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
                    .or_else(|_| {
                        cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                    })
                    .map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "wgpu",
            ),
            BackendPreference::Cpu => (
                cubecl::Device::cpu().map_err(|e| KernelError::NoDevice(e.to_string()))?,
                "cpu",
            ),
        };

        let (client, props) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let c = device.client();
            let p = c.properties_shared();
            (c, p)
        }))
        .map_err(|_| {
            KernelError::NoDevice(format!(
                "backend '{backend_label}' failed to initialize on this host"
            ))
        })?;
        let identity_name = if props.identity.name.is_empty() {
            client.name().to_owned()
        } else {
            props.identity.name.clone()
        };
        let combined_id = format!("{identity_name} ({})", props.identity.fingerprint);
        let plane_size_min = props.hardware.plane_size_min.max(1);
        let plane_dim = props
            .hardware
            .plane_size_max
            .max(props.hardware.plane_size_min);
        let reserved = props.hardware.cube_mma_reserved_shared_memory;
        let max_shared = props
            .hardware
            .max_shared_memory_size
            .saturating_sub(reserved);
        let supports_cmma =
            props.hardware.num_tensor_cores.is_some() || !props.features.matmul.cmma.is_empty();
        let f16_ty = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F16);
        let bf16_ty = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::BF16);
        let f32_ty = cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32);
        let i8_ty = cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I8);
        let i32_ty = cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I32);
        let supports_f16 = props.supports_type(f16_ty);
        let has_cmma_shape = |a_ty, b_ty, cd_ty, m, n, k| {
            props.features.matmul.cmma.iter().any(|c| {
                c.a_type == a_ty
                    && c.b_type == b_ty
                    && c.cd_type == cd_ty
                    && c.m == m
                    && c.n == n
                    && c.k == k
            })
        };
        let supports_cmma_f16_f32 = has_cmma_shape(f16_ty, f16_ty, f32_ty, 16, 16, 16);
        let supports_cmma8_f16_f32 = has_cmma_shape(f16_ty, f16_ty, f32_ty, 8, 8, 8);
        let supports_cmma_bf16_f32 =
            props.supports_type(bf16_ty) && has_cmma_shape(bf16_ty, bf16_ty, f32_ty, 16, 16, 16);
        let supports_cmma_i8_i32 =
            props.supports_type(i8_ty) && has_cmma_shape(i8_ty, i8_ty, i32_ty, 16, 16, 16);
        let supports_cmma_xmx_f16_f32 = has_cmma_shape(f16_ty, f16_ty, f32_ty, 8, 16, 16);
        let supports_cmma_xmx_bf16_f32 =
            props.supports_type(bf16_ty) && has_cmma_shape(bf16_ty, bf16_ty, f32_ty, 8, 16, 16);
        let supports_cmma_xmx_i8_i32 =
            props.supports_type(i8_ty) && has_cmma_shape(i8_ty, i8_ty, i32_ty, 8, 16, 32);
        let unified_memory =
            !matches!(pref, BackendPreference::Cpu) && !matches!(device, cubecl::Device::Cpu(_));
        let mut profile = DeviceProfile::detect(
            &combined_id,
            backend_label,
            plane_dim,
            max_shared,
            supports_cmma,
            unified_memory,
        );
        let is_vulkan_spirv = backend_label == "wgpu-vulkan"
            || (backend_label == "wgpu" && props.identity.fingerprint.starts_with("spirv_"));
        let supports_native_dp4a = supports_f16
            && !matches!(profile.family, crate::core::TargetFamily::AppleSilicon)
            && (is_vulkan_spirv || matches!(backend_label, "rocm-hip" | "cuda"));
        profile.name = identity_name;
        profile.supports_f16 = supports_f16;
        if unified_memory {
            let topo = crate::core::MemoryTopology::detect();
            profile.calibrate_bandwidth_from_topology(&topo);
        }
        if !crate::kernels::tunables::hw_cache_disabled()
            && let Some(cal) = HardwareCalibration::load_cached(&props.identity.fingerprint)
        {
            profile.apply_calibration(&cal);
        }

        profile.max_shared_mem_bytes =
            shared_memory_limit_for(profile.max_shared_mem_bytes, reserved, max_shared);
        // Compact 148 B Q4_K layout defaults on for Adreno and Apple Silicon metal-native
        // (DUBU_Q4K_COMPACT=0 opts out).
        let apple_metal = profile.family == crate::core::profile::TargetFamily::AppleSilicon
            && backend_label == "metal-native";
        crate::core::set_q4k_adreno_family_default(
            profile.family == crate::core::profile::TargetFamily::QualcommAdreno || apple_metal,
        );
        crate::core::set_q6k_compact_default(apple_metal);
        let supports_metal4_tensor_ops =
            profile.is_apple_m5_plus() && backend_label == "metal-native";
        let max_alloc_bytes = props.memory.max_allocation_size();
        // A CPU unit needs a worker for every lane at a cube barrier. Run
        // strided reductions on one lane and parallelize across independent cubes.
        let max_units_per_cube = if backend_label == "cpu" {
            1
        } else {
            props.hardware.max_units_per_cube.max(256)
        };

        let default_recipe = crate::core::ExecutionRecipe::universal(&profile);
        let default_recipe_flags = default_recipe.to_flags();
        let sync_handle = client.empty(4);
        Ok(Self {
            client,
            profile,
            max_alloc_bytes,
            max_units_per_cube,
            plane_size_min,
            supports_f16,
            supports_cmma_f16_f32,
            supports_cmma8_f16_f32,
            supports_cmma_bf16_f32,
            supports_cmma_i8_i32,
            supports_cmma_xmx_f16_f32,
            supports_cmma_xmx_bf16_f32,
            supports_cmma_xmx_i8_i32,
            supports_metal4_tensor_ops,
            supports_native_dp4a,
            supports_copy_async: props.features.copy_async,
            cuda_sm_version: if backend_label == "cuda" {
                crate::kernels::cuda::parse_cuda_sm_version(&props.identity.fingerprint)
            } else {
                None
            },
            fingerprint: props.identity.fingerprint.clone(),
            launch_count: Arc::new(AtomicU64::new(0)),
            sync_handle,
            iq_tables: Arc::default(),
            staging_pool: Arc::new(Mutex::new(StagingPool {
                slots: (0..NUM_STAGING_SLOTS).map(|_| None).collect(),
                retired: RetiredHandleQueue::default(),
            })),
            staging_bytes_written: Arc::new(AtomicU64::new(0)),
            hiprtc_scratch: Arc::new(Mutex::new(None)),
            recipe_flags: Arc::new(AtomicU64::new(default_recipe_flags)),
            active_recipe: Arc::new(std::sync::RwLock::new(default_recipe)),
            hal_progress: Arc::new(CubeclHalProgress::new()),
            weight_budget: Arc::new(GpuWeightBudgetState::default()),
        })
    }

    fn select_wgpu_vulkan() -> Result<cubecl::Device> {
        cubecl::Device::vulkan(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
            .or_else(|_| cubecl::Device::vulkan(cubecl::device::WgpuDeviceKind::DiscreteGpu(0)))
            .or_else(|_| cubecl::Device::vulkan(cubecl::device::WgpuDeviceKind::default()))
            .map_err(|e| KernelError::NoDevice(e.to_string()))
    }

    #[cfg(target_os = "linux")]
    fn linux_has_gpu_or_vulkan_icd() -> bool {
        if std::env::var_os("VK_ICD_FILENAMES").is_some_and(|v| !v.is_empty())
            || std::env::var_os("VK_DRIVER_FILES").is_some_and(|v| !v.is_empty())
        {
            return true;
        }
        for dev_path in ["/dev/kfd", "/dev/nvidiactl", "/dev/dxg"] {
            if std::path::Path::new(dev_path).exists() {
                return true;
            }
        }
        if std::fs::read_dir("/dev/dri")
            .ok()
            .is_some_and(|mut d| d.next().is_some())
        {
            return true;
        }
        for icd_dir in ["/usr/share/vulkan/icd.d", "/etc/vulkan/icd.d"] {
            if std::fs::read_dir(icd_dir).ok().is_some_and(|d| {
                d.filter_map(|e| e.ok()).any(|e| {
                    e.path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
                })
            }) {
                return true;
            }
        }
        false
    }

    fn select_auto() -> Result<(cubecl::Device, &'static str)> {
        if let Ok(d) = cubecl::Device::rocm(0) {
            return Ok((d, "rocm-hip"));
        }
        if let Ok(d) = cubecl::Device::cuda(0) {
            return Ok((d, "cuda"));
        }
        if let Ok(d) = cubecl::Device::metal(cubecl::device::MetalDevice::IntegratedGpu(0))
            .or_else(|_| cubecl::Device::metal(cubecl::device::MetalDevice::DiscreteGpu(0)))
        {
            return Ok((d, "metal-native"));
        }
        #[cfg(target_os = "linux")]
        let try_wgpu = Self::linux_has_gpu_or_vulkan_icd();
        #[cfg(not(target_os = "linux"))]
        let try_wgpu = true;
        if try_wgpu {
            let prefer_igpu = crate::kernels::tunables::prefer_igpu();
            let wgpu_dev = if prefer_igpu {
                cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
                    .or_else(|_| {
                        cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                    })
                    .or_else(|_| cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::default()))
            } else {
                cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::DiscreteGpu(0))
                    .or_else(|_| {
                        cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::IntegratedGpu(0))
                    })
                    .or_else(|_| cubecl::Device::wgpu(cubecl::device::WgpuDeviceKind::default()))
            };
            if let Ok(d) = wgpu_dev {
                return Ok((d, "wgpu"));
            }
        }
        if let Ok(d) = cubecl::Device::cpu() {
            return Ok((d, "cpu"));
        }
        Err(KernelError::NoDevice(
            "no supported compute backend available on this host".into(),
        ))
    }

    /// Automatically derive compute/graph/residency policies for the active CubeCL hardware
    /// and system UMA capacity from hardware-agnostic size-based artifacts.
    pub fn compute_plan(&self, system_ram_bytes: u64) -> crate::core::ComputePlan {
        self.profile.compute_plan(
            system_ram_bytes,
            self.supports_native_dp4a,
            self.supports_cmma_f16_f32,
            self.supports_cmma8_f16_f32,
            self.supports_cmma_xmx_f16_f32,
            self.supports_metal4_tensor_ops,
            self.max_alloc_bytes,
        )
    }

    /// True only when hardware guarantees a fixed subgroup/wavefront width equal to `dim`
    /// (excluding variable-subgroup GPUs such as Intel Arc `16..32` where shaders may compile SIMD16).
    #[inline]
    pub fn has_fixed_plane_dim(&self, dim: u32) -> bool {
        self.plane_size_min == dim && self.profile.plane_dim == dim
    }

    /// True when Q4_K SoA `dp4a` prefill kernels are safe on this device (Adreno, 64-wide
    /// wave, wgpu Vulkan-WGSL, non-wasm). Deliberately separate from `supports_native_dp4a`.
    #[inline]
    pub fn supports_q4k_soa_dp4a(&self) -> bool {
        q4k_soa_dp4a_supported(
            self.profile.family,
            self.profile.plane_dim,
            self.profile.backend_name.as_str(),
            cfg!(target_family = "wasm"),
        )
    }

    /// Install the active [`crate::core::ExecutionRecipe`] and update the lock-free flag word.
    pub fn set_execution_recipe(&self, recipe: crate::core::ExecutionRecipe) {
        let flags = recipe.to_flags();
        self.recipe_flags.store(flags, Ordering::Relaxed);
        let mut guard = self
            .active_recipe
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = recipe;
    }

    /// Snapshot of the currently installed [`crate::core::ExecutionRecipe`].
    pub fn execution_recipe(&self) -> crate::core::ExecutionRecipe {
        self.active_recipe
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    #[inline]
    pub(crate) fn recipe_flags(&self) -> u64 {
        self.recipe_flags.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn recipe_gpu_graph(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_GPU_GRAPH) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_rq_wmma_policy(&self) -> crate::core::RqWmmaPolicy {
        crate::core::RqWmmaPolicy::from_u64(
            self.recipe_flags() >> crate::core::RECIPE_RQ_WMMA_SHIFT,
        )
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q8_0_i8_wmma(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q8_0_I8_WMMA) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q8_0_t1_gate_up(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q8_0_T1_GATE_UP) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_hiprtc_gemv_policy(&self) -> crate::core::HiprtcGemvPolicy {
        crate::core::HiprtcGemvPolicy::from_u64(
            self.recipe_flags() >> crate::core::RECIPE_HIPRTC_GEMV_SHIFT,
        )
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_fused_gate_up_b1(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_FUSED_GATE_UP_B1) != 0
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_coalesced_dq3x_outlier(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_COALESCED_DQ3X_OUTLIER) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_kquant_dp4a(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_KQUANT_DP4A) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_q4k_prefill_dp4a(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_Q4K_PREFILL_DP4A) != 0
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn recipe_moe_supertile_wmma(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_MOE_SUPERTILE_WMMA) != 0
    }

    #[inline]
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recipe_reusable_hiprtc_scratch(&self) -> bool {
        (self.recipe_flags() & crate::core::RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH) != 0
    }

    /// Lock-free effective periodic layer sync stride for batched prefill, preferring the active
    /// [`crate::core::ExecutionRecipe`] when set and falling back to [`DeviceProfile::periodic_batch_sync_stride`].
    #[inline]
    #[allow(dead_code)]
    pub fn effective_periodic_batch_sync_stride(&self) -> Option<usize> {
        crate::core::ExecutionRecipe::sync_stride_from_flags(self.recipe_flags())
            .or_else(|| self.profile.periodic_batch_sync_stride())
    }

    /// True when the active backend supports hardware graph capture (HIP/CUDA), the active
    /// execution recipe allows graphs, and `DUBU_DEV_NO_GPU_GRAPH` is not set.
    #[inline]
    pub fn supports_graph_capture(&self) -> bool {
        matches!(self.profile.backend_name.as_str(), "rocm-hip" | "cuda")
            && self.recipe_gpu_graph()
            && !crate::kernels::tunables::gpu_graph_disabled()
            && self
                .weight_budget
                .host_spilled_bytes
                .load(Ordering::Relaxed)
                == 0
    }

    /// Shared-memory row stride (in 2-byte `f16`/`bf16` elements) for `16x16x16` WMMA tiles.
    /// CUDA `wmma::load_matrix_sync` requires 16-byte-aligned rows (`tile_k + 8`);
    /// HIP, Vulkan, and Metal keep `tile_k + 4` to minimize LDS footprint while avoiding bank conflicts.
    #[inline]
    pub(crate) fn wmma_f16_stride(&self, tile_k: usize) -> usize {
        tile_k
            + if self.profile.backend_name == "cuda" {
                8
            } else {
                4
            }
    }

    /// Serialize hardware graph capture process-wide across threads sharing the same GPU stream.
    #[inline]
    pub(crate) fn lock_graph_capture(&self) -> std::sync::MutexGuard<'_, ()> {
        static GLOBAL_GRAPH_CAPTURE_LOCK: Mutex<()> = Mutex::new(());
        GLOBAL_GRAPH_CAPTURE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Prepare the current stream for graph capture (starts the first planning run).
    pub fn graph_prepare(&self) -> std::result::Result<(), String> {
        self.client.graph_prepare().map_err(|e| format!("{e:?}"))
    }

    /// End the current graph planning run and return whether kept buffers settled.
    pub fn graph_end_run(&self) -> std::result::Result<bool, String> {
        self.client.graph_end_run().map_err(|e| format!("{e:?}"))
    }

    /// Start the next graph planning run after an unsettled [`graph_end_run`](Self::graph_end_run).
    pub fn graph_start_run(&self) -> std::result::Result<(), String> {
        self.client.graph_start_run().map_err(|e| format!("{e:?}"))
    }

    /// Begin recording launches on the current stream into a graph.
    pub fn start_capture(&self) -> std::result::Result<(), String> {
        self.client.start_capture().map_err(|e| format!("{e:?}"))
    }

    /// Stop recording and return the instantiated replayable graph.
    pub fn stop_capture(&self) -> std::result::Result<GpuGraph, String> {
        self.client.stop_capture().map_err(|e| format!("{e:?}"))
    }

    /// Stop recording and update `existing` in place when supported (HIP `hipGraphExecUpdate`),
    /// falling back to replacing `existing` with a newly captured graph on other backends.
    pub fn stop_capture_into(&self, existing: &mut GpuGraph) -> std::result::Result<(), String> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        {
            self.client
                .stop_capture_into(existing)
                .map_err(|e| format!("{e:?}"))
        }
        #[cfg(not(all(feature = "hip", target_os = "linux")))]
        {
            *existing = self.client.stop_capture().map_err(|e| format!("{e:?}"))?;
            Ok(())
        }
    }

    /// Whether the current stream is in a graph prepare/capture window.
    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.client.is_capturing()
    }

    /// Overwrite an existing GPU buffer in place (same device pointer) on the current stream.
    /// Used to refresh inputs between [`GpuGraph::replay`] calls.
    pub fn write_f32_inplace(&self, buf: &GpuBuffer, data: &[f32]) {
        assert!(
            data.len() <= buf.len,
            "write_f32_inplace len {} exceeds buffer len {}",
            data.len(),
            buf.len
        );
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(data).to_vec()),
        );
    }

    /// Overwrite an existing GPU `u32` buffer in place (same device pointer) on the current stream.
    pub fn write_u32_inplace(&self, buf: &GpuBuffer, data: &[u32]) {
        assert!(
            data.len() <= buf.len,
            "write_u32_inplace len {} exceeds buffer len {}",
            data.len(),
            buf.len
        );
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(data).to_vec()),
        );
    }

    #[inline]
    pub fn record_launch(&self) {
        self.launch_count
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn launch_count(&self) -> u64 {
        self.launch_count.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn reset_launch_count(&self) {
        self.launch_count
            .store(0, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn create_f32(&self, data: &[f32]) -> GpuBuffer {
        let handle = self.client.create_from_slice(f32::as_bytes(data));
        GpuBuffer {
            handle,
            len: data.len(),
            dtype: DType::F32,
        }
    }

    pub(crate) fn iq_tables(&self) -> &GpuBuffer {
        self.iq_tables.get_or_init(|| {
            // Four magnitudes per IQ3 index and one signed byte per IQ4 index.
            let mut words = crate::core::quant::IQ3_GRID.to_vec();
            words.extend(crate::core::quant::IQ4_VALUES.map(|v| v as u8 as u32));
            self.create_u32(&words)
        })
    }

    pub fn create_u32(&self, data: &[u32]) -> GpuBuffer {
        let handle = self.client.create_from_slice(u32::as_bytes(data));
        GpuBuffer {
            handle,
            len: data.len(),
            dtype: DType::F32, // word buffer
        }
    }

    pub fn create_u32_from_vec_u8(&self, mut data: Vec<u8>) -> GpuBuffer {
        let pad = (4 - (data.len() % 4)) % 4;
        if pad > 0 {
            data.resize(data.len() + pad, 0);
        }
        let len = data.len() / 4;
        let handle = self
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(data));
        GpuBuffer {
            handle,
            len,
            dtype: DType::F32,
        }
    }

    pub fn with_persistent_allocations<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.client.memory_persistent_allocation((), |_| f())
    }

    pub fn create_u32_from_bytes(&self, bytes: &[u8]) -> GpuBuffer {
        let pad = (4 - (bytes.len() % 4)) % 4;
        if pad == 0 {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if bytes.len() >= (16 << 20) {
                let buf = self.empty_u32(bytes.len() / 4);
                if crate::kernels::hiprtc::try_write_bytes_from_slice(self, &buf, bytes) {
                    return buf;
                }
            }
            let handle = self.client.create_from_slice(bytes);
            GpuBuffer {
                handle,
                len: bytes.len() / 4,
                dtype: DType::F32,
            }
        } else {
            let mut buf = Vec::with_capacity(bytes.len() + pad);
            buf.extend_from_slice(bytes);
            buf.resize(bytes.len() + pad, 0);
            let handle = self.client.create_from_slice(&buf);
            GpuBuffer {
                handle,
                len: buf.len() / 4,
                dtype: DType::F32,
            }
        }
    }

    pub fn empty_f32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let handle = self.client.empty(alloc_len * size_of::<f32>());
        GpuBuffer {
            handle,
            len: alloc_len,
            dtype: DType::F32,
        }
    }

    pub fn zeros_f32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let zeros = vec![0.0f32; alloc_len];
        self.create_f32(&zeros)
    }

    pub fn empty_u32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let handle = self.client.empty(alloc_len * size_of::<u32>());
        GpuBuffer {
            handle,
            len: alloc_len,
            dtype: DType::F32,
        }
    }

    pub fn zeros_u32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let zeros = vec![0u32; alloc_len];
        self.create_u32(&zeros)
    }

    /// Write bytes in place when the caller has already synchronized the GPU queue.
    pub fn write_bytes_after_sync(&self, buf: &GpuBuffer, bytes: &[u8]) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_write_bytes_from_slice_nosync(self, buf, bytes) {
            return;
        }
        self.write_bytes(buf, bytes);
    }

    /// Write bytes in place into an existing GPU allocation (zero GPU memory allocation).
    pub fn write_bytes(&self, buf: &GpuBuffer, bytes: &[u8]) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_write_bytes_from_slice(self, buf, bytes) {
            return;
        }
        let pad = (4 - (bytes.len() % 4)) % 4;
        if pad == 0 {
            self.client.write(
                &buf.handle,
                cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
            );
        } else {
            let mut padded = Vec::with_capacity(bytes.len() + pad);
            padded.extend_from_slice(bytes);
            padded.resize(bytes.len() + pad, 0);
            self.client
                .write(&buf.handle, cubecl::bytes::Bytes::from_bytes_vec(padded));
        }
    }

    /// Write `u32` words in place into an existing GPU allocation (zero GPU memory allocation).
    pub fn write_u32(&self, buf: &GpuBuffer, data: &[u32]) {
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(data).to_vec()),
        );
    }

    pub fn read_f32(&self, buf: &GpuBuffer) -> Result<Vec<f32>> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(f32::from_bytes(&bytes)[..buf.len].to_vec())
    }

    pub fn read_u32(&self, buf: &GpuBuffer) -> Result<Vec<u32>> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(u32::from_bytes(&bytes)[..buf.len].to_vec())
    }

    pub fn read_bytes(&self, buf: &GpuBuffer) -> Result<cubecl::bytes::Bytes> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(bytes)
    }

    pub fn read_bytes_into(
        &self,
        buf: &GpuBuffer,
        n_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if n_bytes > 0 {
            if out.len() < n_bytes {
                out.resize(n_bytes, 0);
            }
            if crate::kernels::hiprtc::try_read_bytes_into_slice(self, buf, &mut out[..n_bytes]) {
                out.truncate(n_bytes);
                self.hal_progress.mark_all_completed_up_to_submitted();
                return Ok(());
            }
        }
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        let copy_len = n_bytes.min(bytes.len());
        out.clear();
        out.extend_from_slice(&bytes[..copy_len]);
        Ok(())
    }

    /// Zero-allocation read into caller-provided slice (uses direct HIP memcpy on Linux HIP).
    pub fn read_bytes_into_slice(&self, buf: &GpuBuffer, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_read_bytes_into_slice(self, buf, dst) {
            self.hal_progress.mark_all_completed_up_to_submitted();
            return Ok(());
        }
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        let copy_len = dst.len().min(bytes.len());
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        let _ = self
            .client
            .read_one(self.sync_handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(())
    }

    /// Grow-only reusable scratch buffer for sequential HIPRTC kernels on the FIFO stream.
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn hiprtc_scratch_handle(&self, bytes: usize) -> Handle {
        let aligned = bytes.max(4096).next_multiple_of(4096);
        if !self.recipe_reusable_hiprtc_scratch() {
            return self.client.empty(aligned);
        }
        let mut guard = self
            .hiprtc_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((ref handle, cap)) = *guard
            && cap >= aligned
        {
            return handle.clone();
        }
        let handle = self.client.empty(aligned);
        *guard = Some((handle.clone(), aligned));
        handle
    }

    /// Release unused pooled device and host-staging memory, and trim dirty macOS malloc pages.
    pub fn memory_cleanup(&self) {
        *self
            .hiprtc_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let _ = self.client.memory_cleanup();
        #[cfg(target_os = "macos")]
        unsafe {
            unsafe extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
            }
            let _ = malloc_zone_pressure_relief(core::ptr::null_mut(), 0);
        }
    }

    /// Shared monotonic timeline progress tracker for this device's queues.
    pub fn hal_progress(&self) -> &Arc<CubeclHalProgress> {
        &self.hal_progress
    }

    /// Construct a `dubu-hal` [`CubeclHalDevice`] bound to `node_id`.
    pub fn hal_device(&self, node_id: ComputeNodeId) -> CubeclHalDevice {
        CubeclHalDevice::new(node_id, Arc::clone(&self.hal_progress))
    }

    /// Open a command submission queue facade for `kind`.
    pub fn queue(&self, kind: QueueKind) -> CubeclQueue {
        CubeclQueue::new(self.clone(), kind, Arc::clone(&self.hal_progress))
    }

    /// Discover the host [`ResourceGraph`] and enrich it with this device's alias/VRAM topology.
    pub fn resource_graph(&self) -> ResourceGraph {
        let mut graph = crate::topo::discover_host_graph();
        let _ = self
            .profile
            .enrich_resource_graph(&mut graph, self.max_alloc_bytes);
        graph
    }

    /// Stage `bytes` into a reusable, monotonically-grown GPU staging slot (0..15).
    /// Replaced handles stay pinned in a two-phase retire queue until their last-use fence passes.
    pub fn stage_u32_bytes(&self, slot: usize, bytes: &[u8]) -> GpuBuffer {
        let padded_len = bytes.len().next_multiple_of(4).max(4);
        let write_fence = self.hal_progress.advance_submitted(TRANSFER_H2D_QUEUE);
        let mut pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        let _ = pool.retired.reclaim(self.hal_progress.as_ref());
        if slot >= pool.slots.len() {
            pool.slots.resize_with(slot + 1, || None);
        }
        let need_alloc = match &pool.slots[slot] {
            Some(entry) => entry.cap < padded_len,
            None => true,
        };
        if need_alloc {
            let mut new_cap = padded_len.next_multiple_of(1024 * 1024).max(padded_len);
            if self.max_alloc_bytes > 0 && (padded_len as u64) <= self.max_alloc_bytes {
                new_cap = new_cap.min(self.max_alloc_bytes as usize);
            }
            let handle = self.client.empty(new_cap);
            let next_gen = pool.slots[slot]
                .as_ref()
                .map_or(1, |prev| prev.generation.wrapping_add(1));
            if let Some(prev) = pool.slots[slot].replace(FencedStagingSlot {
                handle,
                cap: new_cap,
                last_use_fence: write_fence,
                generation: next_gen,
            }) {
                pool.retired.push_retired(prev.handle, prev.last_use_fence);
            }
        } else if let Some(entry) = pool.slots[slot].as_mut() {
            entry.last_use_fence = write_fence;
            entry.generation = entry.generation.wrapping_add(1);
        }
        let entry = pool.slots[slot]
            .as_ref()
            .expect("staging slot just populated");
        let handle = if entry.cap > padded_len {
            entry
                .handle
                .clone()
                .offset_end((entry.cap - padded_len) as u64)
        } else {
            entry.handle.clone()
        };
        drop(pool);

        let mut buf = Vec::with_capacity(padded_len);
        buf.extend_from_slice(bytes);
        if buf.len() < padded_len {
            buf.resize(padded_len, 0);
        }
        self.client
            .write(&handle, cubecl::bytes::Bytes::from_bytes_vec(buf));
        self.staging_bytes_written
            .fetch_add(padded_len as u64, Ordering::Relaxed);
        GpuBuffer {
            handle,
            len: padded_len / 4,
            dtype: DType::F32,
        }
    }

    /// Reclaim retired staging handles whose last-use fence has completed.
    pub fn reclaim_retired_staging(&self) -> usize {
        let mut pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.retired.reclaim(self.hal_progress.as_ref())
    }

    /// Number of replaced staging handles currently awaiting fence completion.
    pub fn retired_staging_count(&self) -> usize {
        let pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.retired.len()
    }

    /// Total bytes written through reusable staging slots.
    pub fn staging_bytes_written(&self) -> u64 {
        self.staging_bytes_written.load(Ordering::Relaxed)
    }

    /// Total GPU capacity currently held in the reusable staging pool.
    pub fn staging_pool_bytes(&self) -> u64 {
        let pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|entry| entry.cap as u64))
            .sum()
    }

    /// Begin a scoped GPU weight reservation budget (`None` = unlimited).
    pub fn begin_weight_budget(&self, cap_bytes: Option<u64>) -> GpuWeightBudgetGuard {
        self.reset_weight_budget_counters();
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock()
            && let Some(prev) = guard.take()
            && let Ok(mut ledger) = prev.ledger.lock()
        {
            for receipt in prev.receipts {
                ledger.release(receipt);
            }
        }
        self.weight_budget
            .cap_bytes
            .store(cap_bytes.unwrap_or(u64::MAX), Ordering::SeqCst);
        GpuWeightBudgetGuard {
            state: Arc::clone(&self.weight_budget),
        }
    }

    /// Begin a scoped GPU weight reservation budget backed atomically by a [`BudgetLedger`].
    pub fn begin_ledger_weight_budget(
        &self,
        ledger: Arc<Mutex<BudgetLedger>>,
        gpu_domain: AllocDomainId,
    ) -> GpuWeightBudgetGuard {
        self.reset_weight_budget_counters();
        self.weight_budget
            .cap_bytes
            .store(u64::MAX, Ordering::SeqCst);
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock() {
            if let Some(prev) = guard.take()
                && let Ok(mut prev_ledger) = prev.ledger.lock()
            {
                for receipt in prev.receipts {
                    prev_ledger.release(receipt);
                }
            }
            *guard = Some(LedgerWeightHook {
                ledger,
                domain: gpu_domain,
                receipts: Vec::new(),
            });
        }
        GpuWeightBudgetGuard {
            state: Arc::clone(&self.weight_budget),
        }
    }

    fn reset_weight_budget_counters(&self) {
        self.weight_budget
            .allocated_gpu_bytes
            .store(0, Ordering::SeqCst);
        self.weight_budget
            .host_spilled_bytes
            .store(0, Ordering::SeqCst);
        self.weight_budget
            .spilled_tensor_count
            .store(0, Ordering::SeqCst);
    }

    /// Atomically reserve `bytes` against the active GPU weight budget; returns `false` if over cap.
    pub fn try_reserve_gpu_weight_bytes(&self, bytes: u64) -> bool {
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock()
            && let Some(hook) = guard.as_mut()
        {
            let Ok(mut ledger) = hook.ledger.lock() else {
                return false;
            };
            let phys_id = PhysicalAllocId(
                self.weight_budget
                    .next_phys_id
                    .fetch_add(1, Ordering::Relaxed),
            );
            let txn = ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id,
                domain: hook.domain,
                bytes,
                kind: AllocationKind::Weight,
            });
            return match ledger.try_reserve(&txn) {
                Ok(receipt) => {
                    hook.receipts.push(receipt);
                    self.weight_budget
                        .allocated_gpu_bytes
                        .fetch_add(bytes, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        }
        let cap = self.weight_budget.cap_bytes.load(Ordering::Relaxed);
        if cap == u64::MAX {
            self.weight_budget
                .allocated_gpu_bytes
                .fetch_add(bytes, Ordering::Relaxed);
            return true;
        }
        let mut cur = self
            .weight_budget
            .allocated_gpu_bytes
            .load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(bytes) {
                Some(n) if n <= cap => n,
                _ => return false,
            };
            match self
                .weight_budget
                .allocated_gpu_bytes
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Record bytes spilled to Host RAM outside the GPU weight budget.
    pub fn record_host_spilled_bytes(&self, bytes: u64) {
        self.weight_budget
            .host_spilled_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.weight_budget
            .spilled_tensor_count
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Optimal 1D cube size bounded by hardware `max_units_per_cube`.
    pub fn cube_dim_1d(&self, desired: u32) -> u32 {
        desired
            .min(self.max_units_per_cube)
            .max(self.profile.plane_dim)
    }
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
        use crate::core::TargetFamily::{AmdRdnaUma, IntelGpu, NvidiaGpu};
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
        use crate::core::TargetFamily::{AmdRdnaUma, AppleSilicon, IntelGpu, QualcommAdreno};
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
            crate::core::TargetFamily::GenericGpu,
            crate::core::TargetFamily::Cpu,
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
