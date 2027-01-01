use super::*;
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
            && !matches!(profile.family, dubu_core::core::TargetFamily::AppleSilicon)
            && (is_vulkan_spirv || matches!(backend_label, "rocm-hip" | "cuda"));
        profile.name = identity_name;
        profile.supports_f16 = supports_f16;
        if unified_memory {
            let topo = dubu_core::core::MemoryTopology::detect();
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
        let apple_metal = profile.family == dubu_core::core::profile::TargetFamily::AppleSilicon
            && backend_label == "metal-native";
        dubu_core::core::set_q4k_adreno_family_default(
            profile.family == dubu_core::core::profile::TargetFamily::QualcommAdreno || apple_metal,
        );
        dubu_core::core::set_q6k_compact_default(apple_metal);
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

        let default_recipe = dubu_core::core::ExecutionRecipe::universal(&profile);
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
}
