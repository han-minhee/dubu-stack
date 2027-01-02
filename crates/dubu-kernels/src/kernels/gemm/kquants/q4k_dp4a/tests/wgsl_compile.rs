#[cfg(feature = "wgpu")]
use super::*;

#[cfg(feature = "wgpu")]
pub(super) fn compile_kernel_wgsl(
    kernel: impl cubecl::CubeKernel,
    supports_wgsl_dp4a: bool,
) -> String {
    use cubecl::wgpu::WgslCompiler;
    use cubecl::{Compiler, WgpuCompilationOptions};

    let options = WgpuCompilationOptions {
        supports_wgsl_dp4a,
        ..Default::default()
    };
    WgslCompiler
        .compile(kernel.define(), &options)
        .expect("kernel compiles")
        .to_string()
}

#[cfg(feature = "wgpu")]
pub(super) fn offline_properties() -> cubecl::prelude::DeviceProperties {
    use cubecl::ir::{
        DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize, features::Features,
    };
    use cubecl::prelude::DeviceProperties;
    use cubecl::profile::TimingMethod;

    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        max_unit_register_count: None,
        plane_size_min: 64,
        plane_size_max: 64,
        max_bindings: 32,
        max_shared_memory_size: 65536,
        max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    DeviceProperties::new(
        Features::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity {
            name: "offline".to_string(),
            fingerprint: "offline".to_string(),
            physical: None,
        },
    )
}

#[cfg(feature = "wgpu")]
fn compile_d1_wgsl(tile: Q4kPrefillTile, compact: bool) -> String {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(tile.cube_dim()),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let props = Arc::new(props);
    let target = Arc::new(TargetProperties::default());
    match tile {
        Q4kPrefillTile::T64x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T64x32 => {
            let kernel = gemm_q4k_q8_1_dp4a_64x32_kernel::GemmQ4kQ81Dp4a64x32Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T32x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_32x64_kernel::GemmQ4kQ81Dp4a32x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
        Q4kPrefillTile::T128x64 => {
            let kernel = gemm_q4k_q8_1_dp4a_128x64_kernel::GemmQ4kQ81Dp4a128x64Kernel::new(
                settings,
                props,
                target,
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                (),
                compact,
            );
            compile_kernel_wgsl(kernel, true)
        }
    }
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_dp4a_wgsl_uses_dot4_i8_packed() {
    let wgsl_64 = compile_d1_wgsl(Q4kPrefillTile::T64x64, true);
    // 4 rows x 8 tokens x (2 vec4 x 4 lanes x 2 halves) = 512 packed dots.
    assert_eq!(
        wgsl_64.matches("dot4I8Packed(").count(),
        512,
        "expected 512 native dp4a per 64x64 kernel"
    );
    assert!(
        !wgsl_64.contains("0x80u"),
        "dp4a polyfill must not be emitted"
    );
    assert!(
        !wgsl_64.contains("var<private>"),
        "transposed weight/accumulator arrays must scalarize into registers"
    );
    // Tile variants halve tokens/rows -> 256 packed dots each.
    for tile in [Q4kPrefillTile::T64x32, Q4kPrefillTile::T32x64] {
        let wgsl = compile_d1_wgsl(tile, true);
        assert_eq!(
            wgsl.matches("dot4I8Packed(").count(),
            256,
            "expected 256 packed dots for {tile:?}"
        );
        assert!(!wgsl.contains("0x80u"));
        assert!(
            !wgsl.contains("var<private>"),
            "arrays must scalarize for {tile:?}"
        );
    }
    let wgsl_128 = compile_d1_wgsl(Q4kPrefillTile::T128x64, true);
    assert_eq!(
        wgsl_128.matches("dot4I8Packed(").count(),
        512,
        "expected 512 native dp4a per 128x64 kernel"
    );
    assert!(!wgsl_128.contains("0x80u"));
    assert!(!wgsl_128.contains("var<private>"));
    // Legacy scale path compiles too and still uses native dp4a (compact switches only loader).
    let wgsl_legacy = compile_d1_wgsl(Q4kPrefillTile::T64x64, false);
    assert!(wgsl_legacy.contains("dot4I8Packed("));
    // Without native dp4a support the WGSL polyfill is emitted instead.
    let mut props = offline_properties();
    props.register_address_type(cubecl::prelude::AddressType::U32);
    for ty in [
        cubecl::ir::ElemType::Index,
        cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I32),
        cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U32),
        cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
        cubecl::ir::ElemType::Bool,
    ] {
        props.register_type_usage(ty, cubecl::ir::features::TypeUsage::all());
    }
    let settings = cubecl::ir::settings::KernelSettings::new(
        *cubecl::prelude::CubeDim::new_1d(128),
        cubecl::ir::settings::ExecutionMode::Unchecked,
        cubecl::prelude::AddressType::U32,
    );
    let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
        settings,
        std::sync::Arc::new(props),
        std::sync::Arc::new(cubecl::prelude::TargetProperties::default()),
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        cubecl::prelude::BufferCompilationArg { inplace: None },
        (),
        (),
        (),
        (),
        true,
    );
    let polyfill = compile_kernel_wgsl(kernel, false);
    assert!(!polyfill.contains("dot4I8Packed("));
}

#[cfg(feature = "wgpu")]
#[test]
fn q4k_prefill_d2_wgsl_compiles_exact_no_contraction() {
    use std::sync::Arc;

    use cubecl::ir::{
        ElemType, FloatKind, IntKind, UIntKind,
        features::TypeUsage,
        settings::{ExecutionMode, KernelSettings},
    };
    use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};
    use cubecl::wgpu::WgslCompiler;
    use cubecl::{Compiler, WgpuCompilationOptions};

    let mut props = offline_properties();
    props.register_address_type(AddressType::U32);
    for ty in [
        ElemType::Index,
        ElemType::Int(IntKind::I32),
        ElemType::UInt(UIntKind::U32),
        ElemType::Float(FloatKind::F32),
        ElemType::Bool,
    ] {
        props.register_type_usage(ty, TypeUsage::all());
    }
    let settings = KernelSettings::new(
        *CubeDim::new_1d(128),
        ExecutionMode::Unchecked,
        AddressType::U32,
    );
    let buf = || BufferCompilationArg { inplace: None };
    let kernel =
        super::super::super::q4k::gemm_64x64_q4k_f32_nib_kernel::Gemm64x64Q4kF32NibKernel::new(
            settings,
            Arc::new(props),
            Arc::new(TargetProperties::default()),
            buf(),
            buf(),
            buf(),
            buf(),
            (),
            (),
            (),
            true,
        );
    let wgsl = WgslCompiler
        .compile(
            kernel.define(),
            &WgpuCompilationOptions {
                supports_wgsl_dp4a: true,
                ..Default::default()
            },
        )
        .expect("D2 kernel compiles")
        .to_string();
    // 2 KiB nibble qwords + 1 KiB f32 scales per 64-K chunk.
    assert!(wgsl.contains("array<u32, 512>"), "expected 512-u32 sh_wq");
    assert!(
        wgsl.contains("array<vec4<f32>, 64>"),
        "expected 64-vec4 sh_wdm"
    );
    assert!(
        !wgsl.contains("var<private>"),
        "all accumulators should scalarize"
    );
}
