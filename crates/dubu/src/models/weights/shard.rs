use super::*;

use crate::core::{DType, ShardFile};
use crate::kernels::{Device, GpuBuffer};
use crate::models::arch::HostMoeLayout;
use crate::models::config::{ModelError, Result};
use crate::models::scratch::{HostMatrixLayout, WeightMatrix};
use half::{bf16, f16};

#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub(crate) mod linux_alloc {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const M_MMAP_THRESHOLD: core::ffi::c_int = -3;
    const M_TRIM_THRESHOLD: core::ffi::c_int = -1;
    static GUARD_DEPTH: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" {
        fn mallopt(param: core::ffi::c_int, value: core::ffi::c_int) -> core::ffi::c_int;
        fn malloc_trim(pad: usize) -> core::ffi::c_int;
    }

    pub struct LinuxLoadAllocGuard;

    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            if GUARD_DEPTH.fetch_add(1, Ordering::SeqCst) == 0 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 0x7FFF_0000);
                    let _ = mallopt(M_TRIM_THRESHOLD, -1);
                }
            }
            Self
        }
    }

    impl Drop for LinuxLoadAllocGuard {
        fn drop(&mut self) {
            if GUARD_DEPTH.fetch_sub(1, Ordering::SeqCst) == 1 {
                unsafe {
                    let _ = mallopt(M_MMAP_THRESHOLD, 128 << 10);
                    let _ = mallopt(M_TRIM_THRESHOLD, 128 << 10);
                    let _ = malloc_trim(0);
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub(crate) mod linux_alloc {
    use std::sync::atomic::{AtomicUsize, Ordering};

    static GUARD_DEPTH: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" {
        fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
    }

    pub struct LinuxLoadAllocGuard;

    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            GUARD_DEPTH.fetch_add(1, Ordering::SeqCst);
            Self
        }
    }

    impl Drop for LinuxLoadAllocGuard {
        fn drop(&mut self) {
            if GUARD_DEPTH.fetch_sub(1, Ordering::SeqCst) == 1 {
                unsafe {
                    let _ = malloc_zone_pressure_relief(core::ptr::null_mut(), 0);
                }
            }
        }
    }
}

#[cfg(not(any(all(target_os = "linux", target_env = "gnu"), target_os = "macos")))]
pub(crate) mod linux_alloc {
    pub struct LinuxLoadAllocGuard;
    impl LinuxLoadAllocGuard {
        pub fn enter() -> Self {
            Self
        }
    }
}

pub(crate) fn load_shard_vec(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<GpuBuffer> {
    let entry = shard.tensor(name)?;
    let raw = shard.plane_bytes(entry, "data")?;
    let buf = match entry.dtype {
        DType::F32 => dev.create_u32_from_bytes(raw),
        DType::BF16 => {
            let f32s: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect();
            dev.create_f32(&f32s)
        }
        DType::F16 => {
            let f32s: Vec<f32> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect();
            dev.create_f32(&f32s)
        }
        other => {
            return Err(ModelError::Unsupported(format!(
                "unsupported 1D .dubu dtype {other:?} for {name}"
            )));
        }
    };
    *bytes_out += buf.byte_len() as u64;
    Ok(buf)
}

pub(crate) fn load_shard_opt_vec(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<Option<GpuBuffer>> {
    if shard.has_tensor(name) {
        Ok(Some(load_shard_vec(dev, shard, name, bytes_out)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_shard_matrix(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<WeightMatrix> {
    let entry = shard.tensor(name)?;
    if entry.shape.len() != 2 {
        return Err(ModelError::Unsupported(format!(
            "expected 2D shape for .dubu matrix {name}, got {:?}",
            entry.shape
        )));
    }
    let rows = entry.shape[0];
    let cols = entry.shape[1];
    let padded_rows = entry.padded_rows;
    let wm = if entry.dtype == DType::Q8_0 {
        let qs_bytes = shard.plane_bytes(entry, "qs")?;
        let scales_bytes = shard.plane_bytes(entry, "scales")?;
        let (qs_row_stride_u32, scales_per_row_u32) =
            crate::core::repack::q8_0_row_strides(cols, false);
        make_q8_0_matrix_or_spilled(
            dev,
            qs_bytes,
            scales_bytes,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        )
    } else {
        let (layout, planes): (HostMatrixLayout, Vec<std::borrow::Cow<'_, [u8]>>) =
            match entry.dtype {
                DType::F32 => (
                    HostMatrixLayout::F32,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::F16 => (
                    HostMatrixLayout::F16Packed,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::BF16 => (
                    HostMatrixLayout::Bf16Packed,
                    vec![std::borrow::Cow::Borrowed(
                        shard.plane_bytes(entry, "data")?,
                    )],
                ),
                DType::DQ4 => (
                    HostMatrixLayout::UProg24,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_hi")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_lo")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ2 => (
                    HostMatrixLayout::U2I8,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ2_64 => (
                    HostMatrixLayout::U2I8_64,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ3 => (
                    HostMatrixLayout::U3Sliced,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ3X => (
                    HostMatrixLayout::USpq3Ldlq,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "outliers")?),
                    ],
                ),
                DType::DQ4R => (
                    HostMatrixLayout::URes24,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_base")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales_base")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_res")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales_res")?),
                    ],
                ),
                DType::DQ5 => (
                    HostMatrixLayout::UProg45,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b4")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ6 => (
                    HostMatrixLayout::UProg46,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b4")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                DType::DQ8 => (
                    HostMatrixLayout::U8H,
                    vec![
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "qs")?),
                        std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                    ],
                ),
                other => {
                    return Err(ModelError::Unsupported(format!(
                        "unsupported 2D .dubu dtype {other:?} for {name}"
                    )));
                }
            };
        make_dense_matrix_budgeted(dev, layout, rows, cols, padded_rows, planes)
    };
    shard.advise_dontneed_tensor(name);
    let gpu_bytes = wm.gpu_bytes();
    if dev.profile.backend_name == "metal-native" && gpu_bytes >= (64 << 20) {
        dev.memory_cleanup();
    }
    *bytes_out += gpu_bytes;
    Ok(wm)
}

pub(crate) fn load_shard_opt_matrix(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<Option<WeightMatrix>> {
    if shard.has_tensor(name) {
        Ok(Some(load_shard_matrix(dev, shard, name, bytes_out)?))
    } else {
        Ok(None)
    }
}

pub(crate) fn load_shard_packed_moe(
    dev: &Device,
    shard: &ShardFile,
    name: &str,
    bytes_out: &mut u64,
) -> Result<crate::models::arch::PackedMoeProj> {
    let entry = shard.tensor(name)?;
    if entry.shape.len() != 3 {
        return Err(ModelError::Unsupported(format!(
            "expected 3D shape [n_experts, rows, cols] for .dubu MoE {name}, got {:?}",
            entry.shape
        )));
    }
    let n_experts = entry.shape[0];
    let rows_per_expert = entry.shape[1];
    let cols = entry.shape[2];
    let padded_rows = entry.padded_rows;
    let (layout, planes): (HostMoeLayout, Vec<std::borrow::Cow<'_, [u8]>>) = match entry.dtype {
        DType::DQ4 => (
            HostMoeLayout::UProg24,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_hi")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_lo")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::Q8_0 => {
            let (qs_row_stride_u32, scales_per_row_u32) =
                crate::core::repack::q8_0_row_strides(cols, false);
            (
                HostMoeLayout::Q8_0SoA {
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
                vec![
                    std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "qs")?),
                    std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
                ],
            )
        }
        DType::DQ3 => (
            HostMoeLayout::U3Sliced,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b1")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::DQ2 => (
            HostMoeLayout::U2I8,
            vec![
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "plane_b2")?),
                std::borrow::Cow::Borrowed(shard.plane_bytes(entry, "scales")?),
            ],
        ),
        DType::F32 => (
            HostMoeLayout::F32,
            vec![std::borrow::Cow::Borrowed(
                shard.plane_bytes(entry, "data")?,
            )],
        ),
        other => {
            return Err(ModelError::Unsupported(format!(
                "unsupported 3D MoE .dubu dtype {other:?} for {name}"
            )));
        }
    };
    let bytes_before = *bytes_out;
    let moe = crate::models::arch::make_moe_proj_budgeted(
        dev,
        layout,
        n_experts,
        rows_per_expert,
        cols,
        padded_rows,
        planes,
        bytes_out,
    );
    shard.advise_dontneed_tensor(name);
    if dev.profile.backend_name == "metal-native"
        && bytes_out.saturating_sub(bytes_before) >= (64 << 20)
    {
        dev.memory_cleanup();
    }
    Ok(moe)
}
