use crate::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};

use super::topology::*;
#[cfg(target_os = "windows")]
use super::*;

/// Tracks shared UMA physical RAM budget and enforces admission before allocating
/// model weights, paged KV blocks, and execution scratch buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// Total physical system / UMA memory in bytes.
    pub total_system_bytes: u64,
    /// Safety reserve kept free for OS / compositor / runtime.
    pub reserve_bytes: u64,
    /// Bytes backed by full multi-channel interleaved RAM (equals `total_system_bytes` on symmetric hosts).
    #[serde(default)]
    pub fast_interleaved_bytes: u64,
    /// True when populated memory channels are asymmetrical (e.g. Flex Mode 8 GiB + 48 GiB).
    #[serde(default)]
    pub is_asymmetrical: bool,
    pub weights_bytes: u64,
    /// Host-resident UMA weight tables (e.g. Gemma 4 / Qwen 4 per-layer embeddings or bounded DRAM cache).
    #[serde(default)]
    pub host_weights_bytes: u64,
    /// Weights kept offloaded on SSD (excluded from physical RAM admission budget).
    #[serde(default)]
    pub ssd_offload_bytes: u64,
    /// Model weights assigned to NPU execution (counts against physical UMA RAM).
    #[serde(default)]
    pub npu_weights_bytes: u64,
    /// Scratch and KV buffers reserved for NPU execution (counts against physical UMA RAM).
    #[serde(default)]
    pub npu_scratch_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

impl MemoryBudget {
    /// Construct a budget reserving `reserve_fraction` (typically 0.10 = 10%, matching `dubu-llm`).
    pub fn new(total_system_bytes: u64, reserve_fraction: f64) -> Self {
        let safe_fraction = if reserve_fraction.is_finite() {
            reserve_fraction
        } else {
            0.15
        };
        let clamped = safe_fraction.clamp(0.05, 0.50);
        let reserve_bytes = ((total_system_bytes as f64) * clamped) as u64;
        Self {
            total_system_bytes,
            reserve_bytes,
            fast_interleaved_bytes: total_system_bytes,
            is_asymmetrical: false,
            weights_bytes: 0,
            host_weights_bytes: 0,
            ssd_offload_bytes: 0,
            npu_weights_bytes: 0,
            npu_scratch_bytes: 0,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
        }
    }

    /// Construct a single-device UMA budget tuned for the host's physical memory tier.
    ///
    /// Covers compact 16–24 GiB systems up through 64 GiB / 128 GiB / 192 GiB / 512 GiB
    /// workstations (e.g. Gorgon Halo, Strix Halo, Apple M3/M5 Ultra) without over-reserving RAM.
    pub fn for_system(total_system_bytes: u64) -> Self {
        Self::for_platform(total_system_bytes, cfg!(target_os = "macos"))
    }

    // WDDM snapshots always describe Windows, even when inspected on a Mac.
    pub(super) fn for_platform(total_system_bytes: u64, is_macos: bool) -> Self {
        const GIB: u64 = 1024 * 1024 * 1024;
        let reserve_bytes = if total_system_bytes <= 24 * GIB {
            let frac = ((total_system_bytes as f64) * 0.15) as u64;
            let floor = (7 * GIB) / 2; // 3.5 GiB
            frac.max(floor).min(total_system_bytes / 2)
        } else if total_system_bytes < 64 * GIB {
            if is_macos {
                let frac = ((total_system_bytes as f64) * 0.15) as u64;
                frac.clamp(4 * GIB, 6 * GIB)
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).max(4 * GIB)
            }
        } else if total_system_bytes < 96 * GIB {
            // 64 GiB tier (e.g. 64 GiB Gorgon Halo, M4/M5 Pro): reserve up to 8 GiB.
            if is_macos {
                8 * GIB
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).min(8 * GIB)
            }
        } else if total_system_bytes < 160 * GIB {
            // 96–128 GiB tier (Strix/Gorgon Halo 128 GiB, M4/M5 Max, NVIDIA GB10).
            if is_macos {
                12 * GIB
            } else {
                (((total_system_bytes as f64) * 0.10) as u64).min(10 * GIB)
            }
        } else {
            // >= 160 GiB tier (192 GiB Gorgon Halo, 192–512 GiB M3/M5 Ultra).
            if is_macos { 16 * GIB } else { 12 * GIB }
        };
        Self {
            total_system_bytes,
            reserve_bytes,
            fast_interleaved_bytes: total_system_bytes,
            is_asymmetrical: false,
            weights_bytes: 0,
            host_weights_bytes: 0,
            ssd_offload_bytes: 0,
            npu_weights_bytes: 0,
            npu_scratch_bytes: 0,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
        }
    }

    /// Construct a UMA budget calibrated to detected multi-channel / Flex Mode topology.
    pub fn for_topology(topo: &MemoryTopology) -> Self {
        let mut budget = Self::for_system(topo.total_reported_bytes);
        budget.fast_interleaved_bytes = topo.fast_interleaved_bytes;
        budget.is_asymmetrical = topo.is_asymmetrical;
        budget
    }

    /// Remaining allocatable headroom inside the full-bandwidth interleaved zone.
    pub fn fast_zone_headroom_bytes(&self) -> u64 {
        let fast = if self.fast_interleaved_bytes > 0 {
            self.fast_interleaved_bytes
        } else {
            self.total_system_bytes
        };
        let fast_usable = fast.saturating_sub(self.reserve_bytes.min(fast / 2));
        fast_usable.saturating_sub(self.allocated_bytes())
    }

    /// Query host physical RAM using OS APIs when available, falling back to 16 GiB.
    pub fn detect_system_ram() -> u64 {
        #[cfg(target_os = "macos")]
        {
            unsafe extern "C" {
                fn sysctlbyname(
                    name: *const core::ffi::c_char,
                    oldp: *mut core::ffi::c_void,
                    oldlenp: *mut usize,
                    newp: *const core::ffi::c_void,
                    newlen: usize,
                ) -> core::ffi::c_int;
            }
            let mut memsize: u64 = 0;
            let mut size = std::mem::size_of::<u64>();
            // SAFETY: `c"hw.memsize"` is NUL-terminated and `memsize` is a writable `u64`.
            if unsafe {
                sysctlbyname(
                    c"hw.memsize".as_ptr(),
                    (&raw mut memsize).cast(),
                    &raw mut size,
                    core::ptr::null(),
                    0,
                )
            } == 0
                && size == std::mem::size_of::<u64>()
                && memsize > 0
            {
                return memsize;
            }
        }
        #[cfg(target_os = "windows")]
        {
            #[repr(C)]
            #[allow(non_snake_case)]
            struct MemoryStatusEx {
                dwLength: u32,
                dwMemoryLoad: u32,
                ullTotalPhys: u64,
                ullAvailPhys: u64,
                ullTotalPageFile: u64,
                ullAvailPageFile: u64,
                ullTotalVirtual: u64,
                ullAvailVirtual: u64,
                ullAvailExtendedVirtual: u64,
            }
            unsafe extern "system" {
                fn GlobalMemoryStatusEx(lpBuffer: *mut MemoryStatusEx) -> i32;
            }
            let mut status = MemoryStatusEx {
                dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
                dwMemoryLoad: 0,
                ullTotalPhys: 0,
                ullAvailPhys: 0,
                ullTotalPageFile: 0,
                ullAvailPageFile: 0,
                ullTotalVirtual: 0,
                ullAvailVirtual: 0,
                ullAvailExtendedVirtual: 0,
            };
            // SAFETY: `status` is properly initialized with exact `dwLength`.
            if unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullTotalPhys > 0 {
                return status.ullTotalPhys;
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return kb * 1024;
                }
            }
        }
        // Portable fallback when procfs is absent; callers can override via CLI/config.
        16 * 1024 * 1024 * 1024
    }

    /// Query currently available (free/reclaimable) physical RAM when supported by the OS.
    pub fn detect_available_system_ram() -> Option<u64> {
        #[cfg(target_os = "windows")]
        {
            if let Some((_total, avail)) = windows_wddm::query_global_memory_status() {
                return Some(avail);
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemAvailable:")
                    && let Some(kb_str) = rest.split_whitespace().next()
                    && let Ok(kb) = kb_str.parse::<u64>()
                {
                    return Some(kb * 1024);
                }
            }
        }
        None
    }

    pub fn allocatable_bytes(&self) -> u64 {
        self.total_system_bytes.saturating_sub(self.reserve_bytes)
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.weights_bytes
            .saturating_add(self.host_weights_bytes)
            .saturating_add(self.npu_weights_bytes)
            .saturating_add(self.npu_scratch_bytes)
            .saturating_add(self.kv_cache_bytes)
            .saturating_add(self.scratch_bytes)
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.allocatable_bytes()
            .saturating_sub(self.allocated_bytes())
    }

    pub fn admit(&mut self, weights: u64, kv_cache: u64, scratch: u64) -> Result<()> {
        self.admit_with_host(weights, 0, kv_cache, scratch)
    }

    pub fn admit_with_host(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        self.admit_with_offload(gpu_weights, host_weights, 0, kv_cache, scratch)
    }

    pub fn admit_with_offload(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        ssd_offload: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        self.admit_with_npu(
            gpu_weights,
            host_weights,
            ssd_offload,
            0,
            0,
            kv_cache,
            scratch,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit_with_npu(
        &mut self,
        gpu_weights: u64,
        host_weights: u64,
        ssd_offload: u64,
        npu_weights: u64,
        npu_scratch: u64,
        kv_cache: u64,
        scratch: u64,
    ) -> Result<()> {
        let needed = gpu_weights
            .checked_add(host_weights)
            .and_then(|v| v.checked_add(npu_weights))
            .and_then(|v| v.checked_add(npu_scratch))
            .and_then(|v| v.checked_add(kv_cache))
            .and_then(|v| v.checked_add(scratch))
            .ok_or_else(|| {
                CoreError::OutOfUmaMemory("requested UMA memory total overflows u64".into())
            })?;
        if needed > self.allocatable_bytes() {
            return Err(CoreError::OutOfUmaMemory(format!(
                "requested {:.2} GiB (gpu_weights={:.2} GiB, host_weights={:.2} GiB, npu_weights={:.2} GiB, npu_scratch={:.2} GiB, kv={:.2} GiB, scratch={:.2} GiB; ssd_offload={:.2} GiB) exceeds UMA allocatable {:.2} GiB (total {:.2} GiB, reserve {:.2} GiB)",
                needed as f64 / (1024.0 * 1024.0 * 1024.0),
                gpu_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                host_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                npu_weights as f64 / (1024.0 * 1024.0 * 1024.0),
                npu_scratch as f64 / (1024.0 * 1024.0 * 1024.0),
                kv_cache as f64 / (1024.0 * 1024.0 * 1024.0),
                scratch as f64 / (1024.0 * 1024.0 * 1024.0),
                ssd_offload as f64 / (1024.0 * 1024.0 * 1024.0),
                self.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                self.total_system_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                self.reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )));
        }
        self.weights_bytes = gpu_weights;
        self.host_weights_bytes = host_weights;
        self.ssd_offload_bytes = ssd_offload;
        self.npu_weights_bytes = npu_weights;
        self.npu_scratch_bytes = npu_scratch;
        self.kv_cache_bytes = kv_cache;
        self.scratch_bytes = scratch;
        Ok(())
    }
}
