use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, Result};

/// Tracks shared UMA physical RAM budget and enforces admission before allocating
/// model weights, paged KV blocks, and execution scratch buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaMemoryBudget {
    /// Total physical system / UMA memory in bytes.
    pub total_system_bytes: u64,
    /// Safety reserve kept free for OS / compositor / runtime (default: 10%).
    pub reserve_bytes: u64,
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
}

impl UmaMemoryBudget {
    /// Construct a budget reserving `reserve_fraction` (typically 0.10 = 10%, matching `dubu-llm`).
    pub fn new(total_system_bytes: u64, reserve_fraction: f64) -> Self {
        let clamped = reserve_fraction.clamp(0.05, 0.50);
        let reserve_bytes = ((total_system_bytes as f64) * clamped) as u64;
        Self {
            total_system_bytes,
            reserve_bytes,
            weights_bytes: 0,
            kv_cache_bytes: 0,
            scratch_bytes: 0,
        }
    }

    /// Query host physical RAM using OS APIs when available, falling back to 16 GiB.
    pub fn detect_system_ram() -> u64 {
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

    pub fn allocatable_bytes(&self) -> u64 {
        self.total_system_bytes.saturating_sub(self.reserve_bytes)
    }

    pub fn allocated_bytes(&self) -> u64 {
        self.weights_bytes + self.kv_cache_bytes + self.scratch_bytes
    }

    pub fn remaining_bytes(&self) -> u64 {
        self.allocatable_bytes()
            .saturating_sub(self.allocated_bytes())
    }

    pub fn admit(&mut self, weights: u64, kv_cache: u64, scratch: u64) -> Result<()> {
        let needed = weights + kv_cache + scratch;
        if needed > self.allocatable_bytes() {
            return Err(CoreError::OutOfUmaMemory(format!(
                "requested {:.2} GiB (weights={:.2} GiB, kv={:.2} GiB, scratch={:.2} GiB) exceeds UMA allocatable {:.2} GiB (total {:.2} GiB, reserve {:.2} GiB)",
                needed as f64 / (1024.0 * 1024.0 * 1024.0),
                weights as f64 / (1024.0 * 1024.0 * 1024.0),
                kv_cache as f64 / (1024.0 * 1024.0 * 1024.0),
                scratch as f64 / (1024.0 * 1024.0 * 1024.0),
                self.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                self.total_system_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                self.reserve_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            )));
        }
        self.weights_bytes = weights;
        self.kv_cache_bytes = kv_cache;
        self.scratch_bytes = scratch;
        Ok(())
    }
}
