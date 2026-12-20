use crate::dtype::{CoreError, Result};
use serde::{Deserialize, Serialize};

#[allow(unused_imports)]
use super::budget::*;
#[allow(unused_imports)]
use super::topology::*;
#[allow(unused_imports)]
use super::*;

/// Live Windows WDDM/DXGI/Vulkan memory budget and `dxgmms2` commit-limit registry state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowsWddmMemoryInfo {
    pub total_phys_bytes: u64,
    pub avail_phys_bytes: u64,
    pub dxgi_adapter_name: Option<String>,
    pub dxgi_dedicated_video_bytes: u64,
    pub dxgi_dedicated_system_bytes: u64,
    pub dxgi_shared_system_bytes: u64,
    pub dxgi_local_budget_bytes: u64,
    pub dxgi_local_usage_bytes: u64,
    pub vulkan_device_local_heap_bytes: Option<u64>,
    pub registry_commit_limit_pct: Option<u32>,
    pub registry_commit_limit_max_pct: Option<u32>,
}

impl WindowsWddmMemoryInfo {
    /// Detect live Windows WDDM memory limits via Win32 (`GlobalMemoryStatusEx`, DXGI, Vulkan, Registry).
    /// Returns `None` on non-Windows targets.
    pub fn detect() -> Option<Self> {
        #[cfg(target_os = "windows")]
        {
            windows_wddm::detect()
        }
        #[cfg(not(target_os = "windows"))]
        {
            None
        }
    }

    /// Safe GPU heap ceiling (90% of the binding driver ceiling) to avoid WDDM `vkAllocateMemory` OOM.
    pub fn effective_gpu_heap_cap_bytes(&self, backend_name: &str) -> u64 {
        let dxgi_cap = if self.dxgi_local_budget_bytes > 0 {
            self.dxgi_local_budget_bytes
        } else {
            self.dxgi_shared_system_bytes
                .saturating_add(self.dxgi_dedicated_video_bytes)
        };
        let backend_lower = backend_name.to_ascii_lowercase();
        let is_vulkan = backend_lower == "wgpu" || backend_lower.contains("vulkan");
        let raw = if is_vulkan
            && !backend_lower.contains("dx12")
            && let Some(vk) = self.vulkan_device_local_heap_bytes
            && vk > 0
        {
            if dxgi_cap > 0 { vk.min(dxgi_cap) } else { vk }
        } else {
            dxgi_cap
        };
        let effective_raw = if raw > 0 {
            raw
        } else {
            ((self.total_phys_bytes as f64) * 0.50) as u64
        };
        ((effective_raw as f64) * 0.90) as u64
    }

    /// Recommended `SystemPartitionCommitLimitPercentage` derived from `UmaMemoryBudget::for_system_uma`.
    pub fn recommended_commit_limit_pct(&self) -> u32 {
        let total = self.total_phys_bytes.max(1);
        let alloc = UmaMemoryBudget::for_system_uma(total).allocatable_bytes();
        let pct = ((alloc.saturating_mul(100)) / total) as u32;
        pct.clamp(75, 90)
    }

    /// Additional physical UMA headroom outside the WDDM GPU heap cap available via Host-RAM overflow.
    pub fn overflow_host_ram_budget_bytes(&self, backend_name: &str) -> u64 {
        UmaMemoryBudget::for_system_uma(self.total_phys_bytes)
            .allocatable_bytes()
            .saturating_sub(self.effective_gpu_heap_cap_bytes(backend_name))
    }
}

/// Write `SystemPartitionCommitLimitPercentage` and `SystemPartitionCommitLimitPercentageMax`
/// under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers\MemoryManager` (requires Administrator + reboot).
pub fn apply_wddm_commit_limit_pct(pct: u32) -> Result<()> {
    if !(50..=95).contains(&pct) {
        return Err(CoreError::CacheError(format!(
            "WDDM commit limit percentage must be in 50..=95, got {pct}"
        )));
    }
    #[cfg(target_os = "windows")]
    {
        windows_wddm::apply_commit_limit_pct(pct)
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(CoreError::CacheError(
            "WDDM registry configuration is only supported on Windows".into(),
        ))
    }
}

/// Remove `SystemPartitionCommitLimitPercentage` and `SystemPartitionCommitLimitPercentageMax` overrides.
pub fn reset_wddm_commit_limit() -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        windows_wddm::reset_commit_limit()
    }
    #[cfg(not(target_os = "windows"))]
    {
        Err(CoreError::CacheError(
            "WDDM registry configuration is only supported on Windows".into(),
        ))
    }
}
