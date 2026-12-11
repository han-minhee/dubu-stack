use serde::{Deserialize, Serialize};

/// Target hardware family for UMA-specific kernel dispatch and memory layout tuning.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TargetFamily {
    /// AMD RDNA 3.5 / Strix Halo & Gorgon Halo (`gfx1151`, Radeon 8060S/8050S)
    AmdRdnaUma,
    /// Apple Silicon M-series (M1..M4/Pro/Max/Ultra)
    AppleSilicon,
    /// Qualcomm Snapdragon X / X2 Adreno X1-85 / X2-90
    QualcommAdreno,
    /// Intel Arc / Graphics unified memory GPU (Core Ultra Meteor/Lunar/Arrow/Panther Lake)
    IntelArcUma,
    /// Generic Vulkan/WGPU/CUDA/ROCm GPU fallback
    GenericGpu,
    /// CPU fallback runtime
    Cpu,
}

/// Hardware-calibrated dispatch and memory-layout profile for a UMA device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub name: String,
    pub family: TargetFamily,
    pub backend_name: String,
    /// Subgroup / wavefront / simdgroup width (typically 32 on Apple/RDNA-wave32, 64 on RDNA-wave64/Adreno).
    pub plane_dim: u32,
    /// Workgroup / threadgroup shared memory budget in bytes.
    pub max_shared_mem_bytes: usize,
    /// Peak theoretical/practical LPDDR5x / unified memory bandwidth in GB/s.
    pub estimated_bandwidth_gbs: f64,
    /// Last-level cache / MALL / SLC capacity in bytes (used to choose K-split & tiling).
    pub last_level_cache_bytes: usize,
    pub supports_f16: bool,
    pub supports_cmma: bool,
    pub unified_memory: bool,

    // --- Tuned dispatch parameters ---
    /// Crossover batch size (`<=` uses quantized GEMV; `>` uses shared-memory tiled GEMM).
    /// Calibrated from gfx1151 measurements (dense_gemv_max_batch = 8).
    pub dense_gemv_max_batch: usize,
    /// K-dimension split factor for wide matrices exceeding LLC/MALL (e.g. 2 on gfx1151/Adreno).
    pub q4k_ksplit: u32,
    /// Output rows computed per workgroup/cube in GEMV kernels.
    pub gemv_rows_per_cube: u32,
    /// KV cache row stride alignment/padding in bytes to avoid bank/channel conflicts (128B on gfx1151).
    pub kv_row_pad_bytes: usize,
    /// Prefer Q8_0 KV cache over F16 by default to double effective decode context bandwidth.
    pub prefer_q8_kv: bool,
}

impl DeviceProfile {
    /// Detect the best UMA profile from runtime adapter properties.
    pub fn detect(
        adapter_name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
        unified_memory: bool,
    ) -> Self {
        let lower = adapter_name.to_ascii_lowercase();
        if lower.contains("gfx1151")
            || lower.contains("8060s")
            || lower.contains("8050s")
            || lower.contains("strix halo")
            || lower.contains("gorgon")
            || (lower.contains("radeon") && unified_memory)
        {
            return Self::for_strix_halo(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        if lower.contains("apple")
            || lower.contains("m4")
            || lower.contains("m3")
            || lower.contains("m2")
            || lower.contains("m1")
        {
            return Self::for_apple_silicon(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        if lower.contains("adreno")
            || lower.contains("qualcomm")
            || lower.contains("x2-90")
            || lower.contains("x1-85")
        {
            return Self::for_adreno(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        if unified_memory
            && (lower.contains("intel")
                || lower.contains("arc")
                || lower.contains("iris")
                || lower.contains("spirv_32902_"))
        {
            return Self::for_intel_arc_uma(
                adapter_name,
                backend_name,
                plane_dim,
                max_shared_mem_bytes,
                supports_cmma,
            );
        }

        let effective_plane = if plane_dim == 0 { 32 } else { plane_dim };
        Self {
            name: adapter_name.to_owned(),
            family: TargetFamily::GenericGpu,
            backend_name: backend_name.to_owned(),
            plane_dim: effective_plane,
            max_shared_mem_bytes,
            estimated_bandwidth_gbs: 100.0,
            last_level_cache_bytes: 8 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
        }
    }

    /// AMD Strix Halo / Gorgon Halo (`gfx1151`, 40 CUs, 256-bit LPDDR5x-8000, 32 MiB MALL).
    pub fn for_strix_halo(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self {
            name: name.to_owned(),
            family: TargetFamily::AmdRdnaUma,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: 256.0,
            last_level_cache_bytes: 32 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 128,
            prefer_q8_kv: true,
        }
    }

    /// Apple M4 / Apple Silicon UMA (Dynamic Caching, 32-wide simdgroup, 120-546 GB/s).
    pub fn for_apple_silicon(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let bw = if lower.contains("max") {
            546.0
        } else if lower.contains("pro") {
            273.0
        } else {
            120.0 // M4 base / MacBook Air
        };
        Self {
            name: name.to_owned(),
            family: TargetFamily::AppleSilicon,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            last_level_cache_bytes: 16 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 6,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 0,
            prefer_q8_kv: true,
        }
    }

    /// Qualcomm Snapdragon X / X2 Adreno (64-wide subgroup, 134-228+ GB/s LPDDR5x, 32 KiB shared mem).
    pub fn for_adreno(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        let lower = name.to_ascii_lowercase();
        let bw = if lower.contains("x2") { 228.0 } else { 134.4 };
        Self {
            name: name.to_owned(),
            family: TargetFamily::QualcommAdreno,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 64 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: bw,
            last_level_cache_bytes: 12 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
        }
    }

    /// Intel Core Ultra Arc / Graphics UMA (Xe / Xe2 / Xe3, 16-32 variable subgroup, 48 KiB SLM).
    pub fn for_intel_arc_uma(
        name: &str,
        backend_name: &str,
        plane_dim: u32,
        max_shared_mem_bytes: usize,
        supports_cmma: bool,
    ) -> Self {
        Self {
            name: name.to_owned(),
            family: TargetFamily::IntelArcUma,
            backend_name: backend_name.to_owned(),
            plane_dim: if plane_dim == 0 { 32 } else { plane_dim },
            max_shared_mem_bytes: max_shared_mem_bytes.max(32768),
            estimated_bandwidth_gbs: 89.6,
            last_level_cache_bytes: 8 * 1024 * 1024,
            supports_f16: true,
            supports_cmma,
            unified_memory: true,
            dense_gemv_max_batch: 8,
            q4k_ksplit: 1,
            gemv_rows_per_cube: 4,
            kv_row_pad_bytes: 64,
            prefer_q8_kv: true,
        }
    }

    /// Override `estimated_bandwidth_gbs` using measured/SMBIOS multi-channel topology when available.
    pub fn calibrate_bandwidth_from_topology(&mut self, topo: &crate::memory::MemoryTopology) {
        if self.unified_memory && topo.peak_interleaved_bandwidth_gbs > 0.0 {
            self.estimated_bandwidth_gbs = topo.peak_interleaved_bandwidth_gbs;
        }
    }
}
