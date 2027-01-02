use crate::npu::error::{NpuError, Result};

/// AXLF magic header for AMD/Xilinx `xclbin` containers (`"xclbin2\0"`).
pub const XCLBIN_MAGIC: &[u8; 8] = b"xclbin2\0";

/// Linux `DRM_IOCTL_BASE` (`'d'`) and `DRM_COMMAND_BASE` (`0x40`) for `drivers/accel/amdxdna`.
pub const DRM_IOCTL_BASE: u8 = b'd';
pub const AMDXDNA_CREATE_HWCTX_NR: u8 = 0x40;
pub const AMDXDNA_DESTROY_HWCTX_NR: u8 = 0x41;
pub const AMDXDNA_CONFIG_HWCTX_NR: u8 = 0x42;
pub const AMDXDNA_CREATE_BO_NR: u8 = 0x43;
pub const AMDXDNA_GET_BO_INFO_NR: u8 = 0x44;
pub const AMDXDNA_SYNC_BO_NR: u8 = 0x45;
pub const AMDXDNA_EXEC_CMD_NR: u8 = 0x46;
pub const AMDXDNA_GET_INFO_NR: u8 = 0x47;
pub const AMDXDNA_SET_STATE_NR: u8 = 0x48;
pub const AMDXDNA_WAIT_CMD_NR: u8 = 0x49;
pub const AMDXDNA_GET_ARRAY_NR: u8 = 0x4A;

pub const AMDXDNA_BO_SHARE: u32 = 1;
pub const AMDXDNA_BO_DEV_HEAP: u32 = 2;
pub const AMDXDNA_BO_DEV: u32 = 3;
pub const AMDXDNA_BO_CMD: u32 = 4;

pub const AMDXDNA_SYNC_TO_DEVICE: u32 = 0;
pub const AMDXDNA_SYNC_FROM_DEVICE: u32 = 1;

pub const DRM_AMDXDNA_QUERY_AIE_STATUS: u32 = 0;
pub const DRM_AMDXDNA_QUERY_AIE_METADATA: u32 = 1;
pub const DRM_AMDXDNA_QUERY_AIE_VERSION: u32 = 2;
pub const DRM_AMDXDNA_QUERY_CLOCK_METADATA: u32 = 3;
pub const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = 8;
pub const DRM_AMDXDNA_QUERY_RESOURCE_INFO: u32 = 12;

/// Compute Linux `_IOC(dir, 'd', nr, size)` request number for `amdxdna` driver ioctls.
pub const fn drm_ioc(dir: u64, nr: u8, size: usize) -> u64 {
    (dir << 30) | ((size as u64) << 16) | ((DRM_IOCTL_BASE as u64) << 8) | (nr as u64)
}

/// Compute Linux `_IOWR('d', nr, size)` request number for `amdxdna` driver ioctls.
pub const fn drm_iowr(nr: u8, size: usize) -> u64 {
    drm_ioc(3, nr, size)
}

/// Compute Linux `_IOW('d', nr, size)` request number for `amdxdna` driver ioctls.
pub const fn drm_iow(nr: u8, size: usize) -> u64 {
    drm_ioc(1, nr, size)
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaGetInfo {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaAieVersion {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaAieTileMetadata {
    pub row_count: u16,
    pub row_start: u16,
    pub dma_channel_count: u16,
    pub lock_count: u16,
    pub event_reg_count: u16,
    pub pad: [u16; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaAieMetadata {
    pub col_size: u32,
    pub cols: u16,
    pub rows: u16,
    pub version: AmdXdnaAieVersion,
    pub core: AmdXdnaAieTileMetadata,
    pub mem: AmdXdnaAieTileMetadata,
    pub shim: AmdXdnaAieTileMetadata,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaClock {
    pub name: [u8; 16],
    pub freq_mhz: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaClockMetadata {
    pub mp_npu_clock: AmdXdnaClock,
    pub h_clock: AmdXdnaClock,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaFirmwareVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaResourceInfo {
    pub npu_clk_max: u64,
    pub npu_tops_max: u64,
    pub npu_task_max: u64,
    pub npu_tops_curr: u64,
    pub npu_task_curr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaCreateHwctx {
    pub ext: u64,
    pub ext_flags: u64,
    pub qos_p: u64,
    pub umq_bo: u32,
    pub log_buf_bo: u32,
    pub max_opc: u32,
    pub num_tiles: u32,
    pub mem_size: u32,
    pub umq_doorbell: u32,
    pub handle: u32,
    pub syncobj_handle: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaDestroyHwctx {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaCreateBo {
    pub flags: u64,
    pub vaddr: u64,
    pub size: u64,
    pub type_id: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaGetBoInfo {
    pub ext: u64,
    pub ext_flags: u64,
    pub handle: u32,
    pub pad: u32,
    pub map_offset: u64,
    pub vaddr: u64,
    pub xdna_addr: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaSyncBo {
    pub handle: u32,
    pub direction: u32,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaExecCmd {
    pub ext: u64,
    pub ext_flags: u64,
    pub hwctx: u32,
    pub type_id: u32,
    pub cmd_handles: u64,
    pub args: u64,
    pub cmd_count: u32,
    pub arg_count: u32,
    pub seq: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct AmdXdnaWaitCmd {
    pub hwctx: u32,
    pub timeout: u32,
    pub seq: u64,
}

/// Summary telemetry queried directly from `/dev/accel/accel*` via `amdxdna` ioctls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmdXdnaDeviceSummary {
    pub aie_cols: u16,
    pub aie_core_rows: u16,
    pub aie_version: (u32, u32),
    pub firmware_version: (u32, u32, u32, u32),
    pub npu_clk_max_mhz: u64,
    pub npu_tops_max: u64,
    pub npu_task_max: u64,
    pub mp_npu_clock_mhz: u32,
    pub h_clock_mhz: u32,
}

/// Parsed summary of an AMD XDNA `xclbin` (`axlf`) container header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XclbinHeaderInfo {
    pub length: u64,
    pub num_sections: u32,
    pub feature_rom_time_stamp: u64,
}

/// Validate and parse the 456-byte AXLF header of an `xclbin` binary without loading it onto hardware.
pub fn parse_xclbin_header(bytes: &[u8]) -> Result<XclbinHeaderInfo> {
    if bytes.len() < 456 {
        return Err(NpuError::CompileFailed(format!(
            "xclbin buffer too short ({} bytes, expected >= 456)",
            bytes.len()
        )));
    }
    if &bytes[0..8] != XCLBIN_MAGIC {
        return Err(NpuError::CompileFailed(
            "invalid xclbin magic (expected 'xclbin2\\0')".into(),
        ));
    }
    let length = u64::from_le_bytes(bytes[328..336].try_into().unwrap());
    let feature_rom_time_stamp = u64::from_le_bytes(bytes[344..352].try_into().unwrap());
    let num_sections = u32::from_le_bytes(bytes[448..452].try_into().unwrap());
    if length == 0 || (length as usize) > bytes.len() {
        return Err(NpuError::CompileFailed(format!(
            "xclbin declared length {length} exceeds buffer size {}",
            bytes.len()
        )));
    }
    Ok(XclbinHeaderInfo {
        length,
        num_sections,
        feature_rom_time_stamp,
    })
}

/// Export an `amdxdna` GEM buffer object handle to a shareable Linux `dma-buf` file descriptor.
#[cfg(target_os = "linux")]
pub fn drm_prime_handle_to_fd(drm_fd: i32, gem_handle: u32) -> Result<i32> {
    #[repr(C)]
    struct DrmPrimeHandle {
        handle: u32,
        flags: u32,
        fd: i32,
    }
    const DRM_IOCTL_PRIME_HANDLE_TO_FD: libc::Ioctl = 0xC00C_642D as libc::Ioctl;
    let mut arg = DrmPrimeHandle {
        handle: gem_handle,
        flags: libc::O_CLOEXEC as u32 | libc::O_RDWR as u32,
        fd: -1,
    };
    let rc = unsafe { libc::ioctl(drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &raw mut arg) };
    if rc < 0 || arg.fd < 0 {
        return Err(NpuError::ExecutionFailed(format!(
            "DRM_IOCTL_PRIME_HANDLE_TO_FD failed (errno={})",
            std::io::Error::last_os_error()
        )));
    }
    Ok(arg.fd)
}

#[cfg(target_os = "linux")]
pub mod linux_xdna {
    use std::fs::{File, OpenOptions};
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::OpenOptionsExt;
    use std::path::Path;

    use super::*;

    /// Owned handle to a `/dev/accel/accel*` AMD XDNA device supporting direct DRM ioctls
    /// and zero-copy `dma-buf` export for ROCm HIP interop.
    pub struct AmdXdnaDevice {
        file: File,
    }

    impl AmdXdnaDevice {
        pub fn open(path: &Path) -> Result<Self> {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .custom_flags(libc::O_NONBLOCK)
                .open(path)
                .map_err(|e| NpuError::RuntimeLoad(format!("open {}: {e}", path.display())))?;
            Ok(Self { file })
        }

        pub fn raw_fd(&self) -> i32 {
            self.file.as_raw_fd()
        }

        fn get_info<T: Default>(&self, param: u32) -> Result<T> {
            let mut val = T::default();
            let mut arg = AmdXdnaGetInfo {
                param,
                buffer_size: core::mem::size_of::<T>() as u32,
                buffer: (&raw mut val) as u64,
            };
            let req = drm_iowr(AMDXDNA_GET_INFO_NR, core::mem::size_of::<AmdXdnaGetInfo>())
                as libc::Ioctl;
            let rc = unsafe { libc::ioctl(self.raw_fd(), req, &raw mut arg) };
            if rc < 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "DRM_IOCTL_AMDXDNA_GET_INFO(param={param}) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(val)
        }

        pub fn query_aie_metadata(&self) -> Result<AmdXdnaAieMetadata> {
            self.get_info(DRM_AMDXDNA_QUERY_AIE_METADATA)
        }

        pub fn query_firmware_version(&self) -> Result<AmdXdnaFirmwareVersion> {
            self.get_info(DRM_AMDXDNA_QUERY_FIRMWARE_VERSION)
        }

        pub fn query_resource_info(&self) -> Result<AmdXdnaResourceInfo> {
            self.get_info(DRM_AMDXDNA_QUERY_RESOURCE_INFO)
        }

        pub fn query_clock_metadata(&self) -> Result<AmdXdnaClockMetadata> {
            self.get_info(DRM_AMDXDNA_QUERY_CLOCK_METADATA)
        }

        pub fn query_summary(&self) -> Result<AmdXdnaDeviceSummary> {
            let meta = self.query_aie_metadata()?;
            let fw = self.query_firmware_version()?;
            let res = self.query_resource_info()?;
            let clk = self.query_clock_metadata().unwrap_or_default();
            Ok(AmdXdnaDeviceSummary {
                aie_cols: meta.cols,
                aie_core_rows: meta.core.row_count,
                aie_version: (meta.version.major, meta.version.minor),
                firmware_version: (fw.major, fw.minor, fw.patch, fw.build),
                npu_clk_max_mhz: res.npu_clk_max,
                npu_tops_max: res.npu_tops_max,
                npu_task_max: res.npu_task_max,
                mp_npu_clock_mhz: clk.mp_npu_clock.freq_mhz,
                h_clock_mhz: clk.h_clock.freq_mhz,
            })
        }

        /// Allocate a shared XDNA BO (and optionally bind a user-space VA) and return `(handle, map_offset, xdna_addr)`.
        pub fn create_bo(&self, size: u64, type_id: u32, vaddr: u64) -> Result<(u32, u64, u64)> {
            let mut create = AmdXdnaCreateBo {
                flags: 0,
                vaddr,
                size,
                type_id,
                handle: 0,
            };
            let req = drm_iowr(
                AMDXDNA_CREATE_BO_NR,
                core::mem::size_of::<AmdXdnaCreateBo>(),
            ) as libc::Ioctl;
            let rc = unsafe { libc::ioctl(self.raw_fd(), req, &raw mut create) };
            if rc < 0 || create.handle == 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "AMDXDNA_CREATE_BO failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let mut info = AmdXdnaGetBoInfo {
                handle: create.handle,
                ..Default::default()
            };
            let req_info = drm_iowr(
                AMDXDNA_GET_BO_INFO_NR,
                core::mem::size_of::<AmdXdnaGetBoInfo>(),
            ) as libc::Ioctl;
            let rc2 = unsafe { libc::ioctl(self.raw_fd(), req_info, &raw mut info) };
            if rc2 < 0 {
                let _ = self.close_bo(create.handle);
                return Err(NpuError::ExecutionFailed(format!(
                    "AMDXDNA_GET_BO_INFO failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok((create.handle, info.map_offset, info.xdna_addr))
        }

        pub fn export_dmabuf(&self, handle: u32) -> Result<i32> {
            drm_prime_handle_to_fd(self.raw_fd(), handle)
        }

        pub fn sync_bo(&self, handle: u32, direction: u32, offset: u64, size: u64) -> Result<()> {
            let mut arg = AmdXdnaSyncBo {
                handle,
                direction,
                offset,
                size,
            };
            let req =
                drm_iowr(AMDXDNA_SYNC_BO_NR, core::mem::size_of::<AmdXdnaSyncBo>()) as libc::Ioctl;
            let rc = unsafe { libc::ioctl(self.raw_fd(), req, &raw mut arg) };
            if rc < 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "AMDXDNA_SYNC_BO failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }

        pub fn close_bo(&self, handle: u32) -> Result<()> {
            #[repr(C)]
            struct DrmGemClose {
                handle: u32,
                pad: u32,
            }
            const DRM_IOCTL_GEM_CLOSE: libc::Ioctl = 0x4008_6409 as libc::Ioctl;
            let arg = DrmGemClose { handle, pad: 0 };
            let rc = unsafe { libc::ioctl(self.raw_fd(), DRM_IOCTL_GEM_CLOSE, &raw const arg) };
            if rc < 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "DRM_IOCTL_GEM_CLOSE failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok(())
        }
    }
}

/// Locate a prebuilt `.xclbin` kernel directory for AMD XDNA 2 GEMM dispatch if present.
pub fn find_xdna_xclbin_dir() -> Option<std::path::PathBuf> {
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::AmdXdna) {
        if dir.is_dir() && has_xclbin_file(&dir) {
            return Some(dir);
        }
    }
    let cache_sub = crate::npu::cache::ArtifactCache::default_cache_dir().join("xdna2");
    if cache_sub.is_dir() && has_xclbin_file(&cache_sub) {
        return Some(cache_sub);
    }
    None
}

fn has_xclbin_file(dir: &std::path::Path) -> bool {
    std::fs::read_dir(dir).ok().is_some_and(|rd| {
        rd.filter_map(|e| e.ok())
            .any(|e| e.path().extension().and_then(|s| s.to_str()) == Some("xclbin"))
    })
}

/// Locate the `audio_gemm.xclbin` (or any `*gemm*.xclbin`) path inside `dir`.
pub fn find_xdna_gemm_xclbin(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let preferred = dir.join("audio_gemm.xclbin");
    if preferred.is_file() {
        return Some(preferred);
    }
    let rd = std::fs::read_dir(dir).ok()?;
    let mut fallback = None;
    for entry in rd.filter_map(|e| e.ok()) {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) != Some("xclbin") {
            continue;
        }
        let name = p
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        if name.contains("gemm") {
            return Some(p);
        }
        if fallback.is_none() {
            fallback = Some(p);
        }
    }
    fallback
}

/// Locate the dynamically loaded `libdubu_xrt_bridge.so` C-ABI runtime shim.
pub fn find_xrt_bridge_lib(xclbin_dir: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    const LIB_NAME: &str = if cfg!(target_os = "windows") {
        "dubu_xrt_bridge.dll"
    } else {
        "libdubu_xrt_bridge.so"
    };
    if let Ok(path) = std::env::var("DUBU_XRT_BRIDGE_LIB")
        && !path.is_empty()
    {
        let p = std::path::PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
        let nested = p.join(LIB_NAME);
        if nested.is_file() {
            return Some(nested);
        }
    }
    if let Some(dir) = xclbin_dir {
        let p = dir.join(LIB_NAME);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(exe_dir) = exe.parent()
    {
        for rel in [exe_dir.join(LIB_NAME), exe_dir.join("lib").join(LIB_NAME)] {
            if rel.is_file() {
                return Some(rel);
            }
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::AmdXdna) {
        let p = dir.join(LIB_NAME);
        if p.is_file() {
            return Some(p);
        }
    }
    let cache = crate::npu::cache::ArtifactCache::default_cache_dir()
        .join("xdna2")
        .join(LIB_NAME);
    if cache.is_file() {
        return Some(cache);
    }
    for sys in [
        "/opt/xilinx/xrt/lib/libdubu_xrt_bridge.so",
        "/usr/lib/x86_64-linux-gnu/libdubu_xrt_bridge.so",
        "/usr/lib64/libdubu_xrt_bridge.so",
        "/usr/local/lib/libdubu_xrt_bridge.so",
        "/usr/local/lib64/libdubu_xrt_bridge.so",
    ] {
        let p = std::path::PathBuf::from(sys);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}
