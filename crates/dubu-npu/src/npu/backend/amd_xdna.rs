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
    if let Ok(path) = std::env::var("DUBU_XRT_BRIDGE_LIB")
        && !path.is_empty()
    {
        let p = std::path::PathBuf::from(path);
        if p.is_file() {
            return Some(p);
        }
    }
    if let Some(dir) = xclbin_dir {
        let p = dir.join("libdubu_xrt_bridge.so");
        if p.is_file() {
            return Some(p);
        }
    }
    for dir in crate::npu::deps::npu_runtime_search_dirs(dubu_core::core::NpuVendor::AmdXdna) {
        let p = dir.join("libdubu_xrt_bridge.so");
        if p.is_file() {
            return Some(p);
        }
    }
    let cache = crate::npu::cache::ArtifactCache::default_cache_dir()
        .join("xdna2")
        .join("libdubu_xrt_bridge.so");
    if cache.is_file() {
        return Some(cache);
    }
    for sys in [
        "/usr/lib/x86_64-linux-gnu/libdubu_xrt_bridge.so",
        "/usr/local/lib/libdubu_xrt_bridge.so",
    ] {
        let p = std::path::PathBuf::from(sys);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Pure-Rust bfp16ebs8 block codec & AIE2P (XDNA 2) transaction generator
// ---------------------------------------------------------------------------

pub const BFP16_X_BLOCK_WORDS: usize = 576; // 16 rows × 128 k (2304 B)
pub const BFP16_W_HALF_WORDS: usize = 2336; // 64 cols × 128 k + 64 bf16 bias (9344 B)
pub const BFP16_W_CHUNK_WORDS: usize = 2 * BFP16_W_HALF_WORDS;
pub const BFP16_ROUND_ROWS: usize = 256;
pub const BFP16_BLOCK_COLS: usize = 1024;
pub const BFP16_COLUMNS: usize = 8;
pub const BFP16_CORE_ROWS: usize = 4;
pub const BFP16_MAX_ROUNDS: usize = 31;
const BFP16_KC_DOUBLE: u32 = 12;
const BFP16_KC_SINGLE: u32 = 24;
const BFP16_CT_RTP_ADDR: u32 = 58_112;
const BFP16_MT_BD_BASE: u32 = 0xA_0000;
const BFP16_MT_BD_STRIDE: u32 = 0x20;
const BFP16_MT_LOCK_BASE: u32 = 0xC_0000;
const BFP16_MT_LOCK_STRIDE: u32 = 0x10;
const BFP16_MT_OWN_WORDS: u32 = 0x8_0000 / 4;
const BFP16_MT_OWN_LOCK: u32 = 64;
const BFP16_MT_PANEL_ADDR: [u32; 2] = [65_536, 294_912];
const BFP16_MT_S2MM0_BD: [u32; 2] = [20, 21];
const BFP16_MT_LO_BD: [u32; 2] = [22, 23];
const BFP16_MT_HI_BD: [u32; 2] = [44, 45];
const BFP16_MT_PANEL_PROD: [u32; 2] = [8, 9];
const BFP16_MT_PANEL_CONS: [u32; 2] = [10, 11];
const BFP16_MT_S2MM0_QUEUE: u32 = 0xA_0604;
const BFP16_MT_MM2S0_QUEUE: u32 = 0xA_0634;
const BFP16_MT_MM2S1_QUEUE: u32 = 0xA_063C;
const BFP16_MT_RING_FREE: u32 = 8;
const BFP16_MT_RING_LO: u32 = 10;
const BFP16_MT_RING_HI: u32 = 11;
const BFP16_MT_CHUNK_LO: [u32; 2] = [8, 9];
const BFP16_MT_CHUNK_HI: [u32; 2] = [10, 11];
const BFP16_MT_LO_PANEL_BD: [u32; 2] = [18, 19];
const BFP16_MT_HI_PANEL_BD: [u32; 2] = [46, 47];

#[inline]
pub fn f32_to_bf16_rne(v: f32) -> u16 {
    let u = v.to_bits();
    ((u.wrapping_add(0x7FFF).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Scale-invariant guard against `bfp16ebs8` 8-element shared-exponent underflow/non-finite values.
///
/// Rejects inputs with any non-finite element or when more than `BFP16_MAX_CLIPPED_RATIO` of
/// nonzero lanes fall below `block_max / 128` inside their 8-element block (such as unrotated LLM
/// outlier channels), allowing `NpuSession` to fall back cleanly to the GPU.
pub const BFP16_MAX_CLIPPED_RATIO: f32 = 0.02;

pub fn check_bfp16_activation_range(x: &[f32]) -> Result<()> {
    if x.is_empty() {
        return Ok(());
    }
    let mut clipped = 0usize;
    let mut nonzero = 0usize;
    for blk in x.chunks(8) {
        let mut bmax = 0.0f32;
        for &v in blk {
            if !v.is_finite() {
                return Err(NpuError::ExecutionFailed(
                    "XDNA2 bfp16ebs8 guard: non-finite activation".into(),
                ));
            }
            let av = v.abs();
            if av > bmax {
                bmax = av;
            }
            if v != 0.0 {
                nonzero += 1;
            }
        }
        if bmax > 0.0 {
            let thr = bmax / 128.0;
            for &v in blk {
                if v != 0.0 && v.abs() < thr {
                    clipped += 1;
                }
            }
        }
    }
    if nonzero > 0 && (clipped as f32) > BFP16_MAX_CLIPPED_RATIO * (nonzero as f32) {
        return Err(NpuError::ExecutionFailed(format!(
            "XDNA2 bfp16ebs8 guard: {clipped}/{nonzero} ({:.2}%) lanes clip below block_max/128",
            (clipped as f32) * 100.0 / (nonzero as f32)
        )));
    }
    Ok(())
}

/// Encode 8 `bf16` values into a 9-byte `bfp16ebs8` block (shared exp + 8 signed `i8` mantissas).
/// Matches the AIE2P hardware `conv_even` rounding (`value = mantissa * 2^(exp - 133)`).
#[inline]
pub fn encode_bfp16_block(out: &mut [u8; 9], vals: &[u16; 8]) {
    let mut ex = [0i32; 8];
    let mut mx = 0i32;
    for i in 0..8 {
        let e = ((vals[i] >> 7) & 0xFF) as i32;
        ex[i] = e;
        if e > mx {
            mx = e;
        }
    }
    out[0] = mx as u8;
    for i in 0..8 {
        let mut mag = ((vals[i] & 0x7F) as i32) << 16;
        if ex[i] != 0 {
            mag |= 0x0080_0000;
        }
        let s = if (vals[i] & 0x8000) != 0 { -mag } else { mag };
        let sh = (17 + mx - ex[i]).min(31) as u32;
        let mut q = s >> sh;
        let rem = s.wrapping_sub(((q as u32).wrapping_shl(sh)) as i32);
        let half = 1i32.wrapping_shl(sh.saturating_sub(1));
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        if q > 127 {
            q = 127;
        }
        out[1 + i] = q as i8 as u8;
    }
}

/// Decode a 9-byte `bfp16ebs8` block back to 8 FP32 values.
#[inline]
pub fn decode_bfp16_block(blk: &[u8; 9]) -> [f32; 8] {
    let scale = 2.0f32.powi((blk[0] as i32) - 133);
    let mut out = [0.0f32; 8];
    for i in 0..8 {
        out[i] = (blk[1 + i] as i8 as f32) * scale;
    }
    out
}

#[inline]
pub fn bfp16_x_bytes(m_pad: usize, k_pad: usize) -> usize {
    (m_pad / 16) * (k_pad / 128) * BFP16_X_BLOCK_WORDS * 4
}

#[inline]
pub fn bfp16_w_bytes(n_pad: usize, k_pad: usize) -> usize {
    (n_pad / 128) * (k_pad / 128) * BFP16_W_CHUNK_WORDS * 4
}

/// Pack row-major `x[m, k]` (converted from `f32` via RNE `bf16`) into XDNA 2 `bfp16ebs8` X layout.
pub fn pack_x_bfp16_from_f32(
    dst: &mut [u8],
    x: &[f32],
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let k8_pad = k_pad / 8;
    let x_blk_bytes = BFP16_X_BLOCK_WORDS * 4;
    let row_blk_stride = kc * x_blk_bytes;
    dst.par_chunks_mut(row_blk_stride)
        .enumerate()
        .for_each(|(r_blk, blk_dst)| {
            let r_start = r_blk * 16;
            for r_local in 0..16 {
                let r = r_start + r_local;
                let r_half = r_local / 8;
                let r_sub = r_local % 8;
                for k8 in 0..k8_pad {
                    let kc_i = k8 / 16;
                    let kt = k8 % 16;
                    let off = kc_i * x_blk_bytes + kt * 144 + r_half * 72 + r_sub * 9;
                    if r < m && k8 * 8 < k {
                        let mut vals = [0u16; 8];
                        let row_off = r * k + k8 * 8;
                        for (i, slot) in vals.iter_mut().enumerate() {
                            if k8 * 8 + i < k {
                                *slot = f32_to_bf16_rne(x[row_off + i]);
                            }
                        }
                        let mut blk = [0u8; 9];
                        encode_bfp16_block(&mut blk, &vals);
                        blk_dst[off..off + 9].copy_from_slice(&blk);
                    } else {
                        blk_dst[off..off + 9].fill(0);
                    }
                }
            }
        });
    let _ = m_pad;
}

/// CPU pack matching [`pack_x_bfp16_from_f32`] layout and `dubu_xdna_pack_x_f32_to_bfp16ebs8`
/// semantics (RNE `bf16`, non-finite sanitization, and `[clipped, nonzero, nonfinite]` counters).
pub fn pack_x_bfp16_from_f32_with_stats(
    dst: &mut [u8],
    x: &[f32],
    m: usize,
    k: usize,
    m_pad: usize,
    k_pad: usize,
    stats: Option<&mut [u32; 4]>,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let k8_pad = k_pad / 8;
    let x_blk_bytes = BFP16_X_BLOCK_WORDS * 4;
    let row_blk_stride = kc * x_blk_bytes;
    let want_stats = stats.is_some();

    #[inline]
    fn pack_block_scalar(
        row: &[f32],
        k_off: usize,
        k: usize,
        want_stats: bool,
    ) -> ([u8; 9], [u32; 3]) {
        let mut vals = [0u16; 8];
        let mut abs_v = [0.0f32; 8];
        let mut nonfinite = 0u32;
        let mut blk_max = 0.0f32;
        for i in 0..8 {
            let mut fv = if k_off + i < k { row[k_off + i] } else { 0.0 };
            if !fv.is_finite() {
                nonfinite = 1;
                fv = 0.0;
            }
            let a = fv.abs();
            abs_v[i] = a;
            if a > blk_max {
                blk_max = a;
            }
            vals[i] = f32_to_bf16_rne(fv);
        }
        let mut counts = [0u32; 3];
        if want_stats && (blk_max > 0.0 || nonfinite != 0) {
            let thr = blk_max * (1.0f32 / 128.0f32);
            counts[2] = nonfinite;
            for a in abs_v {
                if a > 0.0 {
                    counts[1] += 1;
                    if a < thr {
                        counts[0] += 1;
                    }
                }
            }
        }
        let mut blk = [0u8; 9];
        encode_bfp16_block(&mut blk, &vals);
        (blk, counts)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn pack_block_avx512f(
        row_ptr: *const f32,
        k_off: usize,
        k: usize,
        want_stats: bool,
    ) -> ([u8; 9], [u32; 3]) {
        use core::arch::x86_64::*;
        let rem = k.saturating_sub(k_off);
        let active_mask: __mmask16 = if rem >= 8 {
            0x00FF
        } else {
            ((1u32 << rem) - 1) as __mmask16
        };
        let v = unsafe { _mm512_maskz_loadu_ps(active_mask, row_ptr.add(k_off)) };
        let bits = _mm512_castps_si512(v);
        let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
        let nf_mask =
            active_mask & _mm512_cmpeq_epi32_mask(_mm512_and_si512(bits, exp_mask), exp_mask);
        let finite_mask = active_mask & !nf_mask;
        let sanitized_bits = _mm512_maskz_mov_epi32(finite_mask, bits);
        let abs_bits = _mm512_and_si512(sanitized_bits, _mm512_set1_epi32(0x7FFF_FFFFu32 as i32));
        let abs_f = _mm512_castsi512_ps(abs_bits);
        let lsb = _mm512_and_si512(_mm512_srli_epi32(sanitized_bits, 16), _mm512_set1_epi32(1));
        let rounded = _mm512_srli_epi32(
            _mm512_add_epi32(
                _mm512_add_epi32(sanitized_bits, _mm512_set1_epi32(0x7FFF)),
                lsb,
            ),
            16,
        );
        let mut r_arr = [0u32; 16];
        let mut a_arr = [0.0f32; 16];
        unsafe {
            _mm512_storeu_si512(r_arr.as_mut_ptr().cast(), rounded);
            _mm512_storeu_ps(a_arr.as_mut_ptr(), abs_f);
        }
        let mut vals = [0u16; 8];
        let mut blk_max = 0.0f32;
        for i in 0..8 {
            vals[i] = r_arr[i] as u16;
            if a_arr[i] > blk_max {
                blk_max = a_arr[i];
            }
        }
        let mut counts = [0u32; 3];
        if want_stats && (blk_max > 0.0 || nf_mask != 0) {
            let thr = blk_max * (1.0f32 / 128.0f32);
            let nz = finite_mask & _mm512_cmp_ps_mask(abs_f, _mm512_setzero_ps(), _CMP_GT_OQ);
            let clip = nz & _mm512_cmp_ps_mask(abs_f, _mm512_set1_ps(thr), _CMP_LT_OQ);
            counts[0] = clip.count_ones();
            counts[1] = nz.count_ones();
            counts[2] = u32::from(nf_mask != 0);
        }
        let mut blk = [0u8; 9];
        encode_bfp16_block(&mut blk, &vals);
        (blk, counts)
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx512 = {
        static HAS_AVX512F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *HAS_AVX512F.get_or_init(|| std::is_x86_feature_detected!("avx512f"))
    };

    let totals = dst
        .par_chunks_mut(row_blk_stride)
        .enumerate()
        .map(|(r_blk, blk_dst)| {
            let r_start = r_blk * 16;
            let mut local = [0u32; 3];
            for r_local in 0..16 {
                let r = r_start + r_local;
                let r_half = r_local / 8;
                let r_sub = r_local % 8;
                for k8 in 0..k8_pad {
                    let kc_i = k8 / 16;
                    let kt = k8 % 16;
                    let off = kc_i * x_blk_bytes + kt * 144 + r_half * 72 + r_sub * 9;
                    if r < m && k8 * 8 < k {
                        let row = &x[r * k..(r + 1) * k];
                        #[cfg(target_arch = "x86_64")]
                        let (blk, c) = if use_avx512 {
                            // SAFETY: `use_avx512` checked runtime feature flag; `k8 * 8 < k`.
                            unsafe { pack_block_avx512f(row.as_ptr(), k8 * 8, k, want_stats) }
                        } else {
                            pack_block_scalar(row, k8 * 8, k, want_stats)
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let (blk, c) = pack_block_scalar(row, k8 * 8, k, want_stats);
                        blk_dst[off..off + 9].copy_from_slice(&blk);
                        local[0] += c[0];
                        local[1] += c[1];
                        local[2] += c[2];
                    } else {
                        blk_dst[off..off + 9].fill(0);
                    }
                }
            }
            local
        })
        .reduce(|| [0u32; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);

    if let Some(s) = stats {
        s[0] = totals[0];
        s[1] = totals[1];
        s[2] = totals[2];
        s[3] = 0;
    }
    let _ = m_pad;
}

/// Pack `[k, n]` `f16` weights (DUBU `GemmExecutor` layout: `W[cols, rows]`) into transposed
/// XDNA 2 `bfp16ebs8` W layout `[n_pad, k_pad]` with zero bias.
pub fn pack_w_bfp16_from_kn_f16(
    dst: &mut [u8],
    w_kn_f16: &[u16],
    k: usize,
    n: usize,
    k_pad: usize,
    _n_pad: usize,
) {
    use rayon::prelude::*;
    let kc = k_pad / 128;
    let half_bytes = BFP16_W_HALF_WORDS * 4;
    let nb_bytes = 8 * kc * 2 * half_bytes;
    dst.par_chunks_mut(nb_bytes)
        .enumerate()
        .for_each(|(nb, nb_dst)| {
            nb_dst.fill(0);
            let n_start = nb * 1024;
            let n_end = (n_start + 1024).min(n);
            for col_n in n_start..n_end {
                let col = (col_n / 128) % 8;
                let h = (col_n / 64) % 2;
                let jp = (col_n / 16) % 4;
                let j = (col_n / 8) % 2;
                let c8 = col_n % 8;
                for kc_i in 0..kc {
                    let chunk_off = ((col * kc + kc_i) * 2 + h) * half_bytes;
                    for kt in 0..16 {
                        let k_base = kc_i * 128 + kt * 8;
                        if k_base >= k {
                            break;
                        }
                        let mut vals = [0u16; 8];
                        for (i, slot) in vals.iter_mut().enumerate() {
                            if k_base + i < k {
                                let fv = half::f16::from_bits(w_kn_f16[(k_base + i) * n + col_n])
                                    .to_f32();
                                *slot = f32_to_bf16_rne(fv);
                            }
                        }
                        let mut blk = [0u8; 9];
                        encode_bfp16_block(&mut blk, &vals);
                        let boff = chunk_off + ((jp * 16 + kt) * 2 + j) * 72 + c8 * 9;
                        nb_dst[boff..boff + 9].copy_from_slice(&blk);
                    }
                }
            }
        });
}

/// Pure-Rust AIE2P (XDNA 2) transaction builder matching `npu_instr_utils.hpp`.
struct NpuTxBuilder {
    words: Vec<u32>,
    cmd_count: u32,
}

impl NpuTxBuilder {
    const XAIE_IO_WRITE: u32 = 0;
    const XAIE_IO_BLOCKWRITE: u32 = 1;
    const XAIE_IO_MASKWRITE: u32 = 3;
    const XAIE_IO_CUSTOM_OP_TCT: u32 = 0x80;
    const XAIE_IO_CUSTOM_OP_DDR_PATCH: u32 = 0x81;

    fn new() -> Self {
        Self {
            // 4-word header filled in finish()
            words: vec![0, 0, 0, 0],
            cmd_count: 0,
        }
    }

    fn rtp_write(&mut self, row: u32, col: u32, addr: u32, val: u32) {
        self.words.push(Self::XAIE_IO_WRITE);
        self.words.push(0);
        self.words.push((row << 20) | (col << 25) | addr);
        self.words.push(0);
        self.words.push(val);
        self.words.push(6 << 2);
        self.cmd_count += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn dma_memcpy_nd(
        &mut self,
        arg_idx: u32,
        is_mm2s: bool,
        col: u32,
        bd_id: u32,
        ch_id: u32,
        offset_words: u32,
        size: [u32; 4],
        stride: [u32; 4],
        packet_id: Option<u32>,
        issue_token: bool,
        cache_flag: u32,
    ) {
        let is_linear = size[1] == 1 && size[2] == 1;
        let buffer_length = size[3] * size[2] * size[1];
        let (d0_s, d0_st, d1_s, d1_st, d2_st) = if is_linear {
            (0, 1, 0, 1, 1)
        } else {
            (
                size[3],
                if size[3] != 1 { stride[3] } else { 1 },
                size[2],
                if size[2] != 1 { stride[2] } else { 1 },
                if size[1] != 1 { stride[1] } else { 1 },
            )
        };
        let (iter_size, iter_stride) = if is_linear || size[0] <= 1 || stride[0] == 0 {
            (1, 1)
        } else {
            (size[0], stride[0])
        };
        let pkt = match packet_id {
            Some(pid) => (1u32 << 30) | (pid << 19),
            None => 0,
        };
        self.words.push(Self::XAIE_IO_BLOCKWRITE);
        self.words.push(0);
        self.words.push((col << 25) | (bd_id << 5) | 0x1D000);
        self.words.push(12 * 4);
        self.words.push(buffer_length);
        self.words.push(0);
        self.words.push(pkt);
        self.words.push((d0_s << 20) | (d0_st - 1));
        self.words.push(0xC000_0000 | (d1_s << 20) | (d1_st - 1));
        self.words.push((cache_flag << 24) | (d2_st - 1));
        self.words.push(((iter_size - 1) << 20) | (iter_stride - 1));
        self.words.push(1u32 << 25);
        self.cmd_count += 1;

        self.words.push(Self::XAIE_IO_CUSTOM_OP_DDR_PATCH);
        self.words.push(12 << 2);
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
        self.words.push(0);
        self.words.push((col << 25) | (bd_id << 5) | 0x1D004);
        self.words.push(0);
        self.words.push(arg_idx);
        self.words.push(0);
        self.words.push(offset_words * 4);
        self.words.push(0);
        self.cmd_count += 1;

        if issue_token {
            let dir = u32::from(is_mm2s);
            self.words.push(Self::XAIE_IO_MASKWRITE);
            self.words.push(0);
            self.words
                .push(0x1D200 + ch_id * 0x08 + 0x10 * dir + (col << 25));
            self.words.push(0);
            self.words.push(15u32 << 8); // shm_control_packet_id = 15
            self.words.push(0x0000_1F00);
            self.words.push(7 << 2);
            self.cmd_count += 1;
        }

        let dir = u32::from(is_mm2s);
        let reg_addr =
            0x1D204 + if dir != 0 { 0x10 } else { 0 } + if ch_id == 1 { 0x08 } else { 0 };
        let qval = (bd_id & 0xF) | (((size[0] - 1) & 0xFF) << 16) | (u32::from(issue_token) << 31);
        self.words.push(Self::XAIE_IO_WRITE);
        self.words.push(0);
        self.words.push((col << 25) | reg_addr);
        self.words.push(0);
        self.words.push(qval);
        self.words.push(6 << 2);
        self.cmd_count += 1;
    }

    fn dma_wait_s2mm(&mut self, col: u32, ch_id: u32) {
        self.words.push(Self::XAIE_IO_CUSTOM_OP_TCT);
        self.words.push(4 << 2);
        self.words.push(col << 16);
        self.words.push((ch_id << 24) | 0x1_0100);
        self.cmd_count += 1;
    }

    fn finish(mut self) -> Vec<u32> {
        let lines = self.words.len() as u32;
        // device_npu2: major=0, minor=1, dev_gen=4, rows=6, cols=8, mem_tile_rows=1
        self.words[0] = (6 << 24) | (4 << 16) | (1 << 8);
        self.words[1] = (1 << 8) | 8;
        self.words[2] = self.cmd_count;
        self.words[3] = lines << 2;
        self.words
    }
}

#[inline]
fn mt_lock_word(acq_id: u32, acq_ge: i32, rel_id: u32, rel_val: i32) -> u32 {
    (1u32 << 31)
        | (((rel_val & 0x7F) as u32) << 24)
        | ((BFP16_MT_OWN_LOCK + rel_id) << 16)
        | (1u32 << 15)
        | ((((-acq_ge) & 0x7F) as u32) << 8)
        | (BFP16_MT_OWN_LOCK + acq_id)
}
#[inline]
fn mt_release_word(rel_id: u32, rel_val: i32) -> u32 {
    (1u32 << 31) | (((rel_val & 0x7F) as u32) << 24) | ((BFP16_MT_OWN_LOCK + rel_id) << 16)
}
#[inline]
fn mt_acquire_word(acq_id: u32, acq_ge: i32) -> u32 {
    (1u32 << 31) | (1u32 << 15) | ((((-acq_ge) & 0x7F) as u32) << 8) | (BFP16_MT_OWN_LOCK + acq_id)
}
#[inline]
fn mt_dim(wrap: u32, stride: u32) -> u32 {
    (wrap << 17) | (stride - 1)
}
#[inline]
fn mt_iter(wrap: u32, stride: u32) -> u32 {
    ((wrap - 1) << 17) | (stride - 1)
}
#[inline]
fn mt_bd_word(bd: u32, w: u32) -> u32 {
    BFP16_MT_BD_BASE + BFP16_MT_BD_STRIDE * bd + 4 * w
}

/// Generate an AIE2P (`audio_gemm.xclbin`) transaction sequence for `Y = X W^T`.
/// Arguments: `arg0 = Y (bf16)`, `arg1 = X (bfp16ebs8)`, `arg2 = W (bfp16ebs8 + bias)`.
pub fn gen_bfp16_gemm_seq(rounds: u32, kc: u32, nb: u32, ldy: u32) -> Result<Vec<u32>> {
    if rounds == 0 || rounds > BFP16_MAX_ROUNDS as u32 {
        return Err(NpuError::CompileFailed(format!(
            "bfp16_gemm rounds {rounds} out of 1..={BFP16_MAX_ROUNDS}"
        )));
    }
    if kc == 0 || nb == 0 || !ldy.is_multiple_of(2) || ldy < (BFP16_BLOCK_COLS as u32) * nb {
        return Err(NpuError::CompileFailed(format!(
            "invalid bfp16_gemm shape: rounds={rounds} kc={kc} nb={nb} ldy={ldy}"
        )));
    }
    let stream = kc > BFP16_KC_SINGLE;
    if stream && (!kc.is_multiple_of(4) || kc * rounds > 256) {
        return Err(NpuError::CompileFailed(format!(
            "streamed bfp16_gemm requires kc%4==0 and kc*rounds<=256 (got kc={kc}, rounds={rounds})"
        )));
    }
    let hybrid = !stream && kc <= BFP16_KC_DOUBLE;
    let two_panels = !stream && kc <= BFP16_KC_DOUBLE;
    let panel_words = kc * (BFP16_W_CHUNK_WORDS as u32);
    let slots = if (kc * rounds).is_multiple_of(8) {
        8
    } else {
        4
    };
    let w_half = BFP16_W_HALF_WORDS as u32;
    let w_chunk = BFP16_W_CHUNK_WORDS as u32;
    let x_blk = BFP16_X_BLOCK_WORDS as u32;

    let mut tx = NpuTxBuilder::new();
    for row in 2u32..6 {
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR, kc);
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR + 4, rounds * nb);
            tx.rtp_write(row, col, BFP16_CT_RTP_ADDR + 8, 0);
        }
    }

    for col in 0u32..(BFP16_COLUMNS as u32) {
        if stream {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_FREE,
                slots,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_LO,
                0,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_RING_HI,
                0,
            );
            let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[0] / 4;
            let it = mt_iter(slots, w_chunk);
            let fill = [
                w_chunk,
                base,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_FREE, 1, BFP16_MT_RING_LO, 1),
            ];
            let lo = [
                w_half,
                base,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_LO, 1, BFP16_MT_RING_HI, 1),
            ];
            let hi = [
                w_half,
                base + w_half,
                0,
                0,
                0,
                0,
                it,
                mt_lock_word(BFP16_MT_RING_HI, 1, BFP16_MT_RING_FREE, 1),
            ];
            for w in 0..8u32 {
                tx.rtp_write(
                    1,
                    col,
                    mt_bd_word(BFP16_MT_S2MM0_BD[0], w),
                    fill[w as usize],
                );
                tx.rtp_write(1, col, mt_bd_word(BFP16_MT_LO_BD[0], w), lo[w as usize]);
                tx.rtp_write(1, col, mt_bd_word(BFP16_MT_HI_BD[0], w), hi[w as usize]);
            }
            continue;
        }
        if hybrid {
            for b in 0..2usize {
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_CHUNK_LO[b],
                    0,
                );
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_CHUNK_HI[b],
                    0,
                );
                let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[b] / 4;
                let it = mt_iter(kc, w_chunk);
                let fill = [
                    w_chunk,
                    base,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_release_word(BFP16_MT_CHUNK_LO[b], 1),
                ];
                let lo = [
                    w_half,
                    base,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_lock_word(BFP16_MT_CHUNK_LO[b], 1, BFP16_MT_CHUNK_HI[b], 1),
                ];
                let hi = [
                    w_half,
                    base + w_half,
                    0,
                    0,
                    0,
                    0,
                    it,
                    mt_acquire_word(BFP16_MT_CHUNK_HI[b], 1),
                ];
                for w in 0..8u32 {
                    tx.rtp_write(
                        1,
                        col,
                        mt_bd_word(BFP16_MT_S2MM0_BD[b], w),
                        fill[w as usize],
                    );
                    tx.rtp_write(1, col, mt_bd_word(BFP16_MT_LO_BD[b], w), lo[w as usize]);
                    tx.rtp_write(1, col, mt_bd_word(BFP16_MT_HI_BD[b], w), hi[w as usize]);
                }
                if rounds > 1 {
                    for h in 0..2u32 {
                        let send = [
                            kc * w_half,
                            base + h * w_half,
                            mt_dim(584, 1),
                            mt_dim(4, 584),
                            mt_dim(kc, w_chunk),
                            0,
                            0,
                            1u32 << 31,
                        ];
                        let bd = if h != 0 {
                            BFP16_MT_HI_PANEL_BD[b]
                        } else {
                            BFP16_MT_LO_PANEL_BD[b]
                        };
                        for w in 0..8u32 {
                            tx.rtp_write(1, col, mt_bd_word(bd, w), send[w as usize]);
                        }
                    }
                }
            }
            continue;
        }
        let n_panels = if two_panels { 2 } else { 1 };
        for b in 0..n_panels {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_PANEL_PROD[b],
                2 * rounds,
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_LOCK_BASE + BFP16_MT_LOCK_STRIDE * BFP16_MT_PANEL_CONS[b],
                0,
            );
            let base = BFP16_MT_OWN_WORDS + BFP16_MT_PANEL_ADDR[b] / 4;
            let fill = [
                panel_words,
                base,
                0,
                0,
                0,
                0,
                0,
                mt_lock_word(
                    BFP16_MT_PANEL_PROD[b],
                    (2 * rounds) as i32,
                    BFP16_MT_PANEL_CONS[b],
                    (2 * rounds) as i32,
                ),
            ];
            for w in 0..8u32 {
                tx.rtp_write(
                    1,
                    col,
                    mt_bd_word(BFP16_MT_S2MM0_BD[b], w),
                    fill[w as usize],
                );
            }
            for h in 0..2u32 {
                let send = [
                    kc * w_half,
                    base + h * w_half,
                    mt_dim(584, 1),
                    mt_dim(4, 584),
                    mt_dim(kc, w_chunk),
                    0,
                    0,
                    mt_lock_word(BFP16_MT_PANEL_CONS[b], 1, BFP16_MT_PANEL_PROD[b], 1),
                ];
                let bd = if h != 0 {
                    BFP16_MT_HI_BD[b]
                } else {
                    BFP16_MT_LO_BD[b]
                };
                for w in 0..8u32 {
                    tx.rtp_write(1, col, mt_bd_word(bd, w), send[w as usize]);
                }
            }
        }
    }

    for j in 0..nb {
        let b = if two_panels { (j & 1) as usize } else { 0 };
        let o = (j & 1) * 4;
        let fills = if stream {
            kc * rounds
        } else if hybrid {
            kc
        } else {
            1
        };
        let sends = if stream {
            kc * rounds
        } else if hybrid {
            kc
        } else {
            rounds
        };
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.rtp_write(
                1,
                col,
                BFP16_MT_S2MM0_QUEUE,
                ((fills - 1) << 16) | BFP16_MT_S2MM0_BD[b],
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_MM2S0_QUEUE,
                ((sends - 1) << 16) | BFP16_MT_LO_BD[b],
            );
            tx.rtp_write(
                1,
                col,
                BFP16_MT_MM2S1_QUEUE,
                ((sends - 1) << 16) | BFP16_MT_HI_BD[b],
            );
            if hybrid && rounds > 1 {
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_MM2S0_QUEUE,
                    ((rounds - 2) << 16) | BFP16_MT_LO_PANEL_BD[b],
                );
                tx.rtp_write(
                    1,
                    col,
                    BFP16_MT_MM2S1_QUEUE,
                    ((rounds - 2) << 16) | BFP16_MT_HI_PANEL_BD[b],
                );
            }
        }
        for col in 0u32..(BFP16_COLUMNS as u32) {
            tx.dma_memcpy_nd(
                2,
                true,
                col,
                o,
                0,
                (j * (BFP16_COLUMNS as u32) + col) * panel_words,
                [if stream { rounds } else { 1 }, 1, 1, panel_words],
                [0, 0, 0, 1],
                None,
                false,
                0x0E,
            );
            tx.dma_memcpy_nd(
                0,
                false,
                col,
                2 + o,
                0,
                (j * (BFP16_BLOCK_COLS as u32) + 128 * col) / 2,
                [rounds, 1, BFP16_ROUND_ROWS as u32, 64],
                [128 * ldy, 0, ldy / 2, 1],
                None,
                true,
                0x02,
            );
        }
        for r in 0u32..(BFP16_CORE_ROWS as u32) {
            tx.dma_memcpy_nd(
                1,
                true,
                r,
                1 + o,
                1,
                4 * r * kc * x_blk,
                [rounds, kc, 4, x_blk],
                [16 * kc * x_blk, x_blk, kc * x_blk, 1],
                None,
                false,
                0x02,
            );
        }
        if j > 0 {
            for col in 0u32..(BFP16_COLUMNS as u32) {
                tx.dma_wait_s2mm(col, 0);
            }
        }
    }
    for col in 0u32..(BFP16_COLUMNS as u32) {
        tx.dma_wait_s2mm(col, 0);
    }
    Ok(tx.finish())
}

// ---------------------------------------------------------------------------
// Dynamic dlopen XRT Bridge + AmdXrtGemmExecutor (zero hard link)
// ---------------------------------------------------------------------------

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappedBoKind {
    DmaBuf,
    HostRegister,
    PinnedHipStage,
}

#[cfg(any(test, target_os = "linux"))]
#[inline]
pub const fn bfp16_k_pad(cols: usize) -> usize {
    if cols > 3072 {
        cols.div_ceil(512) * 512
    } else {
        cols.div_ceil(128) * 128
    }
}

#[cfg(any(test, target_os = "linux"))]
#[inline]
pub fn bfp16_max_chunk_rows(k_pad: usize) -> usize {
    let kc = (k_pad / 128) as u32;
    if k_pad > 3072 {
        ((256 / kc.max(1)) as usize).clamp(1, BFP16_MAX_ROUNDS) * BFP16_ROUND_ROWS
    } else {
        BFP16_MAX_ROUNDS * BFP16_ROUND_ROWS
    }
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub fn bfp16_chunk_m_pad(batch: usize, max_chunk_rows: usize) -> usize {
    let rounded = batch.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
    max_chunk_rows.min(rounded)
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub const fn mapped_bo_is_valid_for(
    dev_ptr: u64,
    mapped_bytes: usize,
    kind: MappedBoKind,
    cached_host_ptr: usize,
    current_host_ptr: usize,
    needed_bytes: usize,
) -> bool {
    if dev_ptr == 0 || needed_bytes == 0 || mapped_bytes < needed_bytes {
        return false;
    }
    match kind {
        MappedBoKind::DmaBuf => true,
        MappedBoKind::HostRegister => cached_host_ptr == current_host_ptr,
        MappedBoKind::PinnedHipStage => cached_host_ptr != 0,
    }
}

#[cfg(any(test, all(target_os = "linux", feature = "hip")))]
#[inline]
pub fn outlier_stats_rejected(counts: [u32; 4]) -> bool {
    counts[2] > 0
        || (counts[1] > 0 && (counts[0] as f32) > BFP16_MAX_CLIPPED_RATIO * (counts[1] as f32))
}

#[cfg(target_os = "linux")]
pub mod linux_xrt {
    use std::ffi::{CString, c_char, c_int, c_uint, c_void};
    use std::path::Path;
    #[cfg(feature = "hip")]
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::npu::backend::GemmExecutor;
    use crate::npu::error::{NpuError, Result};
    use dubu_core::core::DType;

    use super::{
        BFP16_ROUND_ROWS, bf16_to_f32, bfp16_w_bytes, bfp16_x_bytes, find_xdna_gemm_xclbin,
        find_xdna_xclbin_dir, find_xrt_bridge_lib, gen_bfp16_gemm_seq, pack_w_bfp16_from_kn_f16,
        pack_x_bfp16_from_f32,
    };

    #[cfg(feature = "hip")]
    #[inline]
    fn npu_profile_enabled() -> bool {
        crate::npu::backend::npu_profile_enabled()
    }

    type FnOpen = unsafe extern "C" fn(c_uint, *const c_char, *const c_char) -> *mut c_void;
    type FnClose = unsafe extern "C" fn(*mut c_void);
    type FnGroupId = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnBoAlloc = unsafe extern "C" fn(*mut c_void, usize, c_int) -> *mut c_void;
    type FnBoMap = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
    type FnBoExport = unsafe extern "C" fn(*mut c_void) -> c_int;
    type FnBoSync = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
    type FnBoFree = unsafe extern "C" fn(*mut c_void);
    type FnRunGemm = unsafe extern "C" fn(
        *mut c_void,
        u64,
        *const u32,
        usize,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        u32,
    ) -> c_int;

    struct XrtBridgeFns {
        _lib: *mut c_void,
        open: FnOpen,
        close: FnClose,
        group_id: FnGroupId,
        bo_alloc: FnBoAlloc,
        bo_map: FnBoMap,
        bo_export: FnBoExport,
        bo_sync: FnBoSync,
        bo_free: FnBoFree,
        run_gemm: FnRunGemm,
    }

    // SAFETY: Function pointers come from an immutable dlopen handle never closed for process life.
    unsafe impl Send for XrtBridgeFns {}
    unsafe impl Sync for XrtBridgeFns {}

    unsafe fn load_sym<T: Copy>(lib: *mut c_void, name: &str) -> Result<T> {
        let cname = CString::new(name)
            .map_err(|e| NpuError::RuntimeLoad(format!("invalid symbol name {name}: {e}")))?;
        let sym = unsafe { libc::dlsym(lib, cname.as_ptr()) };
        if sym.is_null() {
            return Err(NpuError::RuntimeLoad(format!(
                "dlsym({name}) returned null"
            )));
        }
        Ok(unsafe { core::mem::transmute_copy(&sym) })
    }

    impl XrtBridgeFns {
        fn load(path: &Path) -> Result<Self> {
            let cpath = CString::new(path.to_string_lossy().as_bytes())
                .map_err(|e| NpuError::RuntimeLoad(format!("invalid bridge path: {e}")))?;
            let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
            if lib.is_null() {
                let err = unsafe { libc::dlerror() };
                let msg = if err.is_null() {
                    "unknown dlopen error".to_owned()
                } else {
                    unsafe { std::ffi::CStr::from_ptr(err) }
                        .to_string_lossy()
                        .into_owned()
                };
                return Err(NpuError::RuntimeLoad(format!(
                    "dlopen {}: {msg}",
                    path.display()
                )));
            }
            Ok(Self {
                _lib: lib,
                open: unsafe { load_sym(lib, "dubu_xrt_open")? },
                close: unsafe { load_sym(lib, "dubu_xrt_close")? },
                group_id: unsafe { load_sym(lib, "dubu_xrt_group_id")? },
                bo_alloc: unsafe { load_sym(lib, "dubu_xrt_bo_alloc")? },
                bo_map: unsafe { load_sym(lib, "dubu_xrt_bo_map")? },
                bo_export: unsafe { load_sym(lib, "dubu_xrt_bo_export_dmabuf")? },
                bo_sync: unsafe { load_sym(lib, "dubu_xrt_bo_sync")? },
                bo_free: unsafe { load_sym(lib, "dubu_xrt_bo_free")? },
                run_gemm: unsafe { load_sym(lib, "dubu_xrt_run_gemm")? },
            })
        }
    }

    /// Persistent HIP mapping of an XDNA 2 XRT buffer object (`dma-buf` import preferred,
    /// `hipHostRegister(MAPPED)` fallback, or coherent `hipHostMalloc(MAPPED | COHERENT)` staging
    /// buffer when XRT `VM_PFNMAP` BOs reject direct import/registration). Freed or unregistered
    /// only on BO resize or drop.
    #[cfg(feature = "hip")]
    struct MappedBo {
        dev_ptr: u64,
        mapped_bytes: usize,
        kind: super::MappedBoKind,
        ext_mem: dubu_kernels::kernels::hiprtc::ffi::HipExternalMemory,
        /// `HostRegister`: registered XRT BO host VA.
        /// `PinnedHipStage`: `hipHostMalloc`-allocated coherent pinned host staging VA.
        /// `DmaBuf`: null.
        host_ptr: *mut c_void,
        free_fn: Option<
            unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
        >,
        host_free_fn: Option<
            unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
        >,
        destroy_ext_fn: Option<
            unsafe extern "C" fn(
                dubu_kernels::kernels::hiprtc::ffi::HipExternalMemory,
            ) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
        >,
        unreg_fn: Option<
            unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
        >,
    }

    #[cfg(feature = "hip")]
    // SAFETY: Owned exclusively inside `XrtExecState` under `AmdXrtGemmExecutor`'s `Mutex`,
    // and always dropped before releasing the backing XRT BO.
    unsafe impl Send for MappedBo {}

    #[cfg(feature = "hip")]
    impl MappedBo {
        fn is_valid_for(&self, current_host_ptr: *const u8, needed_bytes: usize) -> bool {
            super::mapped_bo_is_valid_for(
                self.dev_ptr,
                self.mapped_bytes,
                self.kind,
                self.host_ptr as usize,
                current_host_ptr as usize,
                needed_bytes,
            )
        }

        fn stage_host_ptr(&self) -> Option<*mut u8> {
            if self.kind == super::MappedBoKind::PinnedHipStage && !self.host_ptr.is_null() {
                Some(self.host_ptr.cast::<u8>())
            } else {
                None
            }
        }

        fn log_once(flag: &AtomicBool, msg: impl FnOnce() -> String) {
            if !flag.swap(true, Ordering::Relaxed) {
                let text = msg();
                tracing::debug!(target: "dubu::npu::xdna2", "{text}");
                if npu_profile_enabled() {
                    eprintln!("[dubu-npu-profile] xdna2 {text}");
                }
            }
        }

        fn try_map(
            api: &dubu_kernels::kernels::hiprtc::ffi::HipApi,
            fns: &XrtBridgeFns,
            bo: &BoSlot,
            bytes: usize,
        ) -> Option<Self> {
            use dubu_kernels::kernels::hiprtc::ffi;
            static LOG_EXPORT_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_IMPORT_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_EXT_MAP_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_REG_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_REG_DPTR_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_MALLOC_COH_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_MALLOC_FAIL: AtomicBool = AtomicBool::new(false);
            static LOG_MALLOC_DPTR_FAIL: AtomicBool = AtomicBool::new(false);

            if bo.handle.is_null() || bo.ptr.is_null() || bytes == 0 || bytes > bo.cap {
                return None;
            }
            if let (Some(import_fn), Some(map_fn), Some(destroy_fn)) = (
                api.hip_import_external_memory,
                api.hip_external_memory_get_mapped_buffer,
                api.hip_destroy_external_memory,
            ) {
                let fd = unsafe { (fns.bo_export)(bo.handle) };
                if fd >= 0 {
                    let hdesc = ffi::HipExternalMemoryHandleDesc {
                        handle_type: ffi::HIP_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD,
                        fd,
                        size: bytes as u64,
                        flags: 0,
                    };
                    let mut ext: ffi::HipExternalMemory = std::ptr::null_mut();
                    let rc = unsafe { import_fn(&raw mut ext, &raw const hdesc) };
                    if rc == ffi::HIP_SUCCESS && !ext.is_null() {
                        let bdesc = ffi::HipExternalMemoryBufferDesc {
                            offset: 0,
                            size: bytes as u64,
                            flags: 0,
                        };
                        let mut dptr: *mut c_void = std::ptr::null_mut();
                        let rc2 = unsafe { map_fn(&raw mut dptr, ext, &raw const bdesc) };
                        if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                            return Some(Self {
                                dev_ptr: dptr as u64,
                                mapped_bytes: bytes,
                                kind: super::MappedBoKind::DmaBuf,
                                ext_mem: ext,
                                host_ptr: std::ptr::null_mut(),
                                free_fn: Some(api.hip_free),
                                host_free_fn: None,
                                destroy_ext_fn: Some(destroy_fn),
                                unreg_fn: None,
                            });
                        }
                        Self::log_once(&LOG_EXT_MAP_FAIL, || {
                            format!(
                                "hipExternalMemoryGetMappedBuffer(bytes={bytes}) failed: {}",
                                api.hip_err_str(rc2)
                            )
                        });
                        unsafe {
                            let _ = destroy_fn(ext);
                        }
                    } else {
                        Self::log_once(&LOG_IMPORT_FAIL, || {
                            format!(
                                "hipImportExternalMemory(fd={fd}, bytes={bytes}) failed: {}",
                                api.hip_err_str(rc)
                            )
                        });
                        // `hipImportExternalMemory` takes ownership of `fd` only on success.
                        unsafe { libc::close(fd) };
                    }
                } else {
                    Self::log_once(&LOG_EXPORT_FAIL, || {
                        format!("dubu_xrt_bo_export_dmabuf(bytes={bytes}) failed: fd={fd}")
                    });
                }
            }
            if let (Some(reg_fn), Some(get_dev_fn)) =
                (api.hip_host_register, api.hip_host_get_device_pointer)
            {
                let rc = unsafe { reg_fn(bo.ptr.cast(), bytes, ffi::HIP_HOST_REGISTER_MAPPED) };
                if rc == ffi::HIP_SUCCESS {
                    let mut dptr: *mut c_void = std::ptr::null_mut();
                    let rc2 = unsafe { get_dev_fn(&raw mut dptr, bo.ptr.cast(), 0) };
                    if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                        return Some(Self {
                            dev_ptr: dptr as u64,
                            mapped_bytes: bytes,
                            kind: super::MappedBoKind::HostRegister,
                            ext_mem: std::ptr::null_mut(),
                            host_ptr: bo.ptr.cast(),
                            free_fn: None,
                            host_free_fn: None,
                            destroy_ext_fn: None,
                            unreg_fn: api.hip_host_unregister,
                        });
                    }
                    Self::log_once(&LOG_REG_DPTR_FAIL, || {
                        format!(
                            "hipHostGetDevicePointer(bo.ptr, bytes={bytes}) failed: {}",
                            api.hip_err_str(rc2)
                        )
                    });
                    if let Some(unreg_fn) = api.hip_host_unregister {
                        unsafe {
                            let _ = unreg_fn(bo.ptr.cast());
                        }
                    }
                } else {
                    Self::log_once(&LOG_REG_FAIL, || {
                        format!(
                            "hipHostRegister(bo.ptr, bytes={bytes}, MAPPED) failed: {}",
                            api.hip_err_str(rc)
                        )
                    });
                }
            }
            if let (Some(malloc_fn), Some(get_dev_fn), Some(host_free_fn)) = (
                api.hip_host_malloc,
                api.hip_host_get_device_pointer,
                api.hip_host_free,
            ) {
                let mut hptr: *mut c_void = std::ptr::null_mut();
                let flags_coh = ffi::HIP_HOST_MALLOC_MAPPED | ffi::HIP_HOST_MALLOC_COHERENT;
                let mut rc = unsafe { malloc_fn(&raw mut hptr, bytes, flags_coh) };
                if rc != ffi::HIP_SUCCESS || hptr.is_null() {
                    Self::log_once(&LOG_MALLOC_COH_FAIL, || {
                        format!(
                            "hipHostMalloc(bytes={bytes}, MAPPED|COHERENT) failed: {}; falling back to MAPPED",
                            api.hip_err_str(rc)
                        )
                    });
                    hptr = std::ptr::null_mut();
                    rc = unsafe { malloc_fn(&raw mut hptr, bytes, ffi::HIP_HOST_MALLOC_MAPPED) };
                }
                if rc == ffi::HIP_SUCCESS && !hptr.is_null() {
                    let mut dptr: *mut c_void = std::ptr::null_mut();
                    let rc2 = unsafe { get_dev_fn(&raw mut dptr, hptr, 0) };
                    if rc2 == ffi::HIP_SUCCESS && !dptr.is_null() {
                        return Some(Self {
                            dev_ptr: dptr as u64,
                            mapped_bytes: bytes,
                            kind: super::MappedBoKind::PinnedHipStage,
                            ext_mem: std::ptr::null_mut(),
                            host_ptr: hptr,
                            free_fn: None,
                            host_free_fn: Some(host_free_fn),
                            destroy_ext_fn: None,
                            unreg_fn: None,
                        });
                    }
                    Self::log_once(&LOG_MALLOC_DPTR_FAIL, || {
                        format!(
                            "hipHostGetDevicePointer(hipHostMalloc, bytes={bytes}) failed: {}",
                            api.hip_err_str(rc2)
                        )
                    });
                    unsafe {
                        let _ = host_free_fn(hptr);
                    }
                } else {
                    Self::log_once(&LOG_MALLOC_FAIL, || {
                        format!(
                            "hipHostMalloc(bytes={bytes}, MAPPED) failed: {}",
                            api.hip_err_str(rc)
                        )
                    });
                }
            }
            None
        }
    }

    #[cfg(feature = "hip")]
    impl Drop for MappedBo {
        fn drop(&mut self) {
            match self.kind {
                super::MappedBoKind::DmaBuf => {
                    if self.dev_ptr != 0
                        && let Some(free_fn) = self.free_fn
                    {
                        unsafe {
                            let _ = free_fn(self.dev_ptr as *mut c_void);
                        }
                        self.dev_ptr = 0;
                    }
                    if !self.ext_mem.is_null()
                        && let Some(destroy_fn) = self.destroy_ext_fn
                    {
                        unsafe {
                            let _ = destroy_fn(self.ext_mem);
                        }
                        self.ext_mem = std::ptr::null_mut();
                    }
                }
                super::MappedBoKind::HostRegister => {
                    if !self.host_ptr.is_null()
                        && let Some(unreg_fn) = self.unreg_fn
                    {
                        unsafe {
                            let _ = unreg_fn(self.host_ptr);
                        }
                        self.host_ptr = std::ptr::null_mut();
                    }
                }
                super::MappedBoKind::PinnedHipStage => {
                    if !self.host_ptr.is_null()
                        && let Some(host_free_fn) = self.host_free_fn
                    {
                        unsafe {
                            let _ = host_free_fn(self.host_ptr);
                        }
                        self.host_ptr = std::ptr::null_mut();
                    }
                    self.dev_ptr = 0;
                }
            }
        }
    }

    /// Persistent 16-byte pinned/mapped buffer for GPU-side `bfp16ebs8` outlier counters.
    /// Registered once with `hipHostRegister(MAPPED)` and zeroed before each pack launch.
    #[cfg(feature = "hip")]
    struct PersistentOutlierStats {
        buf: Box<[u32; 4]>,
        dev_ptr: u64,
        unreg_fn: Option<
            unsafe extern "C" fn(*mut c_void) -> dubu_kernels::kernels::hiprtc::ffi::HipError,
        >,
    }

    #[cfg(feature = "hip")]
    // SAFETY: Exclusively accessed under `AmdXrtGemmExecutor`'s `Mutex`; `Box<[u32; 4]>` heap
    // address stays fixed across moves and is unregistered before drop.
    unsafe impl Send for PersistentOutlierStats {}

    #[cfg(feature = "hip")]
    impl PersistentOutlierStats {
        fn try_new(api: &dubu_kernels::kernels::hiprtc::ffi::HipApi) -> Option<Self> {
            use dubu_kernels::kernels::hiprtc::ffi;
            let (reg_fn, get_dev_fn) = (api.hip_host_register?, api.hip_host_get_device_pointer?);
            let mut buf = Box::new([0u32; 4]);
            let host_ptr = buf.as_mut_ptr().cast::<c_void>();
            let bytes = core::mem::size_of::<[u32; 4]>();
            if unsafe { reg_fn(host_ptr, bytes, ffi::HIP_HOST_REGISTER_MAPPED) } != ffi::HIP_SUCCESS
            {
                return None;
            }
            let mut dptr: *mut c_void = std::ptr::null_mut();
            if unsafe { get_dev_fn(&raw mut dptr, host_ptr, 0) } != ffi::HIP_SUCCESS
                || dptr.is_null()
            {
                if let Some(unreg_fn) = api.hip_host_unregister {
                    unsafe {
                        let _ = unreg_fn(host_ptr);
                    }
                }
                return None;
            }
            Some(Self {
                buf,
                dev_ptr: dptr as u64,
                unreg_fn: api.hip_host_unregister,
            })
        }

        fn reset(&mut self) {
            let p = self.buf.as_mut_ptr();
            for i in 0..4 {
                unsafe { core::ptr::write_volatile(p.add(i), 0) };
            }
        }

        fn read(&self) -> [u32; 4] {
            let p = self.buf.as_ptr();
            unsafe {
                [
                    core::ptr::read_volatile(p),
                    core::ptr::read_volatile(p.add(1)),
                    core::ptr::read_volatile(p.add(2)),
                    core::ptr::read_volatile(p.add(3)),
                ]
            }
        }
    }

    #[cfg(feature = "hip")]
    impl Drop for PersistentOutlierStats {
        fn drop(&mut self) {
            if let Some(unreg_fn) = self.unreg_fn {
                unsafe {
                    let _ = unreg_fn(self.buf.as_mut_ptr().cast::<c_void>());
                }
            }
        }
    }

    struct BoSlot {
        handle: *mut c_void,
        ptr: *mut u8,
        cap: usize,
        #[cfg(feature = "hip")]
        mapped: Option<MappedBo>,
        #[cfg(feature = "hip")]
        map_failed_state: Option<(usize, u32)>,
    }

    impl BoSlot {
        const fn empty() -> Self {
            Self {
                handle: std::ptr::null_mut(),
                ptr: std::ptr::null_mut(),
                cap: 0,
                #[cfg(feature = "hip")]
                mapped: None,
                #[cfg(feature = "hip")]
                map_failed_state: None,
            }
        }

        fn clear(&mut self, fns: &XrtBridgeFns) {
            // Release HIP mapping/registration before freeing the backing XRT BO.
            #[cfg(feature = "hip")]
            {
                self.mapped = None;
                self.map_failed_state = None;
            }
            if !self.handle.is_null() {
                unsafe { (fns.bo_free)(self.handle) };
                self.handle = std::ptr::null_mut();
                self.ptr = std::ptr::null_mut();
                self.cap = 0;
            }
        }

        fn ensure(
            &mut self,
            fns: &XrtBridgeFns,
            ctx: *mut c_void,
            group_id: c_int,
            bytes: usize,
        ) -> Result<()> {
            if !self.handle.is_null() && self.cap >= bytes {
                return Ok(());
            }
            self.clear(fns);
            let h = unsafe { (fns.bo_alloc)(ctx, bytes, group_id) };
            if h.is_null() {
                return Err(NpuError::ExecutionFailed(format!(
                    "dubu_xrt_bo_alloc({bytes} B, grp={group_id}) failed"
                )));
            }
            let p = unsafe { (fns.bo_map)(h) } as *mut u8;
            if p.is_null() {
                unsafe { (fns.bo_free)(h) };
                return Err(NpuError::ExecutionFailed(
                    "dubu_xrt_bo_map returned null".into(),
                ));
            }
            self.handle = h;
            self.ptr = p;
            self.cap = bytes;
            Ok(())
        }

        #[cfg(feature = "hip")]
        fn ensure_hip_mapped(
            &mut self,
            api: &dubu_kernels::kernels::hiprtc::ffi::HipApi,
            fns: &XrtBridgeFns,
            needed_bytes: usize,
        ) -> Option<(u64, super::MappedBoKind, Option<*mut u8>)> {
            if let Some(m) = self.mapped.as_ref()
                && m.is_valid_for(self.ptr, needed_bytes)
            {
                return Some((m.dev_ptr, m.kind, m.stage_host_ptr()));
            }
            // Drop any undersized or stale mapping before re-mapping the full BO capacity.
            self.mapped = None;
            let map_bytes = self.cap.max(needed_bytes);
            if let Some((failed_bytes, skips)) = self.map_failed_state.as_mut()
                && *failed_bytes == map_bytes
                && *skips < 64
            {
                *skips += 1;
                return None;
            }
            let Some(m) = MappedBo::try_map(api, fns, self, map_bytes) else {
                self.map_failed_state = Some((map_bytes, 0));
                return None;
            };
            self.map_failed_state = None;
            let res = (m.dev_ptr, m.kind, m.stage_host_ptr());
            self.mapped = Some(m);
            Some(res)
        }
    }

    struct XrtExecState {
        fns: Arc<XrtBridgeFns>,
        ctx: *mut c_void,
        grp_y: c_int,
        grp_x: c_int,
        grp_w: c_int,
        bo_y: BoSlot,
        bo_x: BoSlot,
        bo_w: BoSlot,
        #[cfg(feature = "hip")]
        outlier_stats: Option<PersistentOutlierStats>,
        #[cfg(feature = "hip")]
        outlier_stats_init_attempted: bool,
        // Bounded LRU cache of pre-packed bfp16ebs8 weight BOs sized from `max_npu_ram_bytes`.
        w_cache: Vec<(u64, BoSlot)>,
        w_cache_bytes: usize,
        art_cache: crate::npu::ArtifactCache,
        art_cache_misses: std::collections::HashSet<u64>,
        // Cached instruction sequences keyed by (rounds, kc, nb, ldy).
        instr_cache: std::collections::HashMap<u64, Vec<u32>>,
    }

    impl XrtExecState {
        fn get_or_pack_weight_bo(
            &mut self,
            w_kn_f16: &[u16],
            cols: usize,
            rows: usize,
            k_pad: usize,
            n_pad: usize,
            w_bytes: usize,
            w_key: u64,
        ) -> Result<*mut c_void> {
            let fns = Arc::clone(&self.fns);
            let ctx = self.ctx;
            let grp_w = self.grp_w;
            const MAX_CACHE_ENTRIES: usize = 512;
            let max_cache_bytes = crate::npu::backend::max_npu_ram_bytes_hint();

            if let Some(pos) = self.w_cache.iter().position(|(k, _)| *k == w_key) {
                let entry = self.w_cache.remove(pos);
                let h = entry.1.handle;
                self.w_cache.push(entry);
                return Ok(h);
            }
            if w_bytes <= max_cache_bytes {
                while !self.w_cache.is_empty()
                    && (self.w_cache.len() >= MAX_CACHE_ENTRIES
                        || self.w_cache_bytes + w_bytes > max_cache_bytes)
                {
                    let (_, mut ev) = self.w_cache.remove(0);
                    self.w_cache_bytes = self.w_cache_bytes.saturating_sub(ev.cap);
                    ev.clear(&fns);
                }
                let mut slot = BoSlot::empty();
                slot.ensure(&fns, ctx, grp_w, w_bytes)?;
                let w_slice = unsafe { core::slice::from_raw_parts_mut(slot.ptr, w_bytes) };
                let art_key = AmdXrtGemmExecutor::packed_w_cache_key(w_key, k_pad, n_pad);
                let loaded_from_disk = if self.art_cache_misses.contains(&w_key) {
                    false
                } else if let Ok(Some(hit)) = self.art_cache.get(&art_key)
                    && hit.payload.len() == w_bytes
                {
                    w_slice.copy_from_slice(&hit.payload);
                    true
                } else {
                    self.art_cache_misses.insert(w_key);
                    false
                };
                if !loaded_from_disk {
                    pack_w_bfp16_from_kn_f16(w_slice, w_kn_f16, cols, rows, k_pad, n_pad);
                    // Avoid synchronous disk `put` (`sync_all` + dir scan) under the executor mutex
                    // on large hot prefill matrices; keep disk persistence only for small <= 16 MiB weights.
                    if w_bytes <= 16 * 1024 * 1024 {
                        let _ = self.art_cache.put(&crate::npu::CompiledArtifact {
                            key: art_key,
                            payload: w_slice.to_vec(),
                        });
                        self.art_cache_misses.remove(&w_key);
                    }
                }
                let rc_w = unsafe { (fns.bo_sync)(slot.handle, 1) };
                if rc_w != 0 {
                    slot.clear(&fns);
                    return Err(NpuError::ExecutionFailed(format!(
                        "XDNA2 W sync_to_device failed ({rc_w})"
                    )));
                }
                let h = slot.handle;
                self.w_cache_bytes += slot.cap;
                self.w_cache.push((w_key, slot));
                return Ok(h);
            }
            self.bo_w.ensure(&fns, ctx, grp_w, w_bytes)?;
            let w_slice = unsafe { core::slice::from_raw_parts_mut(self.bo_w.ptr, w_bytes) };
            pack_w_bfp16_from_kn_f16(w_slice, w_kn_f16, cols, rows, k_pad, n_pad);
            let rc_w = unsafe { (fns.bo_sync)(self.bo_w.handle, 1) };
            if rc_w != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 W sync_to_device failed ({rc_w})"
                )));
            }
            Ok(self.bo_w.handle)
        }
    }

    // SAFETY: Protected exclusively by Mutex inside AmdXrtGemmExecutor.
    unsafe impl Send for XrtExecState {}

    impl Drop for XrtExecState {
        fn drop(&mut self) {
            #[cfg(feature = "hip")]
            {
                self.outlier_stats = None;
            }
            for (_, slot) in &mut self.w_cache {
                slot.clear(&self.fns);
            }
            for slot in [&mut self.bo_y, &mut self.bo_x, &mut self.bo_w] {
                slot.clear(&self.fns);
            }
            if !self.ctx.is_null() {
                unsafe { (self.fns.close)(self.ctx) };
                self.ctx = std::ptr::null_mut();
            }
        }
    }

    /// Real AMD XDNA 2 (`AIE2P`) `GemmExecutor` backed by XRT 2.21+ via dynamic `dlopen`
    /// of `libdubu_xrt_bridge.so` (zero hard link in `dubu`).
    pub struct AmdXrtGemmExecutor {
        state: Mutex<XrtExecState>,
        xclbin_path: std::path::PathBuf,
        #[cfg(feature = "hip")]
        interop_logged: AtomicBool,
        zero_copy_ops: AtomicU64,
        pack_us: AtomicU64,
        exec_us: AtomicU64,
        unpack_us: AtomicU64,
    }

    impl AmdXrtGemmExecutor {
        pub fn try_new(xclbin_path: &Path, bridge_path: &Path) -> Result<Self> {
            Self::try_new_with_index(0, xclbin_path, bridge_path, "MLIR_AIE")
        }

        pub fn try_new_with_index(
            dev_index: u32,
            xclbin_path: &Path,
            bridge_path: &Path,
            kernel_name: &str,
        ) -> Result<Self> {
            let fns = Arc::new(XrtBridgeFns::load(bridge_path)?);
            let cxcl = CString::new(xclbin_path.to_string_lossy().as_bytes())
                .map_err(|e| NpuError::RuntimeLoad(format!("invalid xclbin path: {e}")))?;
            let ck = CString::new(kernel_name)
                .map_err(|e| NpuError::RuntimeLoad(format!("invalid kernel name: {e}")))?;
            let ctx = unsafe { (fns.open)(dev_index, cxcl.as_ptr(), ck.as_ptr()) };
            if ctx.is_null() {
                return Err(NpuError::RuntimeLoad(format!(
                    "dubu_xrt_open(dev={dev_index}, {}) failed (check memlock limit / accel permissions)",
                    xclbin_path.display()
                )));
            }
            let grp_y = unsafe { (fns.group_id)(ctx, 0) };
            let grp_x = unsafe { (fns.group_id)(ctx, 1) };
            let grp_w = unsafe { (fns.group_id)(ctx, 2) };
            Ok(Self {
                state: Mutex::new(XrtExecState {
                    fns,
                    ctx,
                    grp_y,
                    grp_x,
                    grp_w,
                    bo_y: BoSlot::empty(),
                    bo_x: BoSlot::empty(),
                    bo_w: BoSlot::empty(),
                    #[cfg(feature = "hip")]
                    outlier_stats: None,
                    #[cfg(feature = "hip")]
                    outlier_stats_init_attempted: false,
                    w_cache: Vec::new(),
                    w_cache_bytes: 0,
                    art_cache: crate::npu::ArtifactCache::new(
                        crate::npu::ArtifactCache::default_cache_dir(),
                    ),
                    art_cache_misses: std::collections::HashSet::new(),
                    instr_cache: std::collections::HashMap::new(),
                }),
                xclbin_path: xclbin_path.to_path_buf(),
                #[cfg(feature = "hip")]
                interop_logged: AtomicBool::new(false),
                zero_copy_ops: AtomicU64::new(0),
                pack_us: AtomicU64::new(0),
                exec_us: AtomicU64::new(0),
                unpack_us: AtomicU64::new(0),
            })
        }

        /// Return cumulative zero-copy `(ops, pack_us, exec_us, unpack_us)` timings.
        pub fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
            (
                self.zero_copy_ops.load(Ordering::Relaxed),
                self.pack_us.load(Ordering::Relaxed),
                self.exec_us.load(Ordering::Relaxed),
                self.unpack_us.load(Ordering::Relaxed),
            )
        }

        pub fn try_new_default() -> Option<Self> {
            let dir = find_xdna_xclbin_dir()?;
            let xclbin = find_xdna_gemm_xclbin(&dir)?;
            let bridge = find_xrt_bridge_lib(Some(&dir))?;
            match Self::try_new(&xclbin, &bridge) {
                Ok(exec) => Some(exec),
                Err(e) => {
                    tracing::warn!(error = %e, "failed to initialize AMD XDNA2 XRT executor");
                    None
                }
            }
        }

        pub fn xclbin_path(&self) -> &Path {
            &self.xclbin_path
        }

        /// Probe whether a BO can be imported into ROCm HIP via `hipImportExternalMemory`
        /// (preferred zero-copy `dma-buf` path), mapped via `hipHostRegister(MAPPED)`, or staged
        /// through persistent coherent `hipHostMalloc(MAPPED | COHERENT)`.
        /// Returns `"dmabuf"`, `"host_mapped"`, `"hip_pinned_stage"`, or `"host_copy"`.
        #[cfg(not(feature = "hip"))]
        pub fn probe_hip_interop_mode(&self, _bytes: usize) -> &'static str {
            "host_copy"
        }

        /// Probe whether a BO can be imported into ROCm HIP via `hipImportExternalMemory`
        /// (preferred zero-copy `dma-buf` path), mapped via `hipHostRegister(MAPPED)`, or staged
        /// through persistent coherent `hipHostMalloc(MAPPED | COHERENT)`.
        /// Returns `"dmabuf"`, `"host_mapped"`, `"hip_pinned_stage"`, or `"host_copy"`.
        #[cfg(feature = "hip")]
        pub fn probe_hip_interop_mode(&self, bytes: usize) -> &'static str {
            let Some(api) = dubu_kernels::kernels::hiprtc::ffi::get_api() else {
                return "host_copy";
            };
            let Ok(mut st) = self.state.lock() else {
                return "host_copy";
            };
            let fns = Arc::clone(&st.fns);
            let ctx = st.ctx;
            let grp = st.grp_x;
            let sz = bytes.max(4096);
            if st.bo_x.ensure(&fns, ctx, grp, sz).is_err() {
                return "host_copy";
            }
            match st.bo_x.ensure_hip_mapped(api, &fns, sz) {
                Some((_, super::MappedBoKind::DmaBuf, _)) => "dmabuf",
                Some((_, super::MappedBoKind::HostRegister, _)) => "host_mapped",
                Some((_, super::MappedBoKind::PinnedHipStage, _)) => "hip_pinned_stage",
                None => "host_copy",
            }
        }

        fn packed_w_cache_key(w_key: u64, k_pad: usize, n_pad: usize) -> crate::npu::ArtifactKey {
            crate::npu::ArtifactKey {
                model_sha256: format!("xdna2_w_{w_key:016x}"),
                hw_fingerprint: "amd-xdna2-aie2p".to_owned(),
                shape_bucket: format!("k{k_pad}_n{n_pad}"),
                quant_tag: "bfp16ebs8".to_owned(),
            }
        }

        /// Export the X BO as a Linux `dma-buf` fd (returns `fd >= 0` for ROCm HIP interop check).
        pub fn test_export_dmabuf(&self, bytes: usize) -> Result<i32> {
            let mut st = self
                .state
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
            let fns = Arc::clone(&st.fns);
            let ctx = st.ctx;
            let grp = st.grp_x;
            st.bo_x.ensure(&fns, ctx, grp, bytes.max(4096))?;
            let fd = unsafe { (fns.bo_export)(st.bo_x.handle) };
            if fd < 0 {
                return Err(NpuError::ExecutionFailed(
                    "dubu_xrt_bo_export_dmabuf failed".into(),
                ));
            }
            Ok(fd)
        }

        fn shape_key(rounds: u32, kc: u32, nb: u32, ldy: u32) -> u64 {
            ((rounds as u64) << 48) | ((kc as u64) << 32) | ((nb as u64) << 16) | (ldy as u64)
        }

        fn outlier_guard_enabled() -> bool {
            static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            *ENABLED.get_or_init(|| std::env::var_os("DUBU_XDNA_DISABLE_OUTLIER_GUARD").is_none())
        }

        fn weight_key(w: &[u16], cols: usize, rows: usize) -> u64 {
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            let mix = |h: &mut u64, v: u64| {
                *h ^= v;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            };
            mix(&mut h, cols as u64);
            mix(&mut h, rows as u64);
            let n = w.len();
            if n > 0 {
                // Content-only deterministic sample hash (no ASLR pointer!) so disk cache hits across runs.
                let step = (n / 64).max(1);
                let mut i = 0;
                while i < n {
                    mix(&mut h, w[i] as u64);
                    i += step;
                }
                mix(&mut h, w[n - 1] as u64);
            }
            h
        }

        fn exec_f32_kn_f16(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            if batch == 0 || cols == 0 || rows == 0 {
                return Ok(Vec::new());
            }
            if x_f32.len() != batch * cols || w_kn_f16.len() != cols * rows {
                return Err(NpuError::ExecutionFailed(
                    "XDNA2 GEMM buffer size mismatch".into(),
                ));
            }
            if Self::outlier_guard_enabled() {
                super::check_bfp16_activation_range(x_f32)?;
            }
            let k_pad = super::bfp16_k_pad(cols);
            let n_pad = rows.div_ceil(1024) * 1024;
            let kc = (k_pad / 128) as u32;
            let nb = (n_pad / 1024) as u32;
            let ldy = n_pad as u32;

            let max_chunk_rows = super::bfp16_max_chunk_rows(k_pad);

            let mut st = self
                .state
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
            let fns = Arc::clone(&st.fns);
            let ctx = st.ctx;
            let grp_x = st.grp_x;
            let grp_y = st.grp_y;

            let w_bytes = bfp16_w_bytes(n_pad, k_pad);
            let w_key = Self::weight_key(w_kn_f16, cols, rows);
            let w_handle =
                st.get_or_pack_weight_bo(w_kn_f16, cols, rows, k_pad, n_pad, w_bytes, w_key)?;

            let mut out = vec![0.0f32; batch * rows];
            let mut m_off = 0usize;
            while m_off < batch {
                let m_cur = (batch - m_off).min(max_chunk_rows);
                let m_pad = m_cur.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
                let rounds = (m_pad / BFP16_ROUND_ROWS) as u32;
                let x_bytes = bfp16_x_bytes(m_pad, k_pad);
                let y_bytes = m_pad * n_pad * 2;
                st.bo_x.ensure(&fns, ctx, grp_x, x_bytes)?;
                st.bo_y.ensure(&fns, ctx, grp_y, y_bytes)?;

                let x_slice = unsafe { core::slice::from_raw_parts_mut(st.bo_x.ptr, x_bytes) };
                pack_x_bfp16_from_f32(
                    x_slice,
                    &x_f32[m_off * cols..(m_off + m_cur) * cols],
                    m_cur,
                    cols,
                    m_pad,
                    k_pad,
                );
                let rc_x = unsafe { (fns.bo_sync)(st.bo_x.handle, 1) };
                if rc_x != 0 {
                    return Err(NpuError::ExecutionFailed(format!(
                        "XDNA2 X sync_to_device failed ({rc_x})"
                    )));
                }

                let key = Self::shape_key(rounds, kc, nb, ldy);
                let (instr_ptr, instr_len) = {
                    let instr = match st.instr_cache.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?)
                        }
                    };
                    (instr.as_ptr(), instr.len())
                };
                let rc = unsafe {
                    (fns.run_gemm)(
                        ctx,
                        key,
                        instr_ptr,
                        instr_len,
                        st.bo_y.handle,
                        st.bo_x.handle,
                        w_handle,
                        10_000,
                    )
                };
                if rc != 0 {
                    return Err(NpuError::ExecutionFailed(format!(
                        "XDNA2 dubu_xrt_run_gemm([{m_cur}x{cols}x{rows}]) failed ({rc})"
                    )));
                }
                let rc_y1 = unsafe { (fns.bo_sync)(st.bo_y.handle, 0) };
                if rc_y1 != 0 {
                    return Err(NpuError::ExecutionFailed(format!(
                        "XDNA2 Y sync_from_device failed ({rc_y1})"
                    )));
                }
                let y_bf16 = unsafe {
                    core::slice::from_raw_parts(st.bo_y.ptr as *const u16, m_pad * n_pad)
                };
                for r in 0..m_cur {
                    let src_row = &y_bf16[r * n_pad..r * n_pad + rows];
                    let dst_row = &mut out[(m_off + r) * rows..(m_off + r + 1) * rows];
                    for (d, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                        *d = bf16_to_f32(b);
                    }
                }
                m_off += m_cur;
            }
            Ok(out)
        }

        /// Zero-copy GPU-buffer XDNA 2 GEMM path using HIP `dma-buf` import (preferred),
        /// `hipHostRegister(MAPPED)` fallback, or persistent coherent `hipHostMalloc` staging so
        /// the GPU packs `x -> bfp16ebs8` and unpacks `bo_y -> out` across single or multi-chunk
        /// batches with zero host `read_f32`/`create_f32` round-trips.
        #[cfg(feature = "hip")]
        #[allow(clippy::too_many_arguments)]
        pub fn try_exec_hip_buffers(
            &self,
            dev: &dubu_kernels::kernels::Device,
            x: &dubu_kernels::kernels::GpuBuffer,
            out: &dubu_kernels::kernels::GpuBuffer,
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<bool> {
            use dubu_kernels::kernels::hiprtc::{
                ffi, try_xdna_pack_x_f32_to_bfp16ebs8_offset, try_xdna_unpack_y_bf16_to_f32_offset,
            };
            if batch == 0 || cols == 0 || rows == 0 || dev.profile.backend_name != "rocm-hip" {
                return Ok(false);
            }
            let (Some(x_elems), Some(out_elems), Some(w_elems)) = (
                batch.checked_mul(cols),
                batch.checked_mul(rows),
                cols.checked_mul(rows),
            ) else {
                return Ok(false);
            };
            if x.dtype != DType::F32
                || out.dtype != DType::F32
                || x.len < x_elems
                || out.len < out_elems
                || w_kn_f16.len() != w_elems
            {
                return Ok(false);
            }
            let k_pad = super::bfp16_k_pad(cols);
            let n_pad = rows.div_ceil(1024) * 1024;
            let kc = (k_pad / 128) as u32;
            let nb = (n_pad / 1024) as u32;
            let ldy = n_pad as u32;
            let max_chunk_rows = super::bfp16_max_chunk_rows(k_pad);
            let Some(api) = ffi::get_api() else {
                return Ok(false);
            };
            let chunk_m_pad = super::bfp16_chunk_m_pad(batch, max_chunk_rows);
            let x_bytes = bfp16_x_bytes(chunk_m_pad, k_pad);
            let y_bytes = chunk_m_pad * n_pad * 2;
            let w_bytes = bfp16_w_bytes(n_pad, k_pad);
            let w_key = Self::weight_key(w_kn_f16, cols, rows);

            let mut st = self
                .state
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
            let fns = Arc::clone(&st.fns);
            let ctx = st.ctx;
            let (grp_x, grp_y) = (st.grp_x, st.grp_y);

            st.bo_x.ensure(&fns, ctx, grp_x, x_bytes)?;
            st.bo_y.ensure(&fns, ctx, grp_y, y_bytes)?;

            let Some((x_dptr, x_kind, x_stage_ptr)) = st.bo_x.ensure_hip_mapped(api, &fns, x_bytes)
            else {
                return Ok(false);
            };
            let Some((y_dptr, y_kind, y_stage_ptr)) = st.bo_y.ensure_hip_mapped(api, &fns, y_bytes)
            else {
                return Ok(false);
            };
            let interop_mode = match (x_kind, y_kind) {
                (super::MappedBoKind::DmaBuf, super::MappedBoKind::DmaBuf) => "dmabuf",
                (super::MappedBoKind::HostRegister, super::MappedBoKind::HostRegister) => {
                    "host_register"
                }
                (super::MappedBoKind::PinnedHipStage, super::MappedBoKind::PinnedHipStage) => {
                    "hip_pinned_stage"
                }
                _ => "mixed",
            };
            if !self.interop_logged.swap(true, Ordering::AcqRel) {
                tracing::info!(
                    mode = interop_mode,
                    x_bytes,
                    y_bytes,
                    "XDNA2 HIP zero-copy interop active"
                );
                if npu_profile_enabled() {
                    eprintln!(
                        "[dubu-npu-profile] xdna2 interop_mode={interop_mode} x_bytes={x_bytes} y_bytes={y_bytes}"
                    );
                }
            }

            let check_outliers = Self::outlier_guard_enabled();
            if check_outliers && !st.outlier_stats_init_attempted {
                st.outlier_stats_init_attempted = true;
                st.outlier_stats = PersistentOutlierStats::try_new(api);
            }

            // Default to GPU-side `16_xdna_bfp16.hip` packing (beats D2H+CPU pack by 2.07-2.50x
            // on gpu02 at M=256); keep CPU AVX-512F direct pack available via DUBU_XDNA_CPU_PACK=1.
            let cpu_pack_opt_in = std::env::var_os("DUBU_XDNA_CPU_PACK").is_some_and(|v| v == "1");
            let cpu_x_direct = cpu_pack_opt_in
                && x_kind == super::MappedBoKind::PinnedHipStage
                && x_stage_ptr.is_some();
            let mut host_x_storage: Vec<f32> = Vec::new();
            if cpu_x_direct {
                host_x_storage.resize(batch * cols, 0.0);
                let dst_bytes = unsafe {
                    core::slice::from_raw_parts_mut(
                        host_x_storage.as_mut_ptr().cast::<u8>(),
                        host_x_storage.len() * core::mem::size_of::<f32>(),
                    )
                };
                if dev.read_bytes_into_slice(x, dst_bytes).is_err() {
                    return Ok(false);
                }
            }

            let mut w_handle: Option<*mut c_void> = None;
            let mut total_pack_us = 0u64;
            let mut total_copy_in_us = 0u64;
            let mut total_exec_us = 0u64;
            let mut total_copy_out_us = 0u64;
            let mut total_unpack_us = 0u64;
            let mut chunks = 0u64;

            let mut m0 = 0usize;
            while m0 < batch {
                let cm = (batch - m0).min(max_chunk_rows);
                let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
                let rounds = (cm_pad / BFP16_ROUND_ROWS) as u32;
                let chunk_x_bytes = bfp16_x_bytes(cm_pad, k_pad);
                let chunk_y_bytes = cm_pad * n_pad * 2;

                let (packed, outlier_rejected) = if cpu_x_direct {
                    if st.bo_x.ptr.is_null() || st.bo_x.cap < chunk_x_bytes {
                        return Ok(false);
                    }
                    let t_pack = std::time::Instant::now();
                    let chunk_x = &host_x_storage[m0 * cols..(m0 + cm) * cols];
                    // SAFETY: checked `!st.bo_x.ptr.is_null() && st.bo_x.cap >= chunk_x_bytes`
                    // under exclusive `state` mutex.
                    let dst =
                        unsafe { core::slice::from_raw_parts_mut(st.bo_x.ptr, chunk_x_bytes) };
                    let mut local_stats = [0u32; 4];
                    super::pack_x_bfp16_from_f32_with_stats(
                        dst,
                        chunk_x,
                        cm,
                        cols,
                        cm_pad,
                        k_pad,
                        check_outliers.then_some(&mut local_stats),
                    );
                    std::sync::atomic::fence(Ordering::Release);
                    total_pack_us += t_pack.elapsed().as_micros() as u64;
                    let rejected = check_outliers && super::outlier_stats_rejected(local_stats);
                    (true, rejected)
                } else {
                    let stats_dptr = if check_outliers {
                        if let Some(stats) = st.outlier_stats.as_mut() {
                            stats.reset();
                            stats.dev_ptr as usize
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    let t_pack = std::time::Instant::now();
                    let packed = try_xdna_pack_x_f32_to_bfp16ebs8_offset(
                        dev,
                        x,
                        x_dptr as usize,
                        cm,
                        cols,
                        cm_pad,
                        k_pad,
                        stats_dptr,
                        m0,
                    );
                    total_pack_us += t_pack.elapsed().as_micros() as u64;
                    let rejected = packed
                        && stats_dptr != 0
                        && st
                            .outlier_stats
                            .as_ref()
                            .is_some_and(|stats| super::outlier_stats_rejected(stats.read()));
                    (packed, rejected)
                };
                if !packed || outlier_rejected {
                    if outlier_rejected {
                        return Err(NpuError::ExecutionFailed(if cpu_x_direct {
                            "XDNA2 zero-copy bfp16ebs8 CPU outlier guard triggered".into()
                        } else {
                            "XDNA2 zero-copy bfp16ebs8 GPU outlier guard triggered".into()
                        }));
                    }
                    return Ok(false);
                }

                if !cpu_x_direct
                    && x_kind == super::MappedBoKind::PinnedHipStage
                    && let Some(stage_ptr) = x_stage_ptr
                {
                    let t_copy_in = std::time::Instant::now();
                    unsafe {
                        core::ptr::copy_nonoverlapping(stage_ptr, st.bo_x.ptr, chunk_x_bytes);
                    }
                    total_copy_in_us += t_copy_in.elapsed().as_micros() as u64;
                }

                // Lazily resolve packed W BO after chunk 0 passes outlier guard (cached across chunks).
                let cur_w_handle = if let Some(h) = w_handle {
                    h
                } else {
                    let Ok(h) = st
                        .get_or_pack_weight_bo(w_kn_f16, cols, rows, k_pad, n_pad, w_bytes, w_key)
                    else {
                        return Ok(false);
                    };
                    w_handle = Some(h);
                    h
                };

                let t_exec = std::time::Instant::now();
                let rc_x = unsafe { (fns.bo_sync)(st.bo_x.handle, 1) };
                if rc_x != 0 {
                    return Ok(false);
                }
                let key = Self::shape_key(rounds, kc, nb, ldy);
                let (instr_ptr, instr_len) = {
                    let instr = match st.instr_cache.entry(key) {
                        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?)
                        }
                    };
                    (instr.as_ptr(), instr.len())
                };
                let rc = unsafe {
                    (fns.run_gemm)(
                        ctx,
                        key,
                        instr_ptr,
                        instr_len,
                        st.bo_y.handle,
                        st.bo_x.handle,
                        cur_w_handle,
                        10_000,
                    )
                };
                let rc_y = if rc == 0 {
                    unsafe { (fns.bo_sync)(st.bo_y.handle, 0) }
                } else {
                    rc
                };
                total_exec_us += t_exec.elapsed().as_micros() as u64;
                if rc != 0 || rc_y != 0 {
                    return Ok(false);
                }

                if y_kind == super::MappedBoKind::PinnedHipStage
                    && let Some(stage_ptr) = y_stage_ptr
                {
                    let t_copy_out = std::time::Instant::now();
                    unsafe {
                        core::ptr::copy_nonoverlapping(st.bo_y.ptr, stage_ptr, chunk_y_bytes);
                    }
                    std::sync::atomic::fence(Ordering::Release);
                    total_copy_out_us += t_copy_out.elapsed().as_micros() as u64;
                }

                let t_unpack = std::time::Instant::now();
                let unpacked = try_xdna_unpack_y_bf16_to_f32_offset(
                    dev,
                    y_dptr as usize,
                    out,
                    cm,
                    rows,
                    n_pad,
                    m0,
                );
                total_unpack_us += t_unpack.elapsed().as_micros() as u64;
                if !unpacked {
                    return Ok(false);
                }

                chunks += 1;
                m0 += cm;
            }

            let pack_total_us = total_pack_us + total_copy_in_us;
            let unpack_total_us = total_copy_out_us + total_unpack_us;
            self.zero_copy_ops.fetch_add(1, Ordering::Relaxed);
            self.pack_us.fetch_add(pack_total_us, Ordering::Relaxed);
            self.exec_us.fetch_add(total_exec_us, Ordering::Relaxed);
            self.unpack_us.fetch_add(unpack_total_us, Ordering::Relaxed);
            if npu_profile_enabled() {
                eprintln!(
                    "[dubu-npu-profile] xdna2 mode={interop_mode} [{batch}x{cols}x{rows}] chunks={chunks} pack={total_pack_us}us copy_in={total_copy_in_us}us exec={total_exec_us}us copy_out={total_copy_out_us}us unpack={total_unpack_us}us total={}us",
                    pack_total_us + total_exec_us + unpack_total_us
                );
            }
            Ok(true)
        }

        /// Time raw warm kernel launches with pre-packed BOs (used by live calibration / bench).
        pub fn bench_prepacked_bfp16(
            &self,
            m_pad: usize,
            k_pad: usize,
            n_pad: usize,
            iters: usize,
        ) -> Result<(f64, f64)> {
            let rounds = (m_pad / BFP16_ROUND_ROWS) as u32;
            let kc = (k_pad / 128) as u32;
            let nb = (n_pad / 1024) as u32;
            let ldy = n_pad as u32;
            let instr = gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?;
            let key = Self::shape_key(rounds, kc, nb, ldy);
            let mut st = self
                .state
                .lock()
                .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
            let fns = Arc::clone(&st.fns);
            let ctx = st.ctx;
            let (gw, gx, gy) = (st.grp_w, st.grp_x, st.grp_y);
            st.bo_x.ensure(&fns, ctx, gx, bfp16_x_bytes(m_pad, k_pad))?;
            st.bo_w.ensure(&fns, ctx, gw, bfp16_w_bytes(n_pad, k_pad))?;
            st.bo_y.ensure(&fns, ctx, gy, m_pad * n_pad * 2)?;
            unsafe {
                (fns.bo_sync)(st.bo_x.handle, 1);
                (fns.bo_sync)(st.bo_w.handle, 1);
                (fns.bo_sync)(st.bo_y.handle, 1);
            }
            // Warmup (compiles/caches ELF inside bridge)
            let rc0 = unsafe {
                (fns.run_gemm)(
                    ctx,
                    key,
                    instr.as_ptr(),
                    instr.len(),
                    st.bo_y.handle,
                    st.bo_x.handle,
                    st.bo_w.handle,
                    10_000,
                )
            };
            if rc0 != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 warmup run failed ({rc0})"
                )));
            }
            let mut samples_us = Vec::with_capacity(iters.max(1));
            for _ in 0..iters.max(1) {
                let t0 = std::time::Instant::now();
                let rc = unsafe {
                    (fns.run_gemm)(
                        ctx,
                        key,
                        instr.as_ptr(),
                        instr.len(),
                        st.bo_y.handle,
                        st.bo_x.handle,
                        st.bo_w.handle,
                        10_000,
                    )
                };
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                if rc != 0 {
                    return Err(NpuError::ExecutionFailed(format!(
                        "XDNA2 bench run failed ({rc})"
                    )));
                }
                samples_us.push(dt);
            }
            samples_us.sort_by(f64::total_cmp);
            let med_us = samples_us[samples_us.len() / 2];
            let tflops = 2.0 * (m_pad as f64) * (n_pad as f64) * (k_pad as f64) / (med_us * 1e6);
            Ok((med_us, tflops))
        }
    }

    impl GemmExecutor for AmdXrtGemmExecutor {
        fn name(&self) -> &'static str {
            "amd-xrt-xdna2-bfp16"
        }

        fn supports_dtype(&self, dtype: DType) -> bool {
            matches!(dtype, DType::BF16 | DType::F16 | DType::Q8_0 | DType::Q4_0)
        }

        fn supports_f16_gemm(&self) -> bool {
            true
        }

        #[cfg(feature = "hip")]
        fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
            AmdXrtGemmExecutor::zero_copy_profile(self)
        }

        #[cfg(feature = "hip")]
        fn try_gemm_gpu_buffers(
            &self,
            dev: &dubu_kernels::kernels::Device,
            x: &dubu_kernels::kernels::GpuBuffer,
            out: &dubu_kernels::kernels::GpuBuffer,
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Option<bool> {
            match self.try_exec_hip_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
                Ok(ran) => Some(ran),
                Err(_) => Some(false),
            }
        }

        #[cfg(feature = "hip")]
        fn try_gemm_gpu_buffers_ex(
            &self,
            dev: &dubu_kernels::kernels::Device,
            x: &dubu_kernels::kernels::GpuBuffer,
            out: &dubu_kernels::kernels::GpuBuffer,
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> crate::npu::backend::ZeroCopyGemmStatus {
            match self.try_exec_hip_buffers(dev, x, out, w_kn_f16, batch, cols, rows) {
                Ok(true) => crate::npu::backend::ZeroCopyGemmStatus::Executed,
                Ok(false) => crate::npu::backend::ZeroCopyGemmStatus::Unavailable,
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("outlier guard") || msg.contains("bfp16ebs8") {
                        crate::npu::backend::ZeroCopyGemmStatus::NumericalDecline
                    } else {
                        crate::npu::backend::ZeroCopyGemmStatus::Unavailable
                    }
                }
            }
        }

        fn gemm_f16(
            &self,
            x_f16: &[u16],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<u16>> {
            let x_f32: Vec<f32> = x_f16
                .iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect();
            let y_f32 = self.exec_f32_kn_f16(&x_f32, w_kn_f16, batch, cols, rows)?;
            Ok(y_f32
                .into_iter()
                .map(|v| half::f16::from_f32(v).to_bits())
                .collect())
        }

        fn gemm_f32_with_f16_weights(
            &self,
            x_f32: &[f32],
            w_kn_f16: &[u16],
            batch: usize,
            cols: usize,
            rows: usize,
        ) -> Result<Vec<f32>> {
            self.exec_f32_kn_f16(x_f32, w_kn_f16, batch, cols, rows)
        }

        fn gemm_q8_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            qs_row_stride_u32: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            let blocks = cols / 32;
            let mut w_kn_f16 = vec![0u16; cols * rows];
            for r in 0..rows {
                for b in 0..blocks {
                    let s_word = scales_u32[r * scales_per_row_u32 + b / 2];
                    let scale_bits = if b % 2 == 0 {
                        (s_word & 0xFFFF) as u16
                    } else {
                        (s_word >> 16) as u16
                    };
                    let scale = half::f16::from_bits(scale_bits).to_f32();
                    let q_base = r * qs_row_stride_u32 + b * 8;
                    for wi in 0..8 {
                        let w = qs_u32[q_base + wi];
                        for bi in 0..4 {
                            let q = ((w >> (bi * 8)) & 0xFF) as u8 as i8 as f32;
                            let k = b * 32 + wi * 4 + bi;
                            w_kn_f16[k * rows + r] = half::f16::from_f32(q * scale).to_bits();
                        }
                    }
                }
            }
            self.exec_f32_kn_f16(x_f32, &w_kn_f16, batch, cols, rows)
        }

        fn gemm_q4_0_soa(
            &self,
            qs_u32: &[u32],
            scales_u32: &[u32],
            x_f32: &[f32],
            batch: usize,
            rows: usize,
            cols: usize,
            scales_per_row_u32: usize,
        ) -> Result<Vec<f32>> {
            let blocks = cols / 32;
            let mut w_kn_f16 = vec![0u16; cols * rows];
            for r in 0..rows {
                for b in 0..blocks {
                    let s_word = scales_u32[r * scales_per_row_u32 + b / 2];
                    let scale_bits = if b % 2 == 0 {
                        (s_word & 0xFFFF) as u16
                    } else {
                        (s_word >> 16) as u16
                    };
                    let scale = half::f16::from_bits(scale_bits).to_f32();
                    let q_base = r * (blocks * 4) + b * 4;
                    for wi in 0..4 {
                        let w = qs_u32[q_base + wi];
                        for bi in 0..4 {
                            let byte = ((w >> (bi * 8)) & 0xFF) as i32;
                            let lo = ((byte & 0x0F) - 8) as f32 * scale;
                            let hi = ((byte >> 4) - 8) as f32 * scale;
                            let k_lo = b * 32 + wi * 4 + bi;
                            let k_hi = k_lo + 16;
                            w_kn_f16[k_lo * rows + r] = half::f16::from_f32(lo).to_bits();
                            w_kn_f16[k_hi * rows + r] = half::f16::from_f32(hi).to_bits();
                        }
                    }
                }
            }
            self.exec_f32_kn_f16(x_f32, &w_kn_f16, batch, cols, rows)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_xclbin_header_and_rejects_bad_magic() {
        let mut buf = vec![0u8; 512];
        buf[0..8].copy_from_slice(XCLBIN_MAGIC);
        buf[328..336].copy_from_slice(&(512u64).to_le_bytes());
        buf[344..352].copy_from_slice(&(12345u64).to_le_bytes());
        buf[448..452].copy_from_slice(&(4u32).to_le_bytes());

        let parsed = parse_xclbin_header(&buf).unwrap();
        assert_eq!(parsed.length, 512);
        assert_eq!(parsed.num_sections, 4);
        assert_eq!(parsed.feature_rom_time_stamp, 12345);

        buf[0] = b'Z';
        assert!(matches!(
            parse_xclbin_header(&buf),
            Err(NpuError::CompileFailed(_))
        ));
    }

    #[test]
    fn amdxdna_ioctl_encoding_and_uapi_sizes_match_kernel_header() {
        assert_eq!(drm_iowr(AMDXDNA_CREATE_HWCTX_NR, 24), 0xC018_6440);
        assert_eq!(
            core::mem::size_of::<AmdXdnaGetInfo>(),
            16,
            "amdxdna_drm_get_info size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaAieMetadata>(),
            64,
            "amdxdna_drm_query_aie_metadata size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaClockMetadata>(),
            48,
            "amdxdna_drm_query_clock_metadata size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaFirmwareVersion>(),
            16,
            "amdxdna_drm_query_firmware_version size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaResourceInfo>(),
            40,
            "amdxdna_drm_get_resource_info size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaCreateBo>(),
            32,
            "amdxdna_drm_create_bo size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaGetBoInfo>(),
            48,
            "amdxdna_drm_get_bo_info size"
        );
        assert_eq!(
            core::mem::size_of::<AmdXdnaWaitCmd>(),
            16,
            "amdxdna_drm_wait_cmd size"
        );
        assert_eq!(
            drm_iow(AMDXDNA_WAIT_CMD_NR, core::mem::size_of::<AmdXdnaWaitCmd>()),
            0x4010_6449
        );
    }

    #[test]
    fn bfp16ebs8_codec_and_tx_sizes_match_fastflowlm() {
        let mut vals = [0u16; 8];
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = f32_to_bf16_rne(((i as f32) - 3.5) * 0.25);
        }
        let mut blk = [0u8; 9];
        encode_bfp16_block(&mut blk, &vals);
        let dec = decode_bfp16_block(&blk);
        for i in 0..8 {
            let err = (dec[i] - bf16_to_f32(vals[i])).abs();
            assert!(err < 0.02, "bfp16ebs8 lane {i} err={err}");
        }

        // Exact byte/op counts verified against live ROCm/FastFlowLM seq_gen.hpp on gpu02:
        let s1 = gen_bfp16_gemm_seq(1, 8, 1, 1024).unwrap();
        assert_eq!(s1[0], 0x0604_0100);
        assert_eq!(s1[1], 0x0000_0108);
        assert_eq!(s1[2], 612);
        assert_eq!(s1.len() * 4, 15_632);

        let s2 = gen_bfp16_gemm_seq(4, 8, 4, 4096).unwrap();
        assert_eq!(s2[2], 1232);
        assert_eq!(s2.len() * 4, 33_296);

        // Stream mode (K > 3072): 4096 = 32 * 128
        let s3 = gen_bfp16_gemm_seq(1, 32, 1, 1024).unwrap();
        assert!(s3[2] > 0 && s3.len() * 4 == s3[3] as usize);
    }

    #[test]
    fn bfp16ebs8_outlier_guard_checks_non_finite_and_block_clipping() {
        assert!(check_bfp16_activation_range(&[]).is_ok());

        let normal: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        assert!(check_bfp16_activation_range(&normal).is_ok());

        let mut bad_nan = normal.clone();
        bad_nan[7] = f32::NAN;
        assert!(check_bfp16_activation_range(&bad_nan).is_err());

        let mut bad_inf = normal.clone();
        bad_inf[15] = f32::INFINITY;
        assert!(check_bfp16_activation_range(&bad_inf).is_err());

        // Heavy outlier clipping (>2% of nonzero lanes below block_max/128) triggers GPU fallback.
        let mut clipped = vec![0.1f32; 64];
        for i in (0..64).step_by(8) {
            clipped[i] = 512.0;
        }
        assert!(check_bfp16_activation_range(&clipped).is_err());

        // Isolated outlier affecting <2% of lanes still passes.
        let mut sparse = vec![1.0f32; 512];
        sparse[0] = 512.0;
        assert!(check_bfp16_activation_range(&sparse).is_ok());
    }

    #[test]
    fn mapped_bo_and_outlier_stats_cache_invariants() {
        // dma-buf mapping is reusable across same or smaller sizes and invalidated on grow or null dptr.
        assert!(mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::DmaBuf,
            0,
            0x2000,
            1024
        ));
        assert!(mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::DmaBuf,
            0,
            0x2000,
            4096
        ));
        assert!(!mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::DmaBuf,
            0,
            0x2000,
            8192
        ));
        assert!(!mapped_bo_is_valid_for(
            0,
            4096,
            MappedBoKind::DmaBuf,
            0,
            0x2000,
            1024
        ));
        assert!(!mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::DmaBuf,
            0,
            0x2000,
            0
        ));

        // host_register mapping additionally requires the exact same host pointer.
        assert!(mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::HostRegister,
            0x2000,
            0x2000,
            4096
        ));
        assert!(!mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::HostRegister,
            0x2000,
            0x3000,
            4096
        ));

        // hip_pinned_stage mapping requires a non-null staging host pointer and ignores XRT BO host pointer.
        assert!(mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::PinnedHipStage,
            0x4000,
            0x2000,
            4096
        ));
        assert!(mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::PinnedHipStage,
            0x4000,
            0x3000,
            2048
        ));
        assert!(!mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::PinnedHipStage,
            0,
            0x2000,
            1024
        ));
        assert!(!mapped_bo_is_valid_for(
            0x1000,
            4096,
            MappedBoKind::PinnedHipStage,
            0x4000,
            0x2000,
            8192
        ));
        assert!(!mapped_bo_is_valid_for(
            0,
            4096,
            MappedBoKind::PinnedHipStage,
            0x4000,
            0x2000,
            1024
        ));

        // Persistent outlier-stats buffer is 16 bytes and matches BFP16_MAX_CLIPPED_RATIO.
        assert_eq!(core::mem::size_of::<[u32; 4]>(), 16);
        assert!(core::mem::align_of::<[u32; 4]>() >= 4);
        assert!(!outlier_stats_rejected([0, 0, 0, 0]));
        assert!(!outlier_stats_rejected([1, 100, 0, 0]));
        assert!(outlier_stats_rejected([3, 100, 0, 0]));
        assert!(outlier_stats_rejected([0, 100, 1, 0]));
    }

    #[test]
    fn multi_chunk_tiling_arithmetic_and_bounds() {
        let collect_chunks = |batch: usize, max_chunk_rows: usize| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let mut m0 = 0usize;
            while m0 < batch {
                let cm = (batch - m0).min(max_chunk_rows);
                out.push((m0, cm));
                m0 += cm;
            }
            out
        };

        // batch=256, cols=4096 -> k_pad=4096, max_chunk_rows=2048; with cap 64 -> 4 chunks of 64.
        let kp_4096 = bfp16_k_pad(4096);
        assert_eq!(kp_4096, 4096);
        let max_4096 = bfp16_max_chunk_rows(kp_4096);
        assert_eq!(max_4096, 2048);
        assert_eq!(bfp16_chunk_m_pad(256, max_4096), 256);
        assert_eq!(
            collect_chunks(256, 64),
            vec![(0, 64), (64, 64), (128, 64), (192, 64)]
        );

        // batch=140, cols=5376 -> k_pad=5632, max_chunk_rows=1280, single rounded chunk of 256.
        let kp_5376 = bfp16_k_pad(5376);
        assert_eq!(kp_5376, 5632);
        let max_5376 = bfp16_max_chunk_rows(kp_5376);
        assert_eq!(max_5376, 1280);
        let pad_140 = bfp16_chunk_m_pad(140, max_5376);
        assert_eq!(pad_140, 256);
        let chunks_140 = collect_chunks(140, max_5376);
        assert_eq!(chunks_140, vec![(0, 140)]);
        assert!(chunks_140.iter().all(|&(_, cm)| cm <= max_5376));

        // Multi-chunk streamed shape: batch=2048, cols=5376 -> [0..1280], [1280..2048].
        let pad_2048 = bfp16_chunk_m_pad(2048, max_5376);
        assert_eq!(pad_2048, 1280);
        let chunks_2048 = collect_chunks(2048, max_5376);
        assert_eq!(chunks_2048, vec![(0, 1280), (1280, 768)]);
        assert_eq!(chunks_2048.iter().map(|&(_, cm)| cm).sum::<usize>(), 2048);
        for &(_, cm) in &chunks_2048 {
            let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
            assert!(cm <= max_5376);
            assert!(cm_pad <= pad_2048);
        }

        // Multi-chunk hybrid shape: batch=16384, cols=1024 -> max_chunk_rows=7936 -> 3 chunks.
        let kp_1024 = bfp16_k_pad(1024);
        let max_1024 = bfp16_max_chunk_rows(kp_1024);
        assert_eq!(max_1024, BFP16_MAX_ROUNDS * BFP16_ROUND_ROWS);
        let pad_16384 = bfp16_chunk_m_pad(16384, max_1024);
        let chunks_16384 = collect_chunks(16384, max_1024);
        assert_eq!(chunks_16384, vec![(0, 7936), (7936, 7936), (15872, 512)]);
        for &(_, cm) in &chunks_16384 {
            let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
            assert!(cm_pad <= pad_16384);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn amd_xdna2_live_xrt_gemm_and_hip_overlap_when_staged() {
        use crate::npu::backend::GemmExecutor;
        if std::env::var_os("DUBU_XDNA_XCLBIN_DIR").is_none()
            && std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_none()
        {
            return;
        }
        let Some(exec) = linux_xrt::AmdXrtGemmExecutor::try_new_default() else {
            if std::env::var_os("DUBU_REQUIRE_XDNA_TESTS").is_some() {
                panic!("DUBU_REQUIRE_XDNA_TESTS=1 but AmdXrtGemmExecutor failed to initialize");
            }
            return;
        };

        // 1. Verify live /dev/accel/accel0 telemetry + dma-buf export
        let xdna_dev =
            linux_xdna::AmdXdnaDevice::open(std::path::Path::new("/dev/accel/accel0")).unwrap();
        let sum = xdna_dev.query_summary().unwrap();
        let dmabuf_fd = exec.test_export_dmabuf(4096).unwrap();
        assert!(dmabuf_fd >= 0);
        unsafe { libc::close(dmabuf_fd) };
        eprintln!(
            "AMD XDNA2 LIVE: {}x{} AIE{}.{} FW={}.{}.{}.{} max_clk={}MHz max_tops={} dmabuf_fd=OK xclbin={}",
            sum.aie_cols,
            sum.aie_core_rows,
            sum.aie_version.0,
            sum.aie_version.1,
            sum.firmware_version.0,
            sum.firmware_version.1,
            sum.firmware_version.2,
            sum.firmware_version.3,
            sum.npu_clk_max_mhz,
            sum.npu_tops_max,
            exec.xclbin_path().display()
        );

        // 2. End-to-end GemmExecutor::gemm_f32_with_f16_weights parity vs FP64 reference
        // covering hybrid (kc<=12), single-panel (12<kc<=24), stream (kc>24), nb>1, non-aligned m/k/n,
        // and cached-W reuse without Y zero-fill.
        for (m, k, n) in [
            (22usize, 1024usize, 1024usize),
            (22, 1024, 2048),
            (22, 2048, 1024),
            (22, 4096, 1024),
            (22, 5376, 2048),
            (64, 5376, 5376),
            (256, 1024, 1024),
        ] {
            let x_f32: Vec<f32> = (0..m * k)
                .map(|i| ((i as f32) * 0.017).sin() * 0.5)
                .collect();
            let w_kn_f16: Vec<u16> = (0..k * n)
                .map(|i| half::f16::from_f32(((i as f32) * 0.013).cos() * 0.25).to_bits())
                .collect();
            let y_npu = exec
                .gemm_f32_with_f16_weights(&x_f32, &w_kn_f16, m, k, n)
                .unwrap();
            assert_eq!(y_npu.len(), m * n);
            assert!(y_npu.iter().all(|v| v.is_finite()));
            let mut max_err = 0.0f64;
            let mut max_abs_y = 0.0f64;
            let m_chk = m.min(8);
            let n_chk = [0usize, 1, 17, 127, 128, 1023, 1024, 1025, n - 1];
            for mi in 0..m_chk {
                for &ni in &n_chk {
                    if ni >= n {
                        continue;
                    }
                    let mut acc = 0.0f64;
                    for ki in 0..k {
                        acc += (x_f32[mi * k + ki] as f64)
                            * (half::f16::from_bits(w_kn_f16[ki * n + ni]).to_f32() as f64);
                    }
                    max_abs_y = max_abs_y.max(acc.abs());
                    let d = (y_npu[mi * n + ni] as f64 - acc).abs();
                    if d > max_err {
                        max_err = d;
                    }
                }
            }
            let tol = 0.25 + 0.05 * max_abs_y;
            eprintln!(
                "AMD XDNA2 parity [{m}x{k}x{n}]: max_err_vs_f64={max_err:.6} max_abs_y={max_abs_y:.4} tol={tol:.4}"
            );
            // Also run a second call hitting the cached-W BO path with different X.
            let x2: Vec<f32> = x_f32.iter().map(|v| -0.5 * v).collect();
            let y2 = exec
                .gemm_f32_with_f16_weights(&x2, &w_kn_f16, m, k, n)
                .unwrap();
            let mut max_cache_err = 0.0f64;
            for mi in 0..m_chk {
                for &ni in &n_chk {
                    if ni >= n {
                        continue;
                    }
                    let d = (y2[mi * n + ni] + 0.5 * y_npu[mi * n + ni]).abs() as f64;
                    if d > max_cache_err {
                        max_cache_err = d;
                    }
                }
            }
            eprintln!("AMD XDNA2 cache-hit [{m}x{k}x{n}]: max_diff_neg_half={max_cache_err:.6}");
            assert!(
                max_err < tol,
                "XDNA2 GEMM [{m}x{k}x{n}] max_err_vs_f64={max_err} >= tol={tol}"
            );
            assert!(
                max_cache_err < 0.05,
                "XDNA2 cached-W [{m}x{k}x{n}] max_diff_neg_half={max_cache_err}"
            );
        }

        // 3. Raw pre-packed steady-state TFLOPS across 3 canonical shapes
        for (mp, kp, np) in [(256, 1024, 1024), (1024, 1024, 4096), (4096, 1024, 4096)] {
            let (us, tf) = exec.bench_prepacked_bfp16(mp, kp, np, 20).unwrap();
            eprintln!("AMD XDNA2 prepacked [{mp}x{kp}x{np}]: med={us:.1} us ({tf:.2} TFLOPS)");
        }

        // 4. Concurrent GPU (ROCm HIP) || NPU (XDNA 2) overlap benchmark
        #[cfg(feature = "hip")]
        if let Some(dev) = dubu_models::models::diffusion::gpu_ops::try_test_device() {
            let (gm, gk, gn) = (1024usize, 1024usize, 4096usize);
            let gx = dev.create_f32(&vec![0.1f32; gm * gk]);
            let gw = dev.create_f32(&vec![0.05f32; gn * gk]);
            let gy = dev.empty_f32(gm * gn);
            // Warmup GPU
            dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
            let _ = cubecl::future::block_on(dev.client.sync());

            let t_gpu = std::time::Instant::now();
            for _ in 0..4 {
                dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
            }
            let _ = cubecl::future::block_on(dev.client.sync());
            let gpu_ms = t_gpu.elapsed().as_secs_f64() * 1e3;

            let (npu_us, _) = exec.bench_prepacked_bfp16(4096, 1024, 4096, 8).unwrap();
            let npu_ms = npu_us * 8.0 / 1e3;

            let t_par = std::time::Instant::now();
            let par_res = std::thread::scope(|s| {
                let n_handle = s.spawn(|| exec.bench_prepacked_bfp16(4096, 1024, 4096, 8));
                for _ in 0..4 {
                    dubu_kernels::kernels::gemm::gemm_f32(&dev, &gw, &gx, &gy, gm, gn, gk);
                }
                let _ = cubecl::future::block_on(dev.client.sync());
                n_handle.join().unwrap()
            });
            let wall_ms = t_par.elapsed().as_secs_f64() * 1e3;
            par_res.unwrap();
            let overlap_saved_ms = (gpu_ms + npu_ms - wall_ms).max(0.0);
            let seq_ms = gpu_ms + npu_ms;
            eprintln!(
                "CONCURRENT HIP || XDNA2: gpu_only={gpu_ms:.2}ms npu_only={npu_ms:.2}ms seq={seq_ms:.2}ms parallel_wall={wall_ms:.2}ms saved={overlap_saved_ms:.2}ms ({:.2}x)",
                seq_ms / wall_ms.max(1e-6)
            );
        }
    }

    #[test]
    fn pack_x_bfp16_with_stats_matches_base_packer_and_sanitizes_nonfinite() {
        let (m, k) = (17usize, 133usize);
        let m_pad = m.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
        let k_pad = bfp16_k_pad(k);
        let bytes = bfp16_x_bytes(m_pad, k_pad);

        let mut x = vec![0.0f32; m * k];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (((i * 37 + 11) % 251) as f32 - 125.0) * 0.015;
        }
        let mut ref_buf = vec![0u8; bytes];
        let mut got_buf = vec![0u8; bytes];
        let mut stats = [0u32; 4];
        pack_x_bfp16_from_f32(&mut ref_buf, &x, m, k, m_pad, k_pad);
        pack_x_bfp16_from_f32_with_stats(&mut got_buf, &x, m, k, m_pad, k_pad, Some(&mut stats));
        assert_eq!(got_buf, ref_buf);
        assert!(stats[1] > 0);
        assert_eq!(stats[2], 0);
        assert!(!outlier_stats_rejected(stats));

        x[0] = f32::NAN;
        x[129] = f32::INFINITY;
        let mut nf_stats = [0u32; 4];
        pack_x_bfp16_from_f32_with_stats(&mut got_buf, &x, m, k, m_pad, k_pad, Some(&mut nf_stats));
        assert_eq!(nf_stats[2], 2);
        assert!(outlier_stats_rejected(nf_stats));
    }
}
