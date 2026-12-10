use crate::error::{NpuError, Result};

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

/// Compute Linux `_IOC(dir, 'd', nr, size)` request number for `amdxdna` driver ioctls.
pub const fn drm_iowr(nr: u8, size: usize) -> u64 {
    let dir = 3u64; // _IOC_READ | _IOC_WRITE
    (dir << 30) | ((size as u64) << 16) | ((DRM_IOCTL_BASE as u64) << 8) | (nr as u64)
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
    // AXLF layout:
    //   0..8: magic ("xclbin2\0")
    //   ...
    //   328..336: m_header.m_length (u64 LE)
    //   336..344: m_header.m_timeStamp (u64 LE)
    //   344..352: m_header.m_featureRomTimeStamp (u64 LE)
    //   448..452: m_header.m_numSections (u32 LE)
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
    fn amdxdna_ioctl_encoding_matches_linux_drm_macros() {
        // _IOWR('d', 0x40, 24) -> 0xC018_6440
        assert_eq!(drm_iowr(AMDXDNA_CREATE_HWCTX_NR, 24), 0xC018_6440);
    }
}
