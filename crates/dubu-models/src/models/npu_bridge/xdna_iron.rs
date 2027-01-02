//! Pure-Rust AMD XDNA 2 IRON / `dma-buf` dispatch contract scaffold.

#![forbid(unsafe_code)]

/// Required alignment for XDNA `dma-buf` row strides.
pub const XDNA_DMABUF_ROW_ALIGN_BYTES: usize = 64;
/// Dynamic buffer page alignment for `dma-buf` allocations.
pub const XDNA_PAGE_ALIGN_BYTES: usize = 4096;
/// `bfp16ebs8` shared-exponent block size along K.
pub const XDNA_BFP16_BLOCK: u32 = 8;
/// Legacy canonical Strix Halo target identifier retained for callers.
pub const XDNA_SUPPORTED_GFX_TARGET: &str = "gfx1151";

/// Return `true` when `gfx_target` is an AMD APU generation with XDNA 2 / 3 SVA support
/// (`gfx115x`, `gfx116x`, `gfx120x`, or future `gfx11[5-9]x` / `gfx1[2-9]xx` families).
pub fn is_xdna_supported_gfx_target(gfx_target: &str) -> bool {
    let g = gfx_target.trim().to_ascii_lowercase();
    let Some(rest) = g.strip_prefix("gfx") else {
        return false;
    };
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() < 4 {
        return false;
    }
    let Ok(num) = digits.parse::<u32>() else {
        return false;
    };
    // RDNA 3.5+ APUs (gfx1150, gfx1151, gfx1152, gfx1153, gfx116x+) and RDNA 4+ (gfx120x+).
    // Exclude discrete gfx1100/gfx1101/gfx1102/gfx1103 without XDNA 2 SVA.
    num >= 1150
}

/// Return `true` when `npu_arch` identifies an XDNA 2+ / AIE2P+ generation.
pub fn is_xdna2_plus_arch(npu_arch: &str) -> bool {
    let arch = normalize_arch(npu_arch);
    arch.contains("xdna2")
        || arch.contains("xdna3")
        || arch.contains("aie2p")
        || arch.contains("aie3")
        || arch.contains("aie4")
}

/// Host NPU/GPU capability inputs checked before dispatch planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XdnaIronHardware {
    pub gfx_target: String,
    pub npu_arch: String,
    pub npu_present: bool,
    pub sva_available: bool,
}

impl XdnaIronHardware {
    /// Canonical Strix Halo `gfx1151` + XDNA 2 hardware descriptor.
    pub fn gfx1151_xdna2(sva_available: bool) -> Self {
        Self {
            gfx_target: XDNA_SUPPORTED_GFX_TARGET.to_owned(),
            npu_arch: "XDNA2".to_owned(),
            npu_present: true,
            sva_available,
        }
    }

    /// Construct hardware capability inputs directly from probed GPU target and NPU capability.
    pub fn from_probe(
        gfx_target: impl Into<String>,
        npu_arch: impl Into<String>,
        npu_present: bool,
        sva_available: bool,
    ) -> Self {
        Self {
            gfx_target: gfx_target.into(),
            npu_arch: npu_arch.into(),
            npu_present,
            sva_available,
        }
    }
}

/// Imported `dma-buf` descriptor for zero-copy GPU/NPU sharing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XdnaDmabufDescriptor {
    /// Linux `dma-buf` file descriptor (`>= 0`).
    pub fd: i32,
    /// Row stride in bytes (64-byte aligned).
    pub row_stride_bytes: usize,
    /// Number of rows described by the allocation.
    pub num_rows: u32,
    /// Allocated `dma-buf` size in bytes (page aligned).
    pub allocation_bytes: usize,
}

/// Tile dimensions for one XDNA 2 `bfp16ebs8` GEMM dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XdnaTileSpec {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
}

/// Explicit decline/fallback reason for XDNA 2 IRON dispatch validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum XdnaIronFallbackReason {
    HardwareUnavailable,
    UnsupportedGpuTarget,
    UnsupportedNpuGeneration,
    SvaUnavailable,
    OutlierGuardDeclined,
    InvalidDmabufFd {
        fd: i32,
    },
    InvalidRowCount {
        rows: u32,
    },
    MisalignedRowStride {
        stride_bytes: usize,
        alignment: usize,
    },
    MisalignedKBlock {
        axis: &'static str,
        value: u32,
        block: u32,
    },
    InvalidTileShape {
        reason: &'static str,
    },
    AllocationOverflow,
    AllocationNotPageAligned {
        bytes: usize,
        alignment: usize,
    },
    AllocationTooSmall {
        provided: usize,
        required: usize,
    },
}

impl XdnaIronFallbackReason {
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::HardwareUnavailable => "hardware_unavailable",
            Self::UnsupportedGpuTarget => "unsupported_gpu_target",
            Self::UnsupportedNpuGeneration => "unsupported_npu_generation",
            Self::SvaUnavailable => "sva_unavailable",
            Self::OutlierGuardDeclined => "outlier_guard_declined",
            Self::InvalidDmabufFd { .. } => "invalid_dmabuf_fd",
            Self::InvalidRowCount { .. } => "invalid_row_count",
            Self::MisalignedRowStride { .. } => "misaligned_row_stride",
            Self::MisalignedKBlock { .. } => "misaligned_k_block",
            Self::InvalidTileShape { .. } => "invalid_tile_shape",
            Self::AllocationOverflow => "allocation_overflow",
            Self::AllocationNotPageAligned { .. } => "allocation_not_page_aligned",
            Self::AllocationTooSmall { .. } => "allocation_too_small",
        }
    }

    /// Outlier guard declines skip the wasted GPU readback and fall back immediately.
    #[inline]
    pub const fn is_fast_skip(&self) -> bool {
        matches!(self, Self::OutlierGuardDeclined)
    }
}

/// Validated XDNA 2 IRON dispatch contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XdnaIronContract {
    pub gfx_target: String,
    pub npu_arch: String,
    pub dmabuf_fd: i32,
    pub row_stride_bytes: usize,
    pub num_rows: u32,
    pub required_allocation_bytes: usize,
    pub k: u32,
    pub tile_shape: [u32; 3],
    pub outlier_guard_passed: bool,
    pub zero_copy_dmabuf: bool,
}

fn normalize_arch(raw: &str) -> String {
    raw.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn align_up_page(bytes: usize) -> Option<usize> {
    bytes
        .checked_add(XDNA_PAGE_ALIGN_BYTES - 1)
        .map(|v| v & !(XDNA_PAGE_ALIGN_BYTES - 1))
}

/// Validate hardware, `dma-buf`, BFP16 block alignment, tiling, and outlier guard state.
pub fn validate_xdna_iron_dispatch(
    hardware: &XdnaIronHardware,
    descriptor: &XdnaDmabufDescriptor,
    tile: &XdnaTileSpec,
    outlier_guard_triggered: bool,
) -> Result<XdnaIronContract, XdnaIronFallbackReason> {
    if !hardware.npu_present {
        return Err(XdnaIronFallbackReason::HardwareUnavailable);
    }
    if !is_xdna_supported_gfx_target(&hardware.gfx_target) {
        return Err(XdnaIronFallbackReason::UnsupportedGpuTarget);
    }
    if !is_xdna2_plus_arch(&hardware.npu_arch) {
        return Err(XdnaIronFallbackReason::UnsupportedNpuGeneration);
    }
    if !hardware.sva_available {
        return Err(XdnaIronFallbackReason::SvaUnavailable);
    }
    if outlier_guard_triggered {
        return Err(XdnaIronFallbackReason::OutlierGuardDeclined);
    }
    if descriptor.fd < 0 {
        return Err(XdnaIronFallbackReason::InvalidDmabufFd { fd: descriptor.fd });
    }
    if descriptor.num_rows == 0 {
        return Err(XdnaIronFallbackReason::InvalidRowCount {
            rows: descriptor.num_rows,
        });
    }
    if descriptor.row_stride_bytes == 0
        || !descriptor
            .row_stride_bytes
            .is_multiple_of(XDNA_DMABUF_ROW_ALIGN_BYTES)
    {
        return Err(XdnaIronFallbackReason::MisalignedRowStride {
            stride_bytes: descriptor.row_stride_bytes,
            alignment: XDNA_DMABUF_ROW_ALIGN_BYTES,
        });
    }
    if tile.m == 0 || tile.n == 0 || tile.k == 0 {
        return Err(XdnaIronFallbackReason::InvalidTileShape {
            reason: "m, n and k must be > 0",
        });
    }
    if tile.tile_m == 0 || tile.tile_n == 0 || tile.tile_k == 0 {
        return Err(XdnaIronFallbackReason::InvalidTileShape {
            reason: "tile dimensions must be > 0",
        });
    }
    if !tile.k.is_multiple_of(XDNA_BFP16_BLOCK) {
        return Err(XdnaIronFallbackReason::MisalignedKBlock {
            axis: "k",
            value: tile.k,
            block: XDNA_BFP16_BLOCK,
        });
    }
    if !tile.tile_k.is_multiple_of(XDNA_BFP16_BLOCK) {
        return Err(XdnaIronFallbackReason::MisalignedKBlock {
            axis: "tile_k",
            value: tile.tile_k,
            block: XDNA_BFP16_BLOCK,
        });
    }

    let raw_bytes = descriptor
        .row_stride_bytes
        .checked_mul(descriptor.num_rows as usize)
        .ok_or(XdnaIronFallbackReason::AllocationOverflow)?;
    let required_allocation_bytes =
        align_up_page(raw_bytes).ok_or(XdnaIronFallbackReason::AllocationOverflow)?;
    if descriptor.allocation_bytes == 0
        || !descriptor
            .allocation_bytes
            .is_multiple_of(XDNA_PAGE_ALIGN_BYTES)
    {
        return Err(XdnaIronFallbackReason::AllocationNotPageAligned {
            bytes: descriptor.allocation_bytes,
            alignment: XDNA_PAGE_ALIGN_BYTES,
        });
    }
    // Ensure the buffer actually covers at least the requested GEMM tile rows and K-bytes.
    let min_tile_bytes = (tile.k as usize)
        .checked_mul(tile.tile_m as usize)
        .ok_or(XdnaIronFallbackReason::AllocationOverflow)?;
    let required_tile_bytes =
        align_up_page(min_tile_bytes).ok_or(XdnaIronFallbackReason::AllocationOverflow)?;
    if descriptor.num_rows < tile.tile_m || descriptor.row_stride_bytes < tile.k as usize {
        return Err(XdnaIronFallbackReason::AllocationTooSmall {
            provided: raw_bytes,
            required: required_tile_bytes,
        });
    }
    if descriptor.allocation_bytes < required_allocation_bytes {
        return Err(XdnaIronFallbackReason::AllocationTooSmall {
            provided: descriptor.allocation_bytes,
            required: required_allocation_bytes,
        });
    }

    Ok(XdnaIronContract {
        gfx_target: hardware.gfx_target.trim().to_owned(),
        npu_arch: hardware.npu_arch.trim().to_owned(),
        dmabuf_fd: descriptor.fd,
        row_stride_bytes: descriptor.row_stride_bytes,
        num_rows: descriptor.num_rows,
        required_allocation_bytes,
        k: tile.k,
        tile_shape: [tile.tile_m, tile.tile_n, tile.tile_k],
        outlier_guard_passed: true,
        zero_copy_dmabuf: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_tile() -> XdnaTileSpec {
        XdnaTileSpec {
            m: 512,
            n: 4096,
            k: 1024,
            tile_m: 256,
            tile_n: 128,
            tile_k: 64,
        }
    }

    fn valid_descriptor() -> XdnaDmabufDescriptor {
        XdnaDmabufDescriptor {
            fd: 17,
            row_stride_bytes: 1024,
            num_rows: 256,
            allocation_bytes: 262_144,
        }
    }

    #[test]
    fn valid_gfx1151_xdna2_dispatch_contract() {
        let hw = XdnaIronHardware::gfx1151_xdna2(true);
        let contract =
            validate_xdna_iron_dispatch(&hw, &valid_descriptor(), &valid_tile(), false).unwrap();
        assert_eq!(contract.gfx_target, "gfx1151");
        assert_eq!(contract.npu_arch, "XDNA2");
        assert_eq!(contract.dmabuf_fd, 17);
        assert_eq!(contract.row_stride_bytes, 1024);
        assert_eq!(contract.required_allocation_bytes, 262_144);
        assert_eq!(contract.tile_shape, [256, 128, 64]);
        assert!(contract.outlier_guard_passed);
        assert!(contract.zero_copy_dmabuf);
    }

    #[test]
    fn unaligned_fd_row_and_k_are_rejected() {
        let hw = XdnaIronHardware::gfx1151_xdna2(true);
        let mut desc = valid_descriptor();
        desc.fd = -1;
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &desc, &valid_tile(), false).unwrap_err(),
            XdnaIronFallbackReason::InvalidDmabufFd { fd: -1 }
        );

        let mut desc = valid_descriptor();
        desc.row_stride_bytes = 200;
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &desc, &valid_tile(), false).unwrap_err(),
            XdnaIronFallbackReason::MisalignedRowStride {
                stride_bytes: 200,
                alignment: 64,
            }
        );

        let mut tile = valid_tile();
        tile.k = 1020;
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &valid_descriptor(), &tile, false).unwrap_err(),
            XdnaIronFallbackReason::MisalignedKBlock {
                axis: "k",
                value: 1020,
                block: 8,
            }
        );
        tile = valid_tile();
        tile.tile_k = 60;
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &valid_descriptor(), &tile, false).unwrap_err(),
            XdnaIronFallbackReason::MisalignedKBlock {
                axis: "tile_k",
                value: 60,
                block: 8,
            }
        );
    }

    #[test]
    fn allocation_overflow_and_alignment_are_rejected() {
        let hw = XdnaIronHardware::gfx1151_xdna2(true);
        let huge = XdnaDmabufDescriptor {
            fd: 3,
            row_stride_bytes: (usize::MAX - 63) & !63,
            num_rows: u32::MAX,
            allocation_bytes: 4096,
        };
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &huge, &valid_tile(), false).unwrap_err(),
            XdnaIronFallbackReason::AllocationOverflow
        );

        let unaligned = XdnaDmabufDescriptor {
            fd: 3,
            row_stride_bytes: 64,
            num_rows: 1,
            allocation_bytes: 4097,
        };
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &unaligned, &valid_tile(), false).unwrap_err(),
            XdnaIronFallbackReason::AllocationNotPageAligned {
                bytes: 4097,
                alignment: 4096,
            }
        );

        let small = XdnaDmabufDescriptor {
            fd: 3,
            row_stride_bytes: 1024,
            num_rows: 256,
            allocation_bytes: 4096,
        };
        assert_eq!(
            validate_xdna_iron_dispatch(&hw, &small, &valid_tile(), false).unwrap_err(),
            XdnaIronFallbackReason::AllocationTooSmall {
                provided: 4096,
                required: 262_144,
            }
        );
    }

    #[test]
    fn outlier_decline_fast_skips_and_unavailable_hardware_falls_back() {
        let hw = XdnaIronHardware::gfx1151_xdna2(true);
        let err =
            validate_xdna_iron_dispatch(&hw, &valid_descriptor(), &valid_tile(), true).unwrap_err();
        assert_eq!(err, XdnaIronFallbackReason::OutlierGuardDeclined);
        assert!(err.is_fast_skip());

        let no_sva = XdnaIronHardware::gfx1151_xdna2(false);
        assert_eq!(
            validate_xdna_iron_dispatch(&no_sva, &valid_descriptor(), &valid_tile(), false)
                .unwrap_err(),
            XdnaIronFallbackReason::SvaUnavailable
        );

        let missing = XdnaIronHardware {
            npu_present: false,
            ..XdnaIronHardware::gfx1151_xdna2(true)
        };
        assert_eq!(
            validate_xdna_iron_dispatch(&missing, &valid_descriptor(), &valid_tile(), false)
                .unwrap_err(),
            XdnaIronFallbackReason::HardwareUnavailable
        );

        let wrong_gfx = XdnaIronHardware {
            gfx_target: "gfx1100".to_owned(),
            ..XdnaIronHardware::gfx1151_xdna2(true)
        };
        assert_eq!(
            validate_xdna_iron_dispatch(&wrong_gfx, &valid_descriptor(), &valid_tile(), false)
                .unwrap_err(),
            XdnaIronFallbackReason::UnsupportedGpuTarget
        );

        let future_apu = XdnaIronHardware::from_probe("gfx1152", "XDNA3", true, true);
        let contract =
            validate_xdna_iron_dispatch(&future_apu, &valid_descriptor(), &valid_tile(), false)
                .unwrap();
        assert_eq!(contract.gfx_target, "gfx1152");
        assert_eq!(contract.npu_arch, "XDNA3");
    }
}
