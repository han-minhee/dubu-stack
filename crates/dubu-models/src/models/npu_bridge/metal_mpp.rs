//! Pure-Rust Metal 4 MPP (GPU Neural Accelerator cooperative tensor) capability probe,
//! explicit fallback telemetry, and versioned FFI dispatch contract scaffold.

#![forbid(unsafe_code)]

/// Version tag for the Metal 4 MPP dispatch descriptor contract.
pub const METAL_MPP_CONTRACT_VERSION: u32 = 1;
/// Required byte alignment for matrix row strides in MPP descriptors.
pub const METAL_MPP_STRIDE_ALIGNMENT_BYTES: usize = 64;
/// Base tile alignment for cooperative tensor matrix tiles.
pub const METAL_MPP_TILE_ALIGNMENT: u32 = 8;
/// Maximum supported per-axis matrix tile dimension.
pub const METAL_MPP_MAX_TILE_DIM: u32 = 256;

/// Availability of the Metal 4 MPP cooperative-tensor path on the probed host.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppAvailability {
    /// Metal 4 tensor ops are present on Apple M5+ hardware.
    Available,
    /// Apple Silicon without Metal 4 MPP; fall back explicitly to `cmma8` Metal kernels.
    FallbackMetalCmma8,
    /// Non-macOS / unsupported architecture platform; keep the standard backend path.
    UnsupportedPlatform,
}

impl MetalMppAvailability {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::FallbackMetalCmma8 => "fallback_metal_cmma8",
            Self::UnsupportedPlatform => "unsupported_platform",
        }
    }
}

/// Explicit reason explaining why Metal 4 MPP is not available.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetalMppFallbackReason {
    None,
    NonMacOsHost,
    UnsupportedArchitecture,
    NonAppleSiliconDevice,
    LegacyAppleSilicon { generation: u32 },
    UnrecognizedAppleGpu,
    MissingMetal4TensorOps,
}

impl MetalMppFallbackReason {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NonMacOsHost => "non_macos_host",
            Self::UnsupportedArchitecture => "unsupported_architecture",
            Self::NonAppleSiliconDevice => "non_apple_silicon_device",
            Self::LegacyAppleSilicon { .. } => "legacy_apple_silicon",
            Self::UnrecognizedAppleGpu => "unrecognized_apple_gpu",
            Self::MissingMetal4TensorOps => "missing_metal4_tensor_ops",
        }
    }

    #[inline]
    pub const fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// Result of probing Metal 4 MPP capability for a specific device/OS/arch tuple.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalMppCapability {
    pub device_name: String,
    pub os: String,
    pub arch: String,
    pub apple_m_generation: Option<u32>,
    pub has_metal4_tensor_ops: bool,
    pub availability: MetalMppAvailability,
    pub fallback_reason: MetalMppFallbackReason,
    /// Mandatory explicit warning text whenever MPP is unavailable (never silent fallback).
    pub warning: Option<String>,
}

impl MetalMppCapability {
    #[inline]
    pub fn is_available(&self) -> bool {
        self.availability == MetalMppAvailability::Available
    }

    #[inline]
    pub fn fallback_action(&self) -> &'static str {
        match self.availability {
            MetalMppAvailability::Available => "none",
            MetalMppAvailability::FallbackMetalCmma8 => "fallback_to_metal_cmma8",
            MetalMppAvailability::UnsupportedPlatform => "fallback_to_standard_backend",
        }
    }

    /// Emit the explicit fallback warning when present and not under test capture.
    pub fn emit_warning(&self) {
        if let Some(warning) = &self.warning {
            eprintln!("{warning}");
        }
    }
}

fn parse_apple_generation(device_name: &str) -> Option<u32> {
    let lower = device_name.to_ascii_lowercase();
    for token in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = token.strip_prefix('m')
            && (1..=2).contains(&rest.len())
            && rest.chars().all(|c| c.is_ascii_digit())
            && let Ok(generation) = rest.parse::<u32>()
            && generation >= 1
        {
            return Some(generation);
        }
    }
    None
}

fn capability_warning(
    device_name: &str,
    os: &str,
    arch: &str,
    reason: MetalMppFallbackReason,
    action: &str,
) -> String {
    format!(
        "[dubu-metal-mpp][WARN] metal4-mpp unavailable device={device_name:?} os={os} arch={arch} reason={} action={action}",
        reason.as_str()
    )
}

/// Probe Metal 4 MPP capability without calling any native runtime.
///
/// M5+ Apple Silicon with Metal 4 tensor ops reports `Available`. M4 and older Apple
/// Silicon explicitly falls back to `MetalMppAvailability::FallbackMetalCmma8` with a
/// telemetry warning string. Non-macOS hosts report `UnsupportedPlatform`.
pub fn probe_metal4_mpp_capability(
    device_name: &str,
    os: &str,
    arch: &str,
    has_metal4_tensor_ops: bool,
) -> MetalMppCapability {
    let generation = parse_apple_generation(device_name);
    let os_lower = os.to_ascii_lowercase();
    let arch_lower = arch.to_ascii_lowercase();
    let is_macos = os_lower == "macos" || os_lower == "darwin";
    let is_aarch64 = arch_lower == "aarch64" || arch_lower == "arm64";
    let is_apple_device =
        generation.is_some() || device_name.to_ascii_lowercase().contains("apple");

    let (availability, reason) = if !is_macos {
        (
            MetalMppAvailability::UnsupportedPlatform,
            MetalMppFallbackReason::NonMacOsHost,
        )
    } else if !is_aarch64 {
        (
            MetalMppAvailability::UnsupportedPlatform,
            MetalMppFallbackReason::UnsupportedArchitecture,
        )
    } else if !is_apple_device {
        (
            MetalMppAvailability::UnsupportedPlatform,
            MetalMppFallbackReason::NonAppleSiliconDevice,
        )
    } else if let Some(generation) = generation {
        if generation >= 5 {
            if has_metal4_tensor_ops {
                (
                    MetalMppAvailability::Available,
                    MetalMppFallbackReason::None,
                )
            } else {
                (
                    MetalMppAvailability::FallbackMetalCmma8,
                    MetalMppFallbackReason::MissingMetal4TensorOps,
                )
            }
        } else {
            (
                MetalMppAvailability::FallbackMetalCmma8,
                MetalMppFallbackReason::LegacyAppleSilicon { generation },
            )
        }
    } else {
        (
            MetalMppAvailability::FallbackMetalCmma8,
            MetalMppFallbackReason::UnrecognizedAppleGpu,
        )
    };

    let warning = if availability == MetalMppAvailability::Available {
        None
    } else {
        let action = match availability {
            MetalMppAvailability::Available => "none",
            MetalMppAvailability::FallbackMetalCmma8 => "fallback_to_metal_cmma8",
            MetalMppAvailability::UnsupportedPlatform => "fallback_to_standard_backend",
        };
        Some(capability_warning(device_name, os, arch, reason, action))
    };

    MetalMppCapability {
        device_name: device_name.to_owned(),
        os: os.to_owned(),
        arch: arch.to_owned(),
        apple_m_generation: generation,
        has_metal4_tensor_ops,
        availability,
        fallback_reason: reason,
        warning,
    }
}

/// Contract validation errors for Metal 4 MPP FFI dispatch descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalMppContractError {
    UnsupportedVersion {
        version: u32,
    },
    ZeroDimension {
        axis: &'static str,
    },
    InvalidTileShape {
        reason: &'static str,
    },
    InvalidDtypeBytes {
        bytes: usize,
    },
    DimensionOverflow,
    WorkspaceOverflow,
    StrideTooSmall {
        buffer: &'static str,
        stride_bytes: usize,
        min_bytes: usize,
    },
    MisalignedStride {
        buffer: &'static str,
        stride_bytes: usize,
        alignment: usize,
    },
}

impl MetalMppContractError {
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UnsupportedVersion { .. } => "unsupported_version",
            Self::ZeroDimension { .. } => "zero_dimension",
            Self::InvalidTileShape { .. } => "invalid_tile_shape",
            Self::InvalidDtypeBytes { .. } => "invalid_dtype_bytes",
            Self::DimensionOverflow => "dimension_overflow",
            Self::WorkspaceOverflow => "workspace_overflow",
            Self::StrideTooSmall { .. } => "stride_too_small",
            Self::MisalignedStride { .. } => "misaligned_stride",
        }
    }
}

/// Supported element encodings for Metal 4 MPP cooperative tensor descriptors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetalMppDType {
    F32,
    F16,
    Bf16,
    Fp8E4M3,
    Int8,
    Fp4E2M1,
    Int4,
}

impl MetalMppDType {
    /// Element storage width in bits (`4`, `8`, `16`, or `32`).
    #[inline]
    pub const fn bits(self) -> usize {
        match self {
            Self::F32 => 32,
            Self::F16 | Self::Bf16 => 16,
            Self::Fp8E4M3 | Self::Int8 => 8,
            Self::Fp4E2M1 | Self::Int4 => 4,
        }
    }

    #[inline]
    pub const fn is_sub_byte(self) -> bool {
        self.bits() < 8
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Fp4E2M1 => "fp4_e2m1",
            Self::Int4 => "int4",
        }
    }

    #[inline]
    pub fn row_min_bytes(self, elems: usize) -> Option<usize> {
        let bits = elems.checked_mul(self.bits())?;
        Some(bits.div_ceil(8))
    }
}

/// Versioned Metal 4 MPP FFI dispatch descriptor contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalMppFfiContract {
    pub version: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub tile_shape: [u32; 3],
    pub dtype_bytes: usize,
    pub dtype: MetalMppDType,
    /// Optional MX/NV block scale size (`16` or `32`) for sub-byte or FP8/INT8 tensors.
    pub mx_block_size: Option<u32>,
    /// Row stride in bytes of the auxiliary scale plane (0 when unscaled).
    pub scale_row_stride_bytes: usize,
    pub a_row_stride_bytes: usize,
    pub b_row_stride_bytes: usize,
    pub c_row_stride_bytes: usize,
    pub workspace_bytes: usize,
}

fn align_up_checked(value: usize, alignment: usize) -> Result<usize, MetalMppContractError> {
    if alignment == 0 {
        return Ok(value);
    }
    let bias = alignment - 1;
    let added = value
        .checked_add(bias)
        .ok_or(MetalMppContractError::WorkspaceOverflow)?;
    Ok(added & !bias)
}

impl MetalMppFfiContract {
    /// Build and validate a version-1 Metal 4 MPP dispatch descriptor contract.
    pub fn build(
        m: u32,
        n: u32,
        k: u32,
        tile_shape: [u32; 3],
        dtype_bytes: usize,
        a_row_stride_bytes: usize,
        b_row_stride_bytes: usize,
        c_row_stride_bytes: usize,
    ) -> Result<Self, MetalMppContractError> {
        if m == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "m" });
        }
        if n == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "n" });
        }
        if k == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "k" });
        }
        if !matches!(dtype_bytes, 2 | 4) {
            return Err(MetalMppContractError::InvalidDtypeBytes { bytes: dtype_bytes });
        }
        for tile in tile_shape {
            if tile == 0 || tile > METAL_MPP_MAX_TILE_DIM {
                return Err(MetalMppContractError::InvalidTileShape {
                    reason: "tile dimensions must be in 1..=METAL_MPP_MAX_TILE_DIM",
                });
            }
            if !tile.is_multiple_of(METAL_MPP_TILE_ALIGNMENT) {
                return Err(MetalMppContractError::InvalidTileShape {
                    reason: "tile dimensions must be multiples of 8",
                });
            }
        }

        let min_a = (k as usize)
            .checked_mul(dtype_bytes)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        let min_b = (n as usize)
            .checked_mul(dtype_bytes)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        let min_c = (n as usize)
            .checked_mul(dtype_bytes)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        for (buffer, stride_bytes, min_bytes) in [
            ("a", a_row_stride_bytes, min_a),
            ("b", b_row_stride_bytes, min_b),
            ("c", c_row_stride_bytes, min_c),
        ] {
            if stride_bytes < min_bytes {
                return Err(MetalMppContractError::StrideTooSmall {
                    buffer,
                    stride_bytes,
                    min_bytes,
                });
            }
            if !stride_bytes.is_multiple_of(METAL_MPP_STRIDE_ALIGNMENT_BYTES) {
                return Err(MetalMppContractError::MisalignedStride {
                    buffer,
                    stride_bytes,
                    alignment: METAL_MPP_STRIDE_ALIGNMENT_BYTES,
                });
            }
        }
        // Size workspace from validated padded row strides (never unpadded dims).
        let a_bytes = (m as usize)
            .checked_mul(a_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let b_bytes = (k as usize)
            .checked_mul(b_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let c_bytes = (m as usize)
            .checked_mul(c_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let raw_workspace = a_bytes
            .checked_add(b_bytes)
            .and_then(|v| v.checked_add(c_bytes))
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let workspace_bytes = align_up_checked(raw_workspace, METAL_MPP_STRIDE_ALIGNMENT_BYTES)?;

        Ok(Self {
            version: METAL_MPP_CONTRACT_VERSION,
            m,
            n,
            k,
            tile_shape,
            dtype_bytes,
            dtype: if dtype_bytes == 4 {
                MetalMppDType::F32
            } else {
                MetalMppDType::F16
            },
            mx_block_size: None,
            scale_row_stride_bytes: 0,
            a_row_stride_bytes,
            b_row_stride_bytes,
            c_row_stride_bytes,
            workspace_bytes,
        })
    }

    /// Build a version-1 Metal 4 MPP contract for packed sub-byte / FP8 / INT8 operands
    /// with optional MX/NV scale plane (`mx_block_size ∈ {16, 32}`).
    #[allow(clippy::too_many_arguments)]
    pub fn build_packed(
        m: u32,
        n: u32,
        k: u32,
        tile_shape: [u32; 3],
        dtype: MetalMppDType,
        mx_block_size: Option<u32>,
        a_row_stride_bytes: usize,
        b_row_stride_bytes: usize,
        c_row_stride_bytes: usize,
        scale_row_stride_bytes: usize,
    ) -> Result<Self, MetalMppContractError> {
        if m == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "m" });
        }
        if n == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "n" });
        }
        if k == 0 {
            return Err(MetalMppContractError::ZeroDimension { axis: "k" });
        }
        for tile in tile_shape {
            if tile == 0 || tile > METAL_MPP_MAX_TILE_DIM {
                return Err(MetalMppContractError::InvalidTileShape {
                    reason: "tile dimensions must be in 1..=METAL_MPP_MAX_TILE_DIM",
                });
            }
            if !tile.is_multiple_of(METAL_MPP_TILE_ALIGNMENT) {
                return Err(MetalMppContractError::InvalidTileShape {
                    reason: "tile dimensions must be multiples of 8",
                });
            }
        }
        if let Some(bs) = mx_block_size
            && !matches!(bs, 16 | 32)
        {
            return Err(MetalMppContractError::InvalidTileShape {
                reason: "mx_block_size must be 16 or 32",
            });
        }
        let min_a = dtype
            .row_min_bytes(k as usize)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        let min_b = dtype
            .row_min_bytes(n as usize)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        let min_c = MetalMppDType::F16
            .row_min_bytes(n as usize)
            .ok_or(MetalMppContractError::DimensionOverflow)?;
        for (buffer, stride_bytes, min_bytes) in [
            ("a", a_row_stride_bytes, min_a),
            ("b", b_row_stride_bytes, min_b),
            ("c", c_row_stride_bytes, min_c),
        ] {
            if stride_bytes < min_bytes {
                return Err(MetalMppContractError::StrideTooSmall {
                    buffer,
                    stride_bytes,
                    min_bytes,
                });
            }
            if !stride_bytes.is_multiple_of(METAL_MPP_STRIDE_ALIGNMENT_BYTES) {
                return Err(MetalMppContractError::MisalignedStride {
                    buffer,
                    stride_bytes,
                    alignment: METAL_MPP_STRIDE_ALIGNMENT_BYTES,
                });
            }
        }
        if let Some(bs) = mx_block_size {
            let min_scale = (k as usize).div_ceil(bs as usize);
            if scale_row_stride_bytes < min_scale {
                return Err(MetalMppContractError::StrideTooSmall {
                    buffer: "scale",
                    stride_bytes: scale_row_stride_bytes,
                    min_bytes: min_scale,
                });
            }
            if !scale_row_stride_bytes.is_multiple_of(METAL_MPP_STRIDE_ALIGNMENT_BYTES) {
                return Err(MetalMppContractError::MisalignedStride {
                    buffer: "scale",
                    stride_bytes: scale_row_stride_bytes,
                    alignment: METAL_MPP_STRIDE_ALIGNMENT_BYTES,
                });
            }
        }
        let a_bytes = (m as usize)
            .checked_mul(a_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let b_bytes = (k as usize)
            .checked_mul(b_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let c_bytes = (m as usize)
            .checked_mul(c_row_stride_bytes)
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let scale_bytes = if mx_block_size.is_some() {
            (n as usize)
                .checked_mul(scale_row_stride_bytes)
                .ok_or(MetalMppContractError::WorkspaceOverflow)?
        } else {
            0
        };
        let raw_workspace = a_bytes
            .checked_add(b_bytes)
            .and_then(|v| v.checked_add(c_bytes))
            .and_then(|v| v.checked_add(scale_bytes))
            .ok_or(MetalMppContractError::WorkspaceOverflow)?;
        let workspace_bytes = align_up_checked(raw_workspace, METAL_MPP_STRIDE_ALIGNMENT_BYTES)?;
        Ok(Self {
            version: METAL_MPP_CONTRACT_VERSION,
            m,
            n,
            k,
            tile_shape,
            dtype_bytes: dtype.bits().div_ceil(8),
            dtype,
            mx_block_size,
            scale_row_stride_bytes,
            a_row_stride_bytes,
            b_row_stride_bytes,
            c_row_stride_bytes,
            workspace_bytes,
        })
    }

    /// Validate a descriptor version tag against [`METAL_MPP_CONTRACT_VERSION`].
    pub fn validate_version(version: u32) -> Result<(), MetalMppContractError> {
        if version == METAL_MPP_CONTRACT_VERSION {
            Ok(())
        } else {
            Err(MetalMppContractError::UnsupportedVersion { version })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m5_plus_with_metal4_tensor_ops_is_available() {
        let cap = probe_metal4_mpp_capability("Apple M5 Pro", "macos", "aarch64", true);
        assert_eq!(cap.availability, MetalMppAvailability::Available);
        assert_eq!(cap.fallback_reason, MetalMppFallbackReason::None);
        assert_eq!(cap.apple_m_generation, Some(5));
        assert!(cap.is_available());
        assert_eq!(cap.fallback_action(), "none");
        assert!(cap.warning.is_none());

        let m6 = probe_metal4_mpp_capability("Apple M6 Max", "macos", "arm64", true);
        assert_eq!(m6.availability, MetalMppAvailability::Available);
        assert_eq!(m6.apple_m_generation, Some(6));
    }

    #[test]
    fn m4_falls_back_to_cmma8_with_explicit_warning() {
        let cap = probe_metal4_mpp_capability("Apple M4 Max", "macos", "aarch64", true);
        assert_eq!(cap.availability, MetalMppAvailability::FallbackMetalCmma8);
        assert_eq!(
            cap.fallback_reason,
            MetalMppFallbackReason::LegacyAppleSilicon { generation: 4 }
        );
        assert_eq!(cap.apple_m_generation, Some(4));
        assert!(!cap.is_available());
        assert_eq!(cap.fallback_action(), "fallback_to_metal_cmma8");
        let warning = cap.warning.as_deref().expect("M4 fallback must warn");
        assert!(warning.contains("[dubu-metal-mpp][WARN]"));
        assert!(warning.contains("legacy_apple_silicon"));
        assert!(warning.contains("fallback_to_metal_cmma8"));
    }

    #[test]
    fn m5_without_tensor_ops_falls_back_with_warning() {
        let cap = probe_metal4_mpp_capability("Apple M5", "macos", "aarch64", false);
        assert_eq!(cap.availability, MetalMppAvailability::FallbackMetalCmma8);
        assert_eq!(
            cap.fallback_reason,
            MetalMppFallbackReason::MissingMetal4TensorOps
        );
        assert!(cap.warning.is_some());
    }

    #[test]
    fn non_macos_host_is_unsupported_with_explicit_warning() {
        let cap = probe_metal4_mpp_capability("Apple M4 Max", "linux", "x86_64", false);
        assert_eq!(cap.availability, MetalMppAvailability::UnsupportedPlatform);
        assert_eq!(cap.fallback_reason, MetalMppFallbackReason::NonMacOsHost);
        let warning = cap.warning.as_deref().expect("unsupported host must warn");
        assert!(warning.contains("non_macos_host"));
        assert!(warning.contains("fallback_to_standard_backend"));

        let x86_mac = probe_metal4_mpp_capability("Apple M5", "macos", "x86_64", true);
        assert_eq!(
            x86_mac.availability,
            MetalMppAvailability::UnsupportedPlatform
        );
        assert_eq!(
            x86_mac.fallback_reason,
            MetalMppFallbackReason::UnsupportedArchitecture
        );
        assert!(x86_mac.warning.is_some());
    }

    #[test]
    fn valid_ffi_contract_computes_aligned_workspace_and_stride_checks() {
        let contract =
            MetalMppFfiContract::build(128, 256, 64, [32, 32, 16], 2, 128, 512, 512).unwrap();
        assert_eq!(contract.version, METAL_MPP_CONTRACT_VERSION);
        assert_eq!(contract.tile_shape, [32, 32, 16]);
        let expected_raw = (128usize * 64 + 64 * 256 + 128 * 256) * 2;
        assert_eq!(contract.workspace_bytes, expected_raw);
        assert!(contract.workspace_bytes.is_multiple_of(64));
        assert_eq!(MetalMppFfiContract::validate_version(1).unwrap(), ());
        assert_eq!(
            MetalMppFfiContract::validate_version(2).unwrap_err(),
            MetalMppContractError::UnsupportedVersion { version: 2 }
        );
    }

    #[test]
    fn ffi_contract_rejects_bad_tiles_misaligned_strides_and_overflow() {
        assert_eq!(
            MetalMppFfiContract::build(128, 128, 64, [7, 32, 32], 2, 128, 256, 256).unwrap_err(),
            MetalMppContractError::InvalidTileShape {
                reason: "tile dimensions must be multiples of 8",
            }
        );
        assert_eq!(
            MetalMppFfiContract::build(0, 128, 64, [32, 32, 16], 2, 128, 256, 256).unwrap_err(),
            MetalMppContractError::ZeroDimension { axis: "m" }
        );
        assert_eq!(
            MetalMppFfiContract::build(128, 128, 64, [32, 32, 16], 3, 128, 256, 256).unwrap_err(),
            MetalMppContractError::InvalidDtypeBytes { bytes: 3 }
        );
        assert_eq!(
            MetalMppFfiContract::build(128, 256, 64, [32, 32, 16], 2, 136, 512, 512).unwrap_err(),
            MetalMppContractError::MisalignedStride {
                buffer: "a",
                stride_bytes: 136,
                alignment: 64,
            }
        );
        assert_eq!(
            MetalMppFfiContract::build(128, 256, 64, [32, 32, 16], 2, 64, 512, 512).unwrap_err(),
            MetalMppContractError::StrideTooSmall {
                buffer: "a",
                stride_bytes: 64,
                min_bytes: 128,
            }
        );
        let overflow = MetalMppFfiContract::build(
            u32::MAX,
            u32::MAX,
            u32::MAX,
            [32, 32, 16],
            4,
            usize::MAX & !63,
            usize::MAX & !63,
            usize::MAX & !63,
        )
        .unwrap_err();
        assert!(matches!(
            overflow,
            MetalMppContractError::DimensionOverflow | MetalMppContractError::WorkspaceOverflow
        ));
    }

    #[test]
    fn packed_fp4_and_fp8_contracts_validate_mx_scale_planes() {
        let fp4 = MetalMppFfiContract::build_packed(
            128,
            256,
            128,
            [32, 32, 16],
            MetalMppDType::Fp4E2M1,
            Some(32),
            64,
            128,
            512,
            64,
        )
        .unwrap();
        assert_eq!(fp4.dtype, MetalMppDType::Fp4E2M1);
        assert_eq!(fp4.mx_block_size, Some(32));
        assert_eq!(fp4.scale_row_stride_bytes, 64);
        assert!(fp4.dtype.is_sub_byte());
        assert_eq!(
            fp4.workspace_bytes,
            (128 * 64 + 128 * 128 + 128 * 512 + 256 * 64)
        );

        let bad_bs = MetalMppFfiContract::build_packed(
            64,
            64,
            64,
            [16, 16, 16],
            MetalMppDType::Fp8E4M3,
            Some(64),
            64,
            64,
            128,
            64,
        )
        .unwrap_err();
        assert_eq!(
            bad_bs,
            MetalMppContractError::InvalidTileShape {
                reason: "mx_block_size must be 16 or 32",
            }
        );

        let bad_scale_align = MetalMppFfiContract::build_packed(
            64,
            64,
            64,
            [16, 16, 16],
            MetalMppDType::Int8,
            Some(16),
            64,
            64,
            128,
            8,
        )
        .unwrap_err();
        assert_eq!(
            bad_scale_align,
            MetalMppContractError::MisalignedStride {
                buffer: "scale",
                stride_bytes: 8,
                alignment: 64,
            }
        );
    }
}
