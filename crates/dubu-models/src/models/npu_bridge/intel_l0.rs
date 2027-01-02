//! Pure-Rust Intel Level Zero direct-graph command-list and fence contract scaffold.

#![forbid(unsafe_code)]

/// Canonical small static K/N slice bucket matching U7 tiling.
pub const INTEL_L0_STATIC_TILE_SMALL: usize = 2048;
/// Canonical large static K/N slice bucket matching U7 tiling.
pub const INTEL_L0_STATIC_TILE_LARGE: usize = 4096;
/// Verified direct static K/N slice limit matching OpenVINO `INTEL_MAX_DIRECT_DIM = 5376`.
pub const INTEL_L0_STATIC_TILE_DIRECT: usize = 5376;
/// Required page alignment for Level Zero USM allocations.
pub const INTEL_L0_USM_PAGE_ALIGN_BYTES: usize = 4096;

/// Canonical compiled static K/N slice dimension.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IntelL0StaticBucket {
    /// 2048-dimension static slice.
    B2048,
    /// 4096-dimension static slice.
    B4096,
    /// 5376-dimension direct slice (avoids 2x tiling overhead on Panther Lake / NPU 5000).
    B5376,
    /// Driver-probed custom direct static dimension.
    Direct(usize),
}

impl IntelL0StaticBucket {
    #[inline]
    pub const fn dim(self) -> usize {
        match self {
            Self::B2048 => INTEL_L0_STATIC_TILE_SMALL,
            Self::B4096 => INTEL_L0_STATIC_TILE_LARGE,
            Self::B5376 => INTEL_L0_STATIC_TILE_DIRECT,
            Self::Direct(d) => d,
        }
    }

    #[inline]
    pub const fn parse(dim: usize) -> Option<Self> {
        match dim {
            INTEL_L0_STATIC_TILE_SMALL => Some(Self::B2048),
            INTEL_L0_STATIC_TILE_LARGE => Some(Self::B4096),
            INTEL_L0_STATIC_TILE_DIRECT => Some(Self::B5376),
            _ => None,
        }
    }

    /// Select the smallest canonical static bucket that covers `slice_len` (`> 0`).
    #[inline]
    pub const fn from_slice_len(slice_len: usize) -> Option<Self> {
        Self::from_slice_len_with_max(slice_len, INTEL_L0_STATIC_TILE_DIRECT)
    }

    /// Select the smallest static bucket covering `slice_len` up to driver-probed `max_direct_dim`.
    #[inline]
    pub const fn from_slice_len_with_max(slice_len: usize, max_direct_dim: usize) -> Option<Self> {
        if slice_len == 0 || slice_len > max_direct_dim {
            return None;
        }
        if slice_len <= INTEL_L0_STATIC_TILE_SMALL {
            Some(Self::B2048)
        } else if slice_len <= INTEL_L0_STATIC_TILE_LARGE {
            Some(Self::B4096)
        } else if slice_len <= INTEL_L0_STATIC_TILE_DIRECT {
            Some(Self::B5376)
        } else {
            Some(Self::Direct(max_direct_dim))
        }
    }

    /// Select the smallest canonical static bucket covering a logical dimension.
    #[inline]
    pub const fn select_for_dim(dim: usize) -> Option<Self> {
        Self::from_slice_len(dim)
    }
}

/// Command-list specification for one Level Zero direct graph dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelL0CommandListSpec {
    /// Logical K slice lengths (mapped onto canonical 2048/4096 buckets).
    pub k_slices: Vec<usize>,
    /// Logical N slice lengths (mapped onto canonical 2048/4096 buckets).
    pub n_slices: Vec<usize>,
    /// USM base address (4096-byte page aligned).
    pub usm_address: u64,
    /// USM allocation size in bytes (4096-byte page aligned).
    pub usm_size_bytes: usize,
    /// Number of direct-graph commands submitted for this dispatch.
    pub command_count: u32,
}

/// Monotonic Level Zero fence specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelL0FenceSpec {
    /// Initial fence value before the command list.
    pub initial_value: u64,
    /// Strictly increasing signal values in submission order.
    pub signal_values: Vec<u64>,
}

/// Explicit fallback reason when the Level Zero direct graph cannot be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntelL0FallbackReason {
    L0DirectGraphUnavailable,
    InvalidDimensions,
    ZeroCommandCount,
    SlicePlanMismatch {
        axis: &'static str,
        declared: usize,
        sum: usize,
    },
    SliceSumOverflow {
        axis: &'static str,
    },
    UnsupportedStaticTile {
        axis: &'static str,
        slice_len: usize,
    },
    MisalignedUsmAddress {
        address: u64,
        alignment: usize,
    },
    MisalignedUsmSize {
        size_bytes: usize,
        alignment: usize,
    },
    UsmOverflow,
    FenceCountMismatch {
        commands: u32,
        fences: usize,
    },
    NonMonotonicFence {
        previous: u64,
        next: u64,
    },
}

impl IntelL0FallbackReason {
    #[inline]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::L0DirectGraphUnavailable => "l0_direct_graph_unavailable",
            Self::InvalidDimensions => "invalid_dimensions",
            Self::ZeroCommandCount => "zero_command_count",
            Self::SlicePlanMismatch { .. } => "slice_plan_mismatch",
            Self::SliceSumOverflow { .. } => "slice_sum_overflow",
            Self::UnsupportedStaticTile { .. } => "unsupported_static_tile",
            Self::MisalignedUsmAddress { .. } => "misaligned_usm_address",
            Self::MisalignedUsmSize { .. } => "misaligned_usm_size",
            Self::UsmOverflow => "usm_overflow",
            Self::FenceCountMismatch { .. } => "fence_count_mismatch",
            Self::NonMonotonicFence { .. } => "non_monotonic_fence",
        }
    }

    /// Wrapper path retained whenever direct Level Zero graph execution is unavailable.
    #[inline]
    pub const fn fallback_target(&self) -> &'static str {
        "openvino_wrapper"
    }
}

/// Validated Level Zero direct-graph contract.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelL0DirectGraphContract {
    pub k_dim: usize,
    pub n_dim: usize,
    pub k_buckets: Vec<IntelL0StaticBucket>,
    pub n_buckets: Vec<IntelL0StaticBucket>,
    pub usm_address: u64,
    pub usm_size_bytes: usize,
    pub command_count: u32,
    pub fence_initial_value: u64,
    pub fence_signal_values: Vec<u64>,
}

fn checked_slice_sum(axis: &'static str, slices: &[usize]) -> Result<usize, IntelL0FallbackReason> {
    slices.iter().try_fold(0usize, |acc, &len| {
        acc.checked_add(len)
            .ok_or(IntelL0FallbackReason::SliceSumOverflow { axis })
    })
}

fn map_buckets(
    axis: &'static str,
    slices: &[usize],
    max_direct_dim: usize,
) -> Result<Vec<IntelL0StaticBucket>, IntelL0FallbackReason> {
    slices
        .iter()
        .map(|&slice_len| {
            IntelL0StaticBucket::from_slice_len_with_max(slice_len, max_direct_dim)
                .ok_or(IntelL0FallbackReason::UnsupportedStaticTile { axis, slice_len })
        })
        .collect()
}

/// Plan a Level Zero direct graph using the default verified direct-slice cap (`5376`),
/// USM page alignment, and monotonic fence ordering.
pub fn plan_intel_l0_direct_graph(
    k_dim: usize,
    n_dim: usize,
    command_list: &IntelL0CommandListSpec,
    fence: &IntelL0FenceSpec,
    l0_available: bool,
) -> Result<IntelL0DirectGraphContract, IntelL0FallbackReason> {
    plan_intel_l0_direct_graph_with_limit(
        k_dim,
        n_dim,
        command_list,
        fence,
        l0_available,
        INTEL_L0_STATIC_TILE_DIRECT,
    )
}

/// Plan a Level Zero direct graph parameterized by driver-probed `max_direct_dim`.
/// Returns an explicit wrapper fallback reason on failure.
pub fn plan_intel_l0_direct_graph_with_limit(
    k_dim: usize,
    n_dim: usize,
    command_list: &IntelL0CommandListSpec,
    fence: &IntelL0FenceSpec,
    l0_available: bool,
    max_direct_dim: usize,
) -> Result<IntelL0DirectGraphContract, IntelL0FallbackReason> {
    if !l0_available {
        return Err(IntelL0FallbackReason::L0DirectGraphUnavailable);
    }
    if k_dim == 0 || n_dim == 0 {
        return Err(IntelL0FallbackReason::InvalidDimensions);
    }
    if command_list.command_count == 0 {
        return Err(IntelL0FallbackReason::ZeroCommandCount);
    }

    let k_sum = checked_slice_sum("k", &command_list.k_slices)?;
    if k_sum != k_dim || command_list.k_slices.is_empty() {
        return Err(IntelL0FallbackReason::SlicePlanMismatch {
            axis: "k",
            declared: k_dim,
            sum: k_sum,
        });
    }
    let n_sum = checked_slice_sum("n", &command_list.n_slices)?;
    if n_sum != n_dim || command_list.n_slices.is_empty() {
        return Err(IntelL0FallbackReason::SlicePlanMismatch {
            axis: "n",
            declared: n_dim,
            sum: n_sum,
        });
    }
    let k_buckets = map_buckets("k", &command_list.k_slices, max_direct_dim)?;
    let n_buckets = map_buckets("n", &command_list.n_slices, max_direct_dim)?;

    if command_list.usm_address == 0
        || !command_list
            .usm_address
            .is_multiple_of(INTEL_L0_USM_PAGE_ALIGN_BYTES as u64)
    {
        return Err(IntelL0FallbackReason::MisalignedUsmAddress {
            address: command_list.usm_address,
            alignment: INTEL_L0_USM_PAGE_ALIGN_BYTES,
        });
    }
    if command_list.usm_size_bytes == 0
        || !command_list
            .usm_size_bytes
            .is_multiple_of(INTEL_L0_USM_PAGE_ALIGN_BYTES)
    {
        return Err(IntelL0FallbackReason::MisalignedUsmSize {
            size_bytes: command_list.usm_size_bytes,
            alignment: INTEL_L0_USM_PAGE_ALIGN_BYTES,
        });
    }
    command_list
        .usm_address
        .checked_add(command_list.usm_size_bytes as u64)
        .ok_or(IntelL0FallbackReason::UsmOverflow)?;

    if fence.signal_values.len() != command_list.command_count as usize {
        return Err(IntelL0FallbackReason::FenceCountMismatch {
            commands: command_list.command_count,
            fences: fence.signal_values.len(),
        });
    }
    let mut previous = fence.initial_value;
    for &next in &fence.signal_values {
        if next <= previous {
            return Err(IntelL0FallbackReason::NonMonotonicFence { previous, next });
        }
        previous = next;
    }

    Ok(IntelL0DirectGraphContract {
        k_dim,
        n_dim,
        k_buckets,
        n_buckets,
        usm_address: command_list.usm_address,
        usm_size_bytes: command_list.usm_size_bytes,
        command_count: command_list.command_count,
        fence_initial_value: fence.initial_value,
        fence_signal_values: fence.signal_values.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_command_list() -> IntelL0CommandListSpec {
        IntelL0CommandListSpec {
            k_slices: vec![4096, 1280],
            n_slices: vec![4096],
            usm_address: 0x1_0000_0000,
            usm_size_bytes: 65_536,
            command_count: 2,
        }
    }

    fn valid_fence() -> IntelL0FenceSpec {
        IntelL0FenceSpec {
            initial_value: 10,
            signal_values: vec![11, 12],
        }
    }

    #[test]
    fn valid_direct_graph_plan_maps_u7_static_buckets() {
        let contract =
            plan_intel_l0_direct_graph(5376, 4096, &valid_command_list(), &valid_fence(), true)
                .unwrap();
        assert_eq!(contract.k_dim, 5376);
        assert_eq!(contract.n_dim, 4096);
        assert_eq!(
            contract.k_buckets,
            vec![IntelL0StaticBucket::B4096, IntelL0StaticBucket::B2048]
        );
        assert_eq!(contract.n_buckets, vec![IntelL0StaticBucket::B4096]);
        assert_eq!(contract.usm_address, 0x1_0000_0000);
        assert_eq!(contract.usm_size_bytes, 65_536);
        assert_eq!(contract.command_count, 2);
        assert_eq!(contract.fence_signal_values, vec![11, 12]);
    }

    #[test]
    fn non_monotonic_fence_reuse_or_rollback_is_rejected() {
        let mut list = valid_command_list();
        let reuse = IntelL0FenceSpec {
            initial_value: 10,
            signal_values: vec![11, 11],
        };
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &reuse, true).unwrap_err(),
            IntelL0FallbackReason::NonMonotonicFence {
                previous: 11,
                next: 11,
            }
        );
        let rollback = IntelL0FenceSpec {
            initial_value: 10,
            signal_values: vec![12, 11],
        };
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &rollback, true).unwrap_err(),
            IntelL0FallbackReason::NonMonotonicFence {
                previous: 12,
                next: 11,
            }
        );
        let stale_initial = IntelL0FenceSpec {
            initial_value: 10,
            signal_values: vec![10, 11],
        };
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &stale_initial, true).unwrap_err(),
            IntelL0FallbackReason::NonMonotonicFence {
                previous: 10,
                next: 10,
            }
        );
        list.command_count = 2;
        let mismatch = IntelL0FenceSpec {
            initial_value: 10,
            signal_values: vec![11],
        };
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &mismatch, true).unwrap_err(),
            IntelL0FallbackReason::FenceCountMismatch {
                commands: 2,
                fences: 1,
            }
        );
    }

    #[test]
    fn misaligned_usm_address_and_size_are_rejected() {
        let mut list = valid_command_list();
        list.usm_address += 8;
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &valid_fence(), true).unwrap_err(),
            IntelL0FallbackReason::MisalignedUsmAddress {
                address: 0x1_0000_0008,
                alignment: 4096,
            }
        );

        let mut list = valid_command_list();
        list.usm_size_bytes += 1;
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &valid_fence(), true).unwrap_err(),
            IntelL0FallbackReason::MisalignedUsmSize {
                size_bytes: 65_537,
                alignment: 4096,
            }
        );

        let mut list = valid_command_list();
        list.usm_address = !0xfff;
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &list, &valid_fence(), true).unwrap_err(),
            IntelL0FallbackReason::UsmOverflow
        );
    }

    #[test]
    fn oversized_tile_and_unavailable_l0_fall_back_to_wrapper() {
        let mut list = valid_command_list();
        list.k_slices = vec![4096, 8192];
        assert_eq!(
            plan_intel_l0_direct_graph(12_288, 4096, &list, &valid_fence(), true).unwrap_err(),
            IntelL0FallbackReason::UnsupportedStaticTile {
                axis: "k",
                slice_len: 8192,
            }
        );

        let err =
            plan_intel_l0_direct_graph(5376, 4096, &valid_command_list(), &valid_fence(), false)
                .unwrap_err();
        assert_eq!(err, IntelL0FallbackReason::L0DirectGraphUnavailable);
        assert_eq!(err.fallback_target(), "openvino_wrapper");

        let mut mismatch = valid_command_list();
        mismatch.n_slices = vec![2048];
        assert_eq!(
            plan_intel_l0_direct_graph(5376, 4096, &mismatch, &valid_fence(), true).unwrap_err(),
            IntelL0FallbackReason::SlicePlanMismatch {
                axis: "n",
                declared: 4096,
                sum: 2048,
            }
        );
    }

    #[test]
    fn static_bucket_selection_matches_canonical_2048_4096_tiling() {
        assert_eq!(
            IntelL0StaticBucket::parse(2048),
            Some(IntelL0StaticBucket::B2048)
        );
        assert_eq!(
            IntelL0StaticBucket::parse(4096),
            Some(IntelL0StaticBucket::B4096)
        );
        assert_eq!(
            IntelL0StaticBucket::parse(5376),
            Some(IntelL0StaticBucket::B5376)
        );
        assert_eq!(IntelL0StaticBucket::B2048.dim(), 2048);
        assert_eq!(IntelL0StaticBucket::B4096.dim(), 4096);
        assert_eq!(IntelL0StaticBucket::B5376.dim(), 5376);
        assert_eq!(
            IntelL0StaticBucket::from_slice_len(1280),
            Some(IntelL0StaticBucket::B2048)
        );
        assert_eq!(
            IntelL0StaticBucket::from_slice_len(2049),
            Some(IntelL0StaticBucket::B4096)
        );
        assert_eq!(
            IntelL0StaticBucket::from_slice_len(5376),
            Some(IntelL0StaticBucket::B5376)
        );
        assert_eq!(
            IntelL0StaticBucket::select_for_dim(4096),
            Some(IntelL0StaticBucket::B4096)
        );
        assert_eq!(IntelL0StaticBucket::from_slice_len(0), None);
        assert_eq!(IntelL0StaticBucket::from_slice_len(5377), None);
        assert_eq!(
            IntelL0StaticBucket::from_slice_len_with_max(8192, 8192),
            Some(IntelL0StaticBucket::Direct(8192))
        );
    }
}
