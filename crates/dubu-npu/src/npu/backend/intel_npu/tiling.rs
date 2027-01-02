/// Standard static sequence-length buckets for Intel NPU (Level Zero / OpenVINO) graph compilation.
pub const INTEL_NPU_STATIC_BUCKETS: &[usize] = &[1, 32, 64, 128, 256];

/// Required byte alignment for Intel Level Zero USM host/shared buffers (`zeMemAllocHost` / `zeMemAllocShared`).
pub const INTEL_NPU_USM_ALIGN_BYTES: usize = 64;

/// Level Zero graph extension format constants (`ze_graph_format_t`).
pub const ZE_GRAPH_FORMAT_NGRAPH_LITE: u32 = 1;
pub const ZE_GRAPH_FORMAT_NATIVE: u32 = 2;

/// Linux `DRM_IOCTL_BASE` (`'d'`) for `drivers/accel/ivpu` (`intel_vpu`).
pub const IVPU_DRM_IOCTL_BASE: u8 = b'd';

/// Select the smallest static Intel NPU prefill/decode bucket `>= seq_len`.
pub fn select_intel_bucket(seq_len: usize) -> Option<usize> {
    INTEL_NPU_STATIC_BUCKETS
        .iter()
        .copied()
        .find(|&b| b >= seq_len)
}

/// Canonical small static K/N slice size compiled for Intel NPU 5000.
pub const INTEL_STATIC_TILE_SMALL: usize = 2048;
/// Canonical large static K/N slice size compiled for Intel NPU 5000.
pub const INTEL_STATIC_TILE_LARGE: usize = 4096;
/// Legacy direct dispatch cap kept only behind `DUBU_INTEL_TILE_MODE=legacy5376` for A/B
/// wrapper-overhead and throughput benchmarks against the old 5376-dim path.
pub const INTEL_LEGACY_TILE_DIM: usize = 5376;

/// K/N tiling strategy selectable via `DUBU_INTEL_TILE_MODE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntelTileMode {
    /// Default: greedy 2048/4096 static slices, remainder promoted to the next canonical static size.
    Auto,
    /// Force every static slice to 2048.
    Static2048,
    /// Force every static slice to 4096.
    Static4096,
    /// Legacy 5376 balanced tiling (benchmark A/B only).
    Legacy5376,
}

impl IntelTileMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "2048" => Some(Self::Static2048),
            "4096" => Some(Self::Static4096),
            "legacy5376" => Some(Self::Legacy5376),
            _ => None,
        }
    }
}

pub fn intel_tile_mode_from_val(val: Option<&str>) -> IntelTileMode {
    // Verified on Panther Lake NPU 5000 (OpenVINO 2026.5.1): direct <=5376 dispatch
    // achieves 2.34–2.69x throughput vs 2048/4096 tiling with zero DEVICE_LOST.
    val.and_then(IntelTileMode::parse)
        .unwrap_or(IntelTileMode::Legacy5376)
}

pub fn intel_tile_mode() -> IntelTileMode {
    static MODE: std::sync::OnceLock<IntelTileMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        intel_tile_mode_from_val(std::env::var("DUBU_INTEL_TILE_MODE").ok().as_deref())
    })
}

/// One K or N slice: `offset..offset+len` in the logical matrix, executed on a compiled static
/// graph dimension `static_dim` (always 2048 or 4096 unless legacy mode is selected).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IntelSlice {
    pub offset: usize,
    pub len: usize,
    pub static_dim: usize,
}

impl IntelSlice {
    pub fn end(&self) -> usize {
        self.offset + self.len
    }

    #[inline]
    pub fn is_identity_static(&self) -> bool {
        self.len == self.static_dim
    }
}

/// Complete K/N slicing plan for an Intel NPU matmul.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntelKnTilePlan {
    pub mode: IntelTileMode,
    pub k: usize,
    pub n: usize,
    pub k_slices: Vec<IntelSlice>,
    pub n_slices: Vec<IntelSlice>,
}

impl IntelKnTilePlan {
    #[inline]
    pub fn is_identity_single(&self) -> bool {
        self.k_slices.len() == 1
            && self.n_slices.len() == 1
            && self.k_slices[0].offset == 0
            && self.n_slices[0].offset == 0
            && self.k_slices[0].is_identity_static()
            && self.n_slices[0].is_identity_static()
    }

    pub fn total_tiles(&self) -> usize {
        self.k_slices.len().saturating_mul(self.n_slices.len())
    }

    pub fn max_static_k(&self) -> usize {
        self.k_slices
            .iter()
            .map(|s| s.static_dim)
            .max()
            .unwrap_or(0)
    }

    pub fn max_static_n(&self) -> usize {
        self.n_slices
            .iter()
            .map(|s| s.static_dim)
            .max()
            .unwrap_or(0)
    }
}

fn slices_for_static_chunk(dim: usize, chunk: usize, static_dim: usize) -> Vec<IntelSlice> {
    if dim == 0 {
        return Vec::new();
    }
    let chunk = chunk.max(1);
    let mut out = Vec::with_capacity(dim.div_ceil(chunk));
    let mut off = 0usize;
    while off < dim {
        let len = (dim - off).min(chunk);
        out.push(IntelSlice {
            offset: off,
            len,
            static_dim: static_dim.max(len),
        });
        off += len;
    }
    out
}

/// Decompose one K or N dimension into static slices for the selected tile mode.
pub fn plan_intel_dim_tiles(dim: usize, mode: IntelTileMode) -> Vec<IntelSlice> {
    if dim == 0 {
        return Vec::new();
    }
    match mode {
        IntelTileMode::Static2048 => {
            slices_for_static_chunk(dim, INTEL_STATIC_TILE_SMALL, INTEL_STATIC_TILE_SMALL)
        }
        IntelTileMode::Static4096 => {
            slices_for_static_chunk(dim, INTEL_STATIC_TILE_LARGE, INTEL_STATIC_TILE_LARGE)
        }
        IntelTileMode::Auto => {
            let mut out = Vec::new();
            let mut off = 0usize;
            let mut rem = dim;
            while rem > INTEL_STATIC_TILE_LARGE {
                out.push(IntelSlice {
                    offset: off,
                    len: INTEL_STATIC_TILE_LARGE,
                    static_dim: INTEL_STATIC_TILE_LARGE,
                });
                off += INTEL_STATIC_TILE_LARGE;
                rem -= INTEL_STATIC_TILE_LARGE;
            }
            if rem > 0 {
                let static_dim = if rem <= INTEL_STATIC_TILE_SMALL {
                    INTEL_STATIC_TILE_SMALL
                } else {
                    INTEL_STATIC_TILE_LARGE
                };
                out.push(IntelSlice {
                    offset: off,
                    len: rem,
                    static_dim,
                });
            }
            out
        }
        IntelTileMode::Legacy5376 => {
            let ranges = if dim <= INTEL_LEGACY_TILE_DIM {
                vec![(0usize, dim)]
            } else {
                crate::npu::backend::balanced_tile_ranges(dim, INTEL_LEGACY_TILE_DIM)
            };
            let static_dim = ranges.iter().map(|&(_, len)| len).max().unwrap_or(dim);
            ranges
                .into_iter()
                .map(|(offset, len)| IntelSlice {
                    offset,
                    len,
                    static_dim: static_dim.max(len),
                })
                .collect()
        }
    }
}

/// Plan canonical static K/N slices for arbitrary Intel NPU matmul dimensions using the active
/// `DUBU_INTEL_TILE_MODE` (default `auto` -> 2048/4096 static shapes).
pub fn plan_intel_kn_tiles(k: usize, n: usize) -> IntelKnTilePlan {
    plan_intel_kn_tiles_with_mode(k, n, intel_tile_mode())
}

pub fn plan_intel_kn_tiles_with_mode(k: usize, n: usize, mode: IntelTileMode) -> IntelKnTilePlan {
    IntelKnTilePlan {
        mode,
        k,
        n,
        k_slices: plan_intel_dim_tiles(k, mode),
        n_slices: plan_intel_dim_tiles(n, mode),
    }
}

/// Lightweight OpenVINO wrapper overhead counters: host pack/copy time, `ov_infer_request_infer`
/// wall time, unpack/stitch/readback time, call count, and tiles dispatched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OvWrapperOverheadStats {
    pub calls: u64,
    pub tiles: u64,
    pub pack_ns: u64,
    pub infer_ns: u64,
    pub unpack_ns: u64,
}

impl OvWrapperOverheadStats {
    pub fn record_tile(&mut self, pack_ns: u64, infer_ns: u64, unpack_ns: u64) {
        self.calls = self.calls.saturating_add(1);
        self.tiles = self.tiles.saturating_add(1);
        self.pack_ns = self.pack_ns.saturating_add(pack_ns);
        self.infer_ns = self.infer_ns.saturating_add(infer_ns);
        self.unpack_ns = self.unpack_ns.saturating_add(unpack_ns);
    }

    pub fn add_pack_ns(&mut self, ns: u64) {
        self.pack_ns = self.pack_ns.saturating_add(ns);
    }

    pub fn add_unpack_ns(&mut self, ns: u64) {
        self.unpack_ns = self.unpack_ns.saturating_add(ns);
    }

    pub fn wrapper_ns(&self) -> u64 {
        self.pack_ns.saturating_add(self.unpack_ns)
    }

    pub fn total_ns(&self) -> u64 {
        self.wrapper_ns().saturating_add(self.infer_ns)
    }

    pub fn wrapper_fraction(&self) -> f64 {
        let total = self.total_ns();
        if total == 0 {
            0.0
        } else {
            self.wrapper_ns() as f64 / total as f64
        }
    }

    pub fn telemetry_line(&self) -> String {
        format!(
            "[dubu-npu-profile] intel_npu wrapper calls={} tiles={} pack_us={} infer_us={} unpack_us={} wrapper_us={} wrapper_pct={:.2}",
            self.calls,
            self.tiles,
            self.pack_ns / 1_000,
            self.infer_ns / 1_000,
            self.unpack_ns / 1_000,
            self.wrapper_ns() / 1_000,
            self.wrapper_fraction() * 100.0
        )
    }
}

/// Align byte size up to Intel NPU Level Zero USM 64-byte alignment.
pub fn intel_usm_aligned_bytes(bytes: usize) -> usize {
    let rem = bytes % INTEL_NPU_USM_ALIGN_BYTES;
    if rem == 0 {
        bytes.max(INTEL_NPU_USM_ALIGN_BYTES)
    } else {
        bytes + (INTEL_NPU_USM_ALIGN_BYTES - rem)
    }
}
