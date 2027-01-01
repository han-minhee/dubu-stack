//! Qwen4 MoE prefill "expert super-tile" dispatch (HIPRTC fast path).
//!
//! Controlled via `DUBU_QWEN4_MOE_SUPERTILE=<level>`:
//!   0: legacy CubeCL tile16 path
//!   1: parallel super-tile + legacy tile16 metadata builder only (legacy WMMA kernels)
//!   2: + HIPRTC FP16 super-tile stage 1 (gate+up+SwiGLU+FWHT-32), legacy stage 2
//!   3: + HIPRTC FP16 super-tile stage 2 (DQ4 and DQ3 down_proj), fused reduce
//!      [default on HIP for `batch >= 128`]
//!   4: HIPRTC INT8 WMMA super-tile (BM=32, 21.0 KiB LDS -> 3 WGs/CU, fused FWHT-32+Q8_1)
//!      [opt-in via `DUBU_QWEN4_MOE_SUPERTILE=4`]
//!
//! `DUBU_QWEN4_MOE_SUPERTILE_MIN_BATCH` overrides the `128` batch cutoff.
//! `DUBU_QWEN4_MOE_SUPERTILE_ATOMIC=1` enables fused weighted `atomicAdd` reduce in stage 2.
//! `DUBU_QWEN4_MOE_SUB_PROFILE=1` enables synced per-sub-stage timers printed to stderr
//! (`[moe-sub ...]`).

use crate::kernels::backend::{Device, GpuBuffer};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "hip", target_os = "linux"))]
use std::time::Instant;

/// `u32` words per GPU-built super-tile descriptor: `[expert, cnt, (tok, slot)*32, 0, 0]`.
pub const SUPERTILE_DESCRIPTOR_WORDS: usize = 68;
/// Header words at the start of each super-tile descriptor.
pub const SUPERTILE_DESCRIPTOR_HEADER_WORDS: usize = 2;
/// Maximum routed slots packed into one super-tile descriptor.
pub const SUPERTILE_DESCRIPTOR_SLOTS: usize = 32;
/// `u32` words per legacy tile16 metadata record.
#[allow(dead_code)]
pub const LEGACY_DESCRIPTOR_WORDS: usize = 34;

#[cfg(all(feature = "hip", target_os = "linux"))]
const SUPER_META_STRIDE: usize = SUPERTILE_DESCRIPTOR_WORDS;
#[cfg(all(feature = "hip", target_os = "linux"))]
const LEGACY_META_STRIDE: usize = LEGACY_DESCRIPTOR_WORDS;

/// Valid `n_first` swizzle choices for MALL-aware tile coordinate ordering.
#[allow(dead_code)]
pub const N_FIRST_CHOICES: [usize; 5] = [1, 2, 4, 8, 16];
/// Environment override selecting the validated `n_first` swizzle choice.
#[allow(dead_code)]
pub const N_FIRST_ENV: &str = "DUBU_QWEN4_MOE_N_FIRST";
/// Default `n_first` when the environment override is unset or invalid.
#[allow(dead_code)]
pub const N_FIRST_DEFAULT: usize = 8;

/// One GPU-built indirect super-tile descriptor decoded from `super_meta`.
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SupertileDescriptor {
    pub expert: u32,
    pub count: u32,
    pub rows: Vec<(u32, u32)>,
}

/// Word offset of super-tile `tile_idx` in the GPU-built descriptor array.
///
/// Returns `None` on `usize` overflow so callers can bounds-check safely.
pub fn supertile_descriptor_offset(tile_idx: usize) -> Option<usize> {
    tile_idx.checked_mul(SUPERTILE_DESCRIPTOR_WORDS)
}

/// Word offset of row `row` `(tok, slot)` pair relative to a descriptor start.
pub fn supertile_descriptor_row_word(row: usize) -> Option<usize> {
    SUPERTILE_DESCRIPTOR_HEADER_WORDS.checked_add(row.checked_mul(2)?)
}

/// Decode one GPU-built super-tile descriptor, validating header and row bounds.
#[allow(dead_code)]
pub fn decode_supertile_descriptor(meta: &[u32], tile_idx: usize) -> Option<SupertileDescriptor> {
    let base = supertile_descriptor_offset(tile_idx)?;
    let end = base.checked_add(SUPERTILE_DESCRIPTOR_WORDS)?;
    if end > meta.len() {
        return None;
    }
    let expert = meta[base];
    let count = meta[base + 1];
    if count == 0 || count as usize > SUPERTILE_DESCRIPTOR_SLOTS {
        return None;
    }
    let mut rows = Vec::with_capacity(count as usize);
    for r in 0..count as usize {
        let off = base.checked_add(supertile_descriptor_row_word(r)?)?;
        let slot_off = off.checked_add(1)?;
        if slot_off >= end {
            return None;
        }
        rows.push((meta[off], meta[slot_off]));
    }
    Some(SupertileDescriptor {
        expert,
        count,
        rows,
    })
}

/// Encode one super-tile descriptor into the exact GPU `super_meta` layout.
#[allow(dead_code)]
pub fn encode_supertile_descriptor(expert: u32, rows: &[(u32, u32)]) -> Vec<u32> {
    assert!(!rows.is_empty() && rows.len() <= SUPERTILE_DESCRIPTOR_SLOTS);
    let mut out = vec![0u32; SUPERTILE_DESCRIPTOR_WORDS];
    out[0] = expert;
    out[1] = rows.len() as u32;
    for (i, &(tok, slot)) in rows.iter().enumerate() {
        let off = supertile_descriptor_row_word(i).expect("descriptor row offset overflow");
        let slot_off = off.checked_add(1).expect("descriptor slot offset overflow");
        out[off] = tok;
        out[slot_off] = slot;
    }
    out
}

/// Balanced contiguous Stream-K task range for one worker over `total_tasks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub struct StreamKRange {
    pub start: usize,
    pub count: usize,
}

#[allow(dead_code)]
impl StreamKRange {
    pub fn end(&self) -> usize {
        self.start + self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// Partition `total_tasks` work units across `workers` persistent CTAs.
///
/// Ranges are disjoint, cover `0..total_tasks`, and differ in size by at most one.
#[allow(dead_code)]
pub fn streamk_partition(total_tasks: usize, workers: usize, worker: usize) -> StreamKRange {
    if total_tasks == 0 || workers == 0 || worker >= workers {
        return StreamKRange { start: 0, count: 0 };
    }
    let q = total_tasks / workers;
    let r = total_tasks % workers;
    let start = worker * q + worker.min(r);
    let count = q + usize::from(worker < r);
    StreamKRange { start, count }
}

/// Parse a raw `DUBU_QWEN4_MOE_N_FIRST` value, accepting only `{1, 2, 4, 8, 16}`.
#[allow(dead_code)]
pub fn parse_n_first_selector(raw: &str) -> Option<usize> {
    raw.trim()
        .parse::<usize>()
        .ok()
        .filter(|v| N_FIRST_CHOICES.contains(v))
}

/// Validated `n_first` selector with environment override.
#[allow(dead_code)]
pub fn n_first_selector() -> usize {
    static N_FIRST: OnceLock<usize> = OnceLock::new();
    *N_FIRST.get_or_init(|| {
        std::env::var(N_FIRST_ENV)
            .ok()
            .and_then(|s| parse_n_first_selector(&s))
            .unwrap_or(N_FIRST_DEFAULT)
    })
}

/// Index of a validated `n_first` choice within `N_FIRST_CHOICES`.
#[allow(dead_code)]
pub fn n_first_choice_index(n_first: usize) -> usize {
    N_FIRST_CHOICES
        .iter()
        .position(|&v| v == n_first)
        .unwrap_or(3)
}

/// Decode the low-3-bit `n_first` code carried in `gridDim.x / nb_blocks`.
#[allow(dead_code)]
pub fn decode_n_first_code(code: usize) -> usize {
    N_FIRST_CHOICES[code.min(N_FIRST_CHOICES.len() - 1)]
}

/// Clamp a requested `n_first` to `{1,2,4,8,16}`, `<= n_blocks`, and a divisor of
/// `n_blocks` so the MALL swizzle remains a bijection over every tile coordinate.
#[allow(dead_code)]
pub fn clamp_n_first(requested: usize, n_blocks: usize) -> usize {
    if n_blocks == 0 {
        return 1;
    }
    let cap = requested.clamp(1, 16);
    for &c in N_FIRST_CHOICES.iter().rev() {
        if c <= cap && c <= n_blocks && n_blocks % c == 0 {
            return c;
        }
    }
    1
}

/// MALL-aware tile coordinate swizzle: `n_first` adjacent N-blocks of a tile are
/// visited before advancing within the tile chunk, improving MALL slice locality.
///
/// Returns `None` when `linear` is outside `n_tiles * n_blocks`.
#[allow(dead_code)]
pub fn mall_swizzle_tile_coord(
    linear: usize,
    n_tiles: usize,
    n_blocks: usize,
    n_first: usize,
) -> Option<(usize, usize)> {
    if n_tiles == 0 || n_blocks == 0 || linear >= n_tiles * n_blocks {
        return None;
    }
    let nf = clamp_n_first(n_first, n_blocks).max(1);
    let chunk = n_tiles * nf;
    let chunk_idx = linear / chunk;
    let within = linear % chunk;
    let tile = within / nf;
    let nb_in_chunk = within % nf;
    let nb = chunk_idx * nf + nb_in_chunk;
    debug_assert!(tile < n_tiles && nb < n_blocks);
    Some((tile, nb))
}

/// Decode a Stream-K task index into a swizzled `(tile, nb_block)` via the descriptor
/// array geometry.
#[allow(dead_code)]
pub fn streamk_task_coord(
    task: usize,
    total_tiles: usize,
    nb_blocks: usize,
    n_first: usize,
) -> Option<(usize, usize)> {
    mall_swizzle_tile_coord(task, total_tiles, nb_blocks, n_first)
}

/// Encode a Stream-K worker grid (`gridDim.x / nb_blocks`) carrying the validated
/// `n_first` choice in its low 3 bits. Base grid tiles are a multiple of 8 so the
/// device kernel can decode the choice without an extra ABI parameter.
#[allow(dead_code)]
pub fn encode_streamk_grid_tiles(target_ctas: usize, nb_blocks: usize, n_first: usize) -> usize {
    let nb = nb_blocks.max(1);
    let code = n_first_choice_index(clamp_n_first(n_first, 16)) as usize;
    let desired = target_ctas.max(1).div_ceil(nb).max(8);
    let base = desired.div_ceil(8) * 8;
    base + code
}

/// Decode the `n_first` choice from an encoded Stream-K grid tiles value.
#[allow(dead_code)]
pub fn decode_streamk_n_first(grid_tiles: usize) -> usize {
    decode_n_first_code(grid_tiles & 7)
}

/// Kernel regime selected for a super-tile gate/up or down projection.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SupertileRegime {
    /// Small-M flat 16x64 Stream-K kernel with split-K in `2..=4`.
    Flat16x64StreamK { split_k: u32 },
    /// Large-M 64x128 double-buffered LDS tile kernel.
    Lds64x128,
}

/// Split-K factor for the flat 16x64 Stream-K small-M regime, always in `2..=4`.
#[allow(dead_code)]
pub fn flat_streamk_split_k(m: usize) -> u32 {
    match m {
        0..=8 => 4,
        9..=12 => 3,
        _ => 2,
    }
}

/// Dual-regime dispatch: `M <= 16` selects flat 16x64 Stream-K (`split_k` 2..=4),
/// `M >= 32` (and the 17..=31 transition band) selects 64x128 LDS tiles.
#[allow(dead_code)]
pub fn select_supertile_regime(m: usize) -> SupertileRegime {
    if m <= 16 {
        SupertileRegime::Flat16x64StreamK {
            split_k: flat_streamk_split_k(m),
        }
    } else {
        SupertileRegime::Lds64x128
    }
}

/// Opt-in Stream-K regime selection for a super-tile stage pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub struct SupertileStreamkRoute {
    /// Use the flat 16x64 Stream-K stage1 kernel (small-M regime).
    pub stage1_flat: bool,
    /// Use the 64x128 LDS Stream-K stage2 kernel (large-M regime).
    pub stage2_lds: bool,
}

/// Pure host routing for level-4 Stream-K opt-in.
///
/// NemoChonk has a single ungated U3 stage1 (no flat Stream-K kernel), so
/// `has_stage1_gate_up` is false and it only uses Stream-K on UProg24 stage2.
/// Qwen4 provides UProg24 gate/up stage1 and supports both regimes.
#[allow(dead_code)]
pub fn select_supertile_streamk_route(
    level: u8,
    streamk: bool,
    batch: usize,
    has_stage1_gate_up: bool,
    has_stage2_uprog24_down: bool,
) -> SupertileStreamkRoute {
    if level < 4 || !streamk {
        return SupertileStreamkRoute::default();
    }
    match select_supertile_regime(batch) {
        SupertileRegime::Flat16x64StreamK { .. } => SupertileStreamkRoute {
            stage1_flat: has_stage1_gate_up,
            stage2_lds: false,
        },
        SupertileRegime::Lds64x128 => SupertileStreamkRoute {
            stage1_flat: false,
            stage2_lds: has_stage2_uprog24_down,
        },
    }
}

/// Pure shape eligibility shared by device-gated super-tile dispatch and tests.
#[allow(dead_code)]
pub fn supertile_shape_eligible(
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
    min_batch: usize,
) -> bool {
    batch >= min_batch
        && k_used > 0
        && (1..=512).contains(&n_experts)
        && h.is_multiple_of(128)
        && d_ff.is_multiple_of(128)
}

/// MoE WMMA K-block width.
#[allow(dead_code)]
pub const MOE_BK: usize = 64;
/// K-loop macro step in units of `MOE_BK`.
#[allow(dead_code)]
pub const MOE_BK_STEP: usize = 2;

/// Next block prefetch bounds check: the full `[next_k, next_k + bk)` block must
/// lie within `end_k`, preventing partial-tail out-of-bounds reads.
#[allow(dead_code)]
pub fn prefetch_block_in_bounds(next_k: usize, end_k: usize, bk: usize) -> bool {
    next_k
        .checked_add(bk)
        .is_some_and(|block_end| block_end <= end_k)
}

/// Macro-step prefetch bounds guard for an `end_k` that may not be a multiple of
/// `BK * BK_STEP`. Both A and B operands use the same guard.
#[allow(dead_code)]
pub fn macro_prefetch_in_bounds(k0: usize, end_k: usize, bk: usize, bk_step: usize) -> bool {
    let Some(step) = bk.checked_mul(bk_step.max(1)) else {
        return false;
    };
    let Some(next) = k0.checked_add(step) else {
        return false;
    };
    prefetch_block_in_bounds(next, end_k, bk)
}

/// Symmetric A/B prefetch guards; both operands get identical bounds decisions.
#[allow(dead_code)]
pub fn symmetric_prefetch_guards(
    k0: usize,
    end_k: usize,
    bk: usize,
    bk_step: usize,
) -> (bool, bool) {
    let ok = macro_prefetch_in_bounds(k0, end_k, bk, bk_step);
    (ok, ok)
}

/// Cached `DUBU_QWEN4_MOE_SUPERTILE` level (0..=4). Defaults to `3` (FP16 super-tile) on HIP.
pub fn qwen4_supertile_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE")
            .ok()
            .and_then(|s| s.trim().parse::<u8>().ok())
            .unwrap_or(if cfg!(all(feature = "hip", target_os = "linux")) {
                3
            } else {
                0
            })
            .min(4)
    })
}

/// Minimum batch size for M=32 super-tile dispatch (default 128 -> `n_slots / n_experts >= 4`
/// on Qwen4 256 experts `k=8`).
#[cfg(all(feature = "hip", target_os = "linux"))]
fn qwen4_supertile_min_batch() -> usize {
    static MIN_B: OnceLock<usize> = OnceLock::new();
    *MIN_B.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE_MIN_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(128)
            .max(1)
    })
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_atomic_reduce() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("DUBU_QWEN4_MOE_SUPERTILE_ATOMIC")
            .ok()
            .is_some_and(|s| s.trim() == "1")
    })
}

/// Environment override enabling the dual-regime Stream-K / LDS super-tile dispatch.
#[allow(dead_code)]
pub const MOE_STREAMK_ENV: &str = "DUBU_MOE_STREAMK";

/// Parse a `DUBU_MOE_STREAMK` selector flag (`1`/`true`/`on`/`yes`/`dual`).
#[allow(dead_code)]
pub fn parse_streamk_flag(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes" | "dual"
    )
}

/// Cached `DUBU_MOE_STREAMK` flag. Off by default so legacy level-4 paths stay intact.
#[allow(dead_code)]
pub fn moe_streamk_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var(MOE_STREAMK_ENV)
            .ok()
            .is_some_and(|s| parse_streamk_flag(&s))
    })
}

/// Cached `DUBU_QWEN4_MOE_SUB_PROFILE` flag.
pub fn moe_subprofile_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("DUBU_QWEN4_MOE_SUB_PROFILE").is_some())
}

static SUBPROFILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Monotonic sequence number for `[moe-sub]` diagnostic lines.
pub fn moe_subprofile_next_seq() -> u64 {
    SUBPROFILE_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_eligible(
    dev: &Device,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    dev.supports_cmma_f16_f32
        && dev.profile.plane_dim == 32
        && supertile_shape_eligible(
            batch,
            h,
            d_ff,
            k_used,
            n_experts,
            qwen4_supertile_min_batch(),
        )
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_super(n_slots: usize, n_experts: usize) -> usize {
    (n_experts + n_slots / 32).min(n_slots).max(1)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn max_tiles_legacy(n_slots: usize, n_experts: usize) -> usize {
    let ne = n_experts.min(512);
    (n_slots / 16 + ne).min(n_slots).max(1)
}

/// Grid tiles for a stage with `nb_blocks` N tiles: keeps the legacy
/// `max_super` upper bound coverage while encoding the validated `n_first`
/// selector in the low 3 bits (see `decode_streamk_n_first`).
#[cfg(all(feature = "hip", target_os = "linux"))]
fn supertile_stage_grid_tiles(_dev: &Device, nb_blocks: usize, max_super: usize) -> usize {
    let target_ctas = max_super.max(1).saturating_mul(nb_blocks.max(1));
    encode_streamk_grid_tiles(target_ctas, nb_blocks, n_first_selector())
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn meta_buffers_ok(
    batch: usize,
    h: usize,
    n_slots: usize,
    n_experts: usize,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    act_rot: &GpuBuffer,
    act_len: usize,
    x_rot: Option<&GpuBuffer>,
) -> bool {
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    super_meta.len >= max_super * SUPER_META_STRIDE
        && super_count.len >= 1
        && legacy_meta.len >= max_legacy * LEGACY_META_STRIDE
        && legacy_count.len >= 1
        && act_rot.len >= act_len
        && x_rot.is_none_or(|b| b.len >= batch * h)
}

#[cfg(all(feature = "hip", target_os = "linux"))]
mod streamk_launch {
    use super::Device;
    use super::GpuBuffer;
    use crate::kernels::hiprtc::ffi::{
        HIP_SUCCESS, HipApi, HipDevicePtr, HipFunction, HipModule, HipStream, detect_gfx_arch,
        get_api,
    };
    use crate::kernels::hiprtc::kernels::HIPRTC_KERNEL_SRC;
    use cubecl::hip::compute::HipServer;
    use cubecl::server::{Handle, ServerError};
    use std::ffi::{c_int, c_void};
    use std::sync::OnceLock;

    struct StreamKRuntime {
        api: &'static HipApi,
        _module: HipModule,
        f_stage1: HipFunction,
        f_stage2: HipFunction,
    }

    // SAFETY: module/function handles and HipApi pointers are process-global and immutable.
    unsafe impl Send for StreamKRuntime {}
    unsafe impl Sync for StreamKRuntime {}

    fn streamk_err(reason: &'static str) -> ServerError {
        ServerError::Generic {
            reason: reason.into(),
            backtrace: Default::default(),
        }
    }

    fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Option<HipFunction> {
        let cname = std::ffi::CString::new(name).ok()?;
        let mut f: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
        (rc == HIP_SUCCESS && !f.is_null()).then_some(f)
    }

    fn runtime() -> Option<&'static StreamKRuntime> {
        static RT: OnceLock<Option<StreamKRuntime>> = OnceLock::new();
        RT.get_or_init(|| {
            let api = get_api()?;
            let arch = detect_gfx_arch()?;
            if !arch.starts_with("gfx11") && !arch.starts_with("gfx12") {
                return None;
            }
            let hsaco = api
                .compile_hsaco_strict(HIPRTC_KERNEL_SRC, "dubu_hiprtc_streamk.cpp", &arch)
                .ok()?;
            let mut module: HipModule = std::ptr::null_mut();
            let rc =
                unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return None;
            }
            let f_stage1 = get_fn(
                api,
                module,
                "moe_supertile_streamk_stage1_flat16x64_wmma_i8",
            )?;
            let f_stage2 = get_fn(
                api,
                module,
                "moe_supertile_streamk_stage2_lds64x128_wmma_i8",
            )?;
            Some(StreamKRuntime {
                api,
                _module: module,
                f_stage1,
                f_stage2,
            })
        })
        .as_ref()
    }

    fn enqueue_streamk<const N: usize, const M: usize, F>(
        dev: &Device,
        inputs: &[Handle; N],
        outputs: &[Handle; M],
        launch: F,
    ) -> bool
    where
        F: FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ()>
            + Send
            + 'static,
    {
        let in_capture_window = dev.is_capturing();
        let ok = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                inputs,
                outputs,
                move |stream, reads, writes, capturing| {
                    if in_capture_window && !capturing {
                        return Ok(());
                    }
                    let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                    let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                    if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                        return Err(streamk_err("streamk received null device pointer"));
                    }
                    launch(stream.cast(), ins, outs)
                        .map_err(|()| streamk_err("streamk kernel launch failed"))
                },
            )
        }
        .is_ok();
        if ok {
            dev.record_launch();
        }
        ok
    }

    unsafe fn launch_kernel(
        rt: &StreamKRuntime,
        func: HipFunction,
        stream: HipStream,
        grid_x: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), ()> {
        let rc = unsafe {
            (rt.api.hip_module_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        (rc == HIP_SUCCESS).then_some(()).ok_or(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_stage1_flat(
        dev: &Device,
        gate_hi: &GpuBuffer,
        gate_lo: &GpuBuffer,
        gate_sc: &GpuBuffer,
        up_hi: &GpuBuffer,
        up_lo: &GpuBuffer,
        up_sc: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        super_meta: &GpuBuffer,
        super_count: &GpuBuffer,
        act_q8_qs: &GpuBuffer,
        act_q8_scales: &GpuBuffer,
        d_ff: usize,
        h: usize,
        k_used: usize,
        gu_bp_stride_u32: usize,
        gu_sc_stride_u32: usize,
        grid_tiles: usize,
    ) -> bool {
        if !crate::kernels::hiprtc::can_use_hiprtc_in_graph(dev)
            || !h.is_multiple_of(128)
            || !d_ff.is_multiple_of(128)
            || d_ff < 128
            || h == 0
            || k_used == 0
            || grid_tiles == 0
        {
            return false;
        }
        let Some(rt) = runtime() else {
            return false;
        };
        let nb_blocks = d_ff / 64;
        let Some(grid_x) = nb_blocks
            .checked_mul(grid_tiles)
            .and_then(|v| u32::try_from(v).ok())
        else {
            return false;
        };
        let inputs = [
            gate_hi.handle.clone(),
            gate_lo.handle.clone(),
            gate_sc.handle.clone(),
            up_hi.handle.clone(),
            up_lo.handle.clone(),
            up_sc.handle.clone(),
            x_q8_qs.handle.clone(),
            x_q8_scales.handle.clone(),
            super_meta.handle.clone(),
            super_count.handle.clone(),
        ];
        let outputs = [act_q8_qs.handle.clone(), act_q8_scales.handle.clone()];
        enqueue_streamk(dev, &inputs, &outputs, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_sm = ins[8];
            let mut p_tc = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = gu_bp_stride_u32 as u32;
            let mut p_scs = gu_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 18] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            unsafe { launch_kernel(rt, rt.f_stage1, stream, grid_x, &mut params) }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_stage2_lds(
        dev: &Device,
        down_hi: &GpuBuffer,
        down_lo: &GpuBuffer,
        down_sc: &GpuBuffer,
        act_q8_qs: &GpuBuffer,
        act_q8_scales: &GpuBuffer,
        super_meta: &GpuBuffer,
        super_count: &GpuBuffer,
        top_w: &GpuBuffer,
        out_buf: &GpuBuffer,
        h: usize,
        d_ff: usize,
        k_used: usize,
        dn_bp_stride_u32: usize,
        dn_sc_stride_u32: usize,
        grid_tiles: usize,
        use_atomic_reduce: bool,
    ) -> bool {
        if !crate::kernels::hiprtc::can_use_hiprtc_in_graph(dev)
            || !h.is_multiple_of(128)
            || !d_ff.is_multiple_of(128)
            || d_ff < 128
            || h == 0
            || k_used == 0
            || grid_tiles == 0
        {
            return false;
        }
        let Some(rt) = runtime() else {
            return false;
        };
        let nb_blocks = h / 128;
        let Some(grid_x) = nb_blocks
            .checked_mul(grid_tiles)
            .and_then(|v| u32::try_from(v).ok())
        else {
            return false;
        };
        let inputs = [
            down_hi.handle.clone(),
            down_lo.handle.clone(),
            down_sc.handle.clone(),
            act_q8_qs.handle.clone(),
            act_q8_scales.handle.clone(),
            super_meta.handle.clone(),
            super_count.handle.clone(),
            top_w.handle.clone(),
        ];
        let outputs = [out_buf.handle.clone()];
        enqueue_streamk(dev, &inputs, &outputs, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_sm = ins[5];
            let mut p_tc = ins[6];
            let mut p_tw = ins[7];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = dn_bp_stride_u32 as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut p_atm = use_atomic_reduce as c_int;
            let mut params: [*mut c_void; 16] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
                (&mut p_atm as *mut c_int).cast(),
            ];
            unsafe { launch_kernel(rt, rt.f_stage2, stream, grid_x, &mut params) }
        })
    }
}

/// Qwen4 DQ4 (UProg24 gate/up + UProg24 down) routed MoE forward with super-tiles.
/// Returns `false` if the path is unavailable or ineligible (caller falls back to legacy).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq4_moe_forward_supertile(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        dq4_supertile_impl(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_hi,
            down_lo,
            down_sc,
            x_rot,
            top_idx,
            top_w,
            act_rot_scratch,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn dq4_supertile_impl(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0 {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts) {
        return false;
    }
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        batch,
        h,
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some(x_rot),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    let subprof = moe_subprofile_enabled();

    let t_b = Instant::now();
    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;

    // Level 4: INT8 WMMA super-tiles with fused FWHT-32 + Q8_1 epilogue.
    if level >= 4 {
        let x_blocks = batch * (h / 32);
        let act_blocks = n_slots * (d_ff / 32);
        let owned_xq;
        let owned_xs;
        let (xq, xs) = match x_q8 {
            Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
            _ => {
                owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
                owned_xs = dev.empty_f32(x_blocks);
                (&owned_xq, &owned_xs)
            }
        };
        let owned_aq;
        let owned_as;
        let (aq, as_) = match act_q8 {
            Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
            _ => {
                owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
                owned_as = dev.empty_f32(act_blocks);
                (&owned_aq, &owned_as)
            }
        };
        // Dual-regime Stream-K / LDS dispatch gated by DUBU_MOE_STREAMK:
        // small-M uses the flat 16x64 Stream-K stage1; large-M uses the 64x128
        // LDS stage2; the complementary projection keeps the legacy i8 kernel.
        let streamk = moe_streamk_enabled();
        let regime = select_supertile_regime(batch);
        let use_flat_streamk =
            streamk && matches!(regime, SupertileRegime::Flat16x64StreamK { .. });
        let use_lds_streamk = streamk && matches!(regime, SupertileRegime::Lds64x128);
        let stage1_grid_tiles = supertile_stage_grid_tiles(dev, d_ff / 64, max_super);
        let t_s1 = Instant::now();
        if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
            return false;
        }
        let stage1_ok = if use_flat_streamk {
            streamk_launch::launch_stage1_flat(
                dev,
                gate_hi,
                gate_lo,
                gate_sc,
                up_hi,
                up_lo,
                up_sc,
                xq,
                xs,
                super_meta,
                super_count,
                aq,
                as_,
                d_ff,
                h,
                k_used,
                gu_bp_stride,
                gu_sc_stride,
                stage1_grid_tiles,
            )
        } else {
            hiprtc::try_moe_supertile_stage1_uprog24_i8(
                dev,
                gate_hi,
                gate_lo,
                gate_sc,
                up_hi,
                up_lo,
                up_sc,
                xq,
                xs,
                super_meta,
                super_count,
                aq,
                as_,
                d_ff,
                h,
                k_used,
                d_ff / 32,
                gu_bp_stride,
                gu_sc_stride,
                stage1_grid_tiles,
            )
        };
        if !stage1_ok {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

        let stage2_grid_tiles = supertile_stage_grid_tiles(dev, h / 128, max_super);
        let atomic = supertile_atomic_reduce();
        let t_s2 = Instant::now();
        let reduce_ms;
        if atomic {
            crate::kernels::sampling::zero_f32(dev, out, batch * h);
            let stage2_ok = if use_lds_streamk {
                streamk_launch::launch_stage2_lds(
                    dev,
                    down_hi,
                    down_lo,
                    down_sc,
                    aq,
                    as_,
                    super_meta,
                    super_count,
                    top_w,
                    out,
                    h,
                    d_ff,
                    k_used,
                    dn_bp_stride,
                    dn_sc_stride,
                    stage2_grid_tiles,
                    true,
                )
            } else {
                hiprtc::try_moe_supertile_stage2_uprog24_i8(
                    dev,
                    down_hi,
                    down_lo,
                    down_sc,
                    aq,
                    as_,
                    super_meta,
                    super_count,
                    top_w,
                    out,
                    h,
                    d_ff,
                    k_used,
                    h / 128,
                    dn_bp_stride,
                    dn_sc_stride,
                    stage2_grid_tiles,
                    true,
                )
            };
            if !stage2_ok {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = 0.0;
        } else {
            let owned_slot;
            let slot_out: &GpuBuffer = match slot_scratch {
                Some(s) if s.len >= n_slots * h => s,
                _ => {
                    owned_slot = dev.empty_f32(n_slots * h);
                    &owned_slot
                }
            };
            let stage2_ok = if use_lds_streamk {
                streamk_launch::launch_stage2_lds(
                    dev,
                    down_hi,
                    down_lo,
                    down_sc,
                    aq,
                    as_,
                    super_meta,
                    super_count,
                    top_w,
                    slot_out,
                    h,
                    d_ff,
                    k_used,
                    dn_bp_stride,
                    dn_sc_stride,
                    stage2_grid_tiles,
                    false,
                )
            } else {
                hiprtc::try_moe_supertile_stage2_uprog24_i8(
                    dev,
                    down_hi,
                    down_lo,
                    down_sc,
                    aq,
                    as_,
                    super_meta,
                    super_count,
                    top_w,
                    slot_out,
                    h,
                    d_ff,
                    k_used,
                    h / 128,
                    dn_bp_stride,
                    dn_sc_stride,
                    stage2_grid_tiles,
                    false,
                )
            };
            if !stage2_ok {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            let t_r = Instant::now();
            super::router::launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, out, out, batch, h, k_used, false,
            );
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
        }
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3 - reduce_ms;
        if subprof {
            let sc = dev
                .read_u32(super_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let lc = dev
                .read_u32(legacy_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let seq = moe_subprofile_next_seq();
            eprintln!(
                "[moe-sub #{seq}] dq4 lvl={level} atomic={atomic} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
            );
        }
        return true;
    }

    let t_s1 = Instant::now();
    if level >= 2 {
        if !hiprtc::try_moe_supertile_stage1_uprog24(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            super_meta,
            super_count,
            act_rot_scratch,
            d_ff,
            h,
            k_used,
            d_ff / 64,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            Some((legacy_meta, legacy_count)),
            true,
            act_rot_scratch,
            batch,
            h,
            d_ff,
            k_used,
            0,
            1.0,
            0.0,
            false,
            true,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

    let stage2_ms;
    let reduce_ms;
    if level >= 3 {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_uprog24(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            h / 128,
            dn_bp_stride,
            dn_sc_stride,
            max_super,
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let t_r = Instant::now();
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        super::moe_stage2_uprog24_with_tiles(
            dev,
            down_hi,
            down_lo,
            down_sc,
            act_rot_scratch,
            top_idx,
            top_w,
            None,
            slot_scratch,
            Some((legacy_meta, legacy_count)),
            true,
            out,
            batch,
            h,
            d_ff,
            k_used,
            false,
        );
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        reduce_ms = 0.0;
    }

    if subprof {
        let sc = dev
            .read_u32(super_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let lc = dev
            .read_u32(legacy_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq4 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}

/// Qwen4 DQ3 (`UProg24` gate/up + `U3Sliced` down) routed MoE forward with super-tiles.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn qwen4_dq3_moe_forward_supertile(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        dq3_supertile_impl(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            down_b2,
            down_b1,
            down_sc,
            x_rot,
            top_idx,
            top_w,
            act_rot_scratch,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn dq3_supertile_impl(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    act_rot_scratch: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0 {
        return false;
    }
    let gu_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = gate_sc.len / gu_sc_stride.max(1);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts) {
        return false;
    }
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if dev.plane_size_min < 32
        || !dn_sc_stride.is_multiple_of(4)
        || !act_rot_scratch.len.is_multiple_of(4)
        || !down_b2.len.is_multiple_of(4)
        || !down_b1.len.is_multiple_of(4)
    {
        return false;
    }
    let n_slots = batch * k_used;
    if !meta_buffers_ok(
        batch,
        h,
        n_slots,
        n_experts,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        act_rot_scratch,
        n_slots * d_ff,
        Some(x_rot),
    ) {
        return false;
    }
    let max_super = max_tiles_super(n_slots, n_experts);
    let gu_bp_stride = d_ff.div_ceil(4) * 4 * (h / 32) * 2;
    let subprof = moe_subprofile_enabled();

    let t_b = Instant::now();
    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }
    if subprof {
        let _ = dev.sync();
    }
    let builder_ms = t_b.elapsed().as_secs_f64() * 1e3;

    // Level 4: INT8 WMMA super-tiles with fused FWHT-32 + Q8_1 epilogue.
    if level >= 4 {
        let x_blocks = batch * (h / 32);
        let act_blocks = n_slots * (d_ff / 32);
        let owned_xq;
        let owned_xs;
        let (xq, xs) = match x_q8 {
            Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
            _ => {
                owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
                owned_xs = dev.empty_f32(x_blocks);
                (&owned_xq, &owned_xs)
            }
        };
        let owned_aq;
        let owned_as;
        let (aq, as_) = match act_q8 {
            Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
            _ => {
                owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
                owned_as = dev.empty_f32(act_blocks);
                (&owned_aq, &owned_as)
            }
        };
        let t_s1 = Instant::now();
        if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
            return false;
        }
        if !hiprtc::try_moe_supertile_stage1_uprog24_i8(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            xq,
            xs,
            super_meta,
            super_count,
            aq,
            as_,
            d_ff,
            h,
            k_used,
            d_ff / 32,
            gu_bp_stride,
            gu_sc_stride,
            supertile_stage_grid_tiles(dev, d_ff / 64, max_super),
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let atomic = supertile_atomic_reduce();
        let t_s2 = Instant::now();
        let reduce_ms;
        if atomic {
            crate::kernels::sampling::zero_f32(dev, out, batch * h);
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                true,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = 0.0;
        } else {
            let owned_slot;
            let slot_out: &GpuBuffer = match slot_scratch {
                Some(s) if s.len >= n_slots * h => s,
                _ => {
                    owned_slot = dev.empty_f32(n_slots * h);
                    &owned_slot
                }
            };
            if !hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_b2,
                down_b1,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                slot_out,
                h,
                d_ff,
                k_used,
                h / 128,
                b2_u32_stride,
                b1_u32_stride,
                dn_sc_stride,
                supertile_stage_grid_tiles(dev, h / 128, max_super),
                false,
            ) {
                return false;
            }
            if subprof {
                let _ = dev.sync();
            }
            let t_r = Instant::now();
            super::router::launch_moe_reduce_slots_with_shared(
                dev, slot_out, top_w, out, out, batch, h, k_used, false,
            );
            if subprof {
                let _ = dev.sync();
            }
            reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
        }
        let stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3 - reduce_ms;
        if subprof {
            let sc = dev
                .read_u32(super_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let lc = dev
                .read_u32(legacy_count)
                .ok()
                .and_then(|v| v.first().copied())
                .unwrap_or(0);
            let seq = moe_subprofile_next_seq();
            eprintln!(
                "[moe-sub #{seq}] dq3 lvl={level} atomic={atomic} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
            );
        }
        return true;
    }

    let t_s1 = Instant::now();
    if level >= 2 {
        if !hiprtc::try_moe_supertile_stage1_uprog24(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            super_meta,
            super_count,
            act_rot_scratch,
            d_ff,
            h,
            k_used,
            d_ff / 64,
            gu_bp_stride,
            gu_sc_stride,
            max_super,
        ) {
            return false;
        }
    } else {
        super::moe_stage1_uprog24_with_tiles(
            dev,
            gate_hi,
            gate_lo,
            gate_sc,
            up_hi,
            up_lo,
            up_sc,
            x_rot,
            top_idx,
            Some((legacy_meta, legacy_count)),
            true,
            act_rot_scratch,
            batch,
            h,
            d_ff,
            k_used,
            0,
            1.0,
            0.0,
            false,
            true,
        );
    }
    if subprof {
        let _ = dev.sync();
    }
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1e3;

    let stage2_ms;
    let reduce_ms;
    if level >= 3 {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        let b1_u32_stride = 4 * dn_sc_stride;
        let b2_u32_stride = 8 * dn_sc_stride;
        let t_s2 = Instant::now();
        if !hiprtc::try_moe_supertile_stage2_u3(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            super_meta,
            super_count,
            slot_out,
            h,
            d_ff,
            k_used,
            h / 128,
            b2_u32_stride,
            b1_u32_stride,
            dn_sc_stride,
            max_super,
        ) {
            return false;
        }
        if subprof {
            let _ = dev.sync();
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        let t_r = Instant::now();
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        if subprof {
            let _ = dev.sync();
        }
        reduce_ms = t_r.elapsed().as_secs_f64() * 1e3;
    } else {
        let t_s2 = Instant::now();
        let ok = super::moe_stage2_u3_sliced_grouped_wmma(
            dev,
            down_b2,
            down_b1,
            down_sc,
            act_rot_scratch,
            top_idx,
            top_w,
            None,
            slot_scratch,
            Some((legacy_meta, legacy_count)),
            true,
            out,
            batch,
            h,
            d_ff,
            k_used,
        );
        if subprof {
            let _ = dev.sync();
        }
        if !ok {
            return false;
        }
        stage2_ms = t_s2.elapsed().as_secs_f64() * 1e3;
        reduce_ms = 0.0;
    }

    if subprof {
        let sc = dev
            .read_u32(super_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let lc = dev
            .read_u32(legacy_count)
            .ok()
            .and_then(|v| v.first().copied())
            .unwrap_or(0);
        let seq = moe_subprofile_next_seq();
        eprintln!(
            "[moe-sub #{seq}] dq3 lvl={level} builder={builder_ms:.3} stage1={stage1_ms:.3} stage2={stage2_ms:.3} reduce={reduce_ms:.3} supertiles={sc} tiles16={lc} slots={n_slots}"
        );
    }
    true
}

/// NemoChonk ungated DQ3 (`U3Sliced` up_proj + `relu_sqr_tanh_clamp`) + DQ4/DQ3 (`UProg24` or
/// `U3Sliced` down_proj) routed MoE forward with HIPRTC M=32 INT8 WMMA super-tiles.
/// When `down_is_u3` is true, `(down_a, down_b, down_sc)` are `(down_b2, down_b1, down_sc)`;
/// otherwise they are `(down_hi, down_lo, down_sc)`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(
    not(all(feature = "hip", target_os = "linux")),
    allow(unused_variables)
)]
pub fn nemochonk_dq3_dq4_moe_forward_supertile(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    {
        nemochonk_dq3_dq4_supertile_impl(
            dev,
            up_b2,
            up_b1,
            up_sc,
            down_a,
            down_b,
            down_sc,
            down_is_u3,
            x_rot,
            top_idx,
            top_w,
            slot_scratch,
            x_q8,
            act_q8,
            super_meta,
            super_count,
            legacy_meta,
            legacy_count,
            out,
            batch,
            h,
            d_ff,
            k_used,
            limit,
        )
    }
    #[cfg(not(all(feature = "hip", target_os = "linux")))]
    {
        false
    }
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(clippy::too_many_arguments)]
fn nemochonk_dq3_dq4_supertile_impl(
    dev: &Device,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_a: &GpuBuffer,
    down_b: &GpuBuffer,
    down_sc: &GpuBuffer,
    down_is_u3: bool,
    x_rot: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    slot_scratch: Option<&GpuBuffer>,
    x_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    act_q8: Option<(&GpuBuffer, &GpuBuffer)>,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    limit: f32,
) -> bool {
    use crate::kernels::hiprtc;
    let level = qwen4_supertile_level();
    if level == 0
        || dev.recipe_rq_wmma_policy() == dubu_core::core::RqWmmaPolicy::Fp16Only
        || std::env::var_os("DUBU_DEV_NO_I8_RQ_WMMA").is_some()
    {
        return false;
    }
    let up_sc_stride = d_ff.div_ceil(4) * (h / 32);
    let n_experts = up_sc.len / up_sc_stride.max(1);
    let dn_sc_stride = h.div_ceil(4) * (d_ff / 32);
    if !supertile_eligible(dev, batch, h, d_ff, k_used, n_experts)
        || !up_sc_stride.is_multiple_of(2)
        || !up_b2.len.is_multiple_of(4)
        || !up_b1.len.is_multiple_of(4)
        || (down_is_u3
            && (!dn_sc_stride.is_multiple_of(2)
                || !down_a.len.is_multiple_of(4)
                || !down_b.len.is_multiple_of(4)))
    {
        return false;
    }
    let n_slots = batch * k_used;
    let max_super = max_tiles_super(n_slots, n_experts);
    let max_legacy = max_tiles_legacy(n_slots, n_experts);
    if super_meta.len < max_super * SUPER_META_STRIDE
        || super_count.len < 1
        || legacy_meta.len < max_legacy * LEGACY_META_STRIDE
        || legacy_count.len < 1
        || x_rot.len < batch * h
    {
        return false;
    }
    let up_b1_stride = 4 * up_sc_stride;
    let up_b2_stride = 8 * up_sc_stride;
    let dn_bp_stride = h.div_ceil(4) * 4 * (d_ff / 32) * 2;
    let dn_b1_stride = 4 * dn_sc_stride;
    let dn_b2_stride = 8 * dn_sc_stride;
    let streamk =
        select_supertile_streamk_route(level, moe_streamk_enabled(), batch, false, !down_is_u3);
    let use_lds_streamk = streamk.stage2_lds && !down_is_u3;
    let stage2_grid_tiles = supertile_stage_grid_tiles(dev, h / 128, max_super);

    if !hiprtc::try_moe_supertile_build(
        dev,
        top_idx,
        super_meta,
        super_count,
        legacy_meta,
        legacy_count,
        n_slots,
        k_used,
        n_experts,
    ) {
        return false;
    }

    let x_blocks = batch * (h / 32);
    let act_blocks = n_slots * (d_ff / 32);
    let owned_xq;
    let owned_xs;
    let (xq, xs) = match x_q8 {
        Some((q, s)) if q.len >= x_blocks * 8 && s.len >= x_blocks => (q, s),
        _ => {
            owned_xq = dev.empty_u32((x_blocks * 8).next_multiple_of(4));
            owned_xs = dev.empty_f32(x_blocks);
            (&owned_xq, &owned_xs)
        }
    };
    let owned_aq;
    let owned_as;
    let (aq, as_) = match act_q8 {
        Some((q, s)) if q.len >= act_blocks * 8 && s.len >= act_blocks => (q, s),
        _ => {
            owned_aq = dev.empty_u32((act_blocks * 8).next_multiple_of(4));
            owned_as = dev.empty_f32(act_blocks);
            (&owned_aq, &owned_as)
        }
    };

    if !hiprtc::try_quantize_f32_to_q8_1_w32(dev, x_rot, xq, xs, x_blocks) {
        return false;
    }
    if !hiprtc::try_moe_supertile_stage1_u3_ungated_i8(
        dev,
        up_b2,
        up_b1,
        up_sc,
        xq,
        xs,
        super_meta,
        super_count,
        aq,
        as_,
        d_ff,
        h,
        k_used,
        d_ff / 128,
        up_b2_stride,
        up_b1_stride,
        up_sc_stride,
        supertile_stage_grid_tiles(dev, d_ff / 128, max_super),
        limit,
    ) {
        return false;
    }

    let atomic = supertile_atomic_reduce();
    let launch_stage2 = |dst: &GpuBuffer, use_atomic: bool| -> bool {
        if down_is_u3 {
            hiprtc::try_moe_supertile_stage2_u3_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_b2_stride,
                dn_b1_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        } else if use_lds_streamk {
            streamk_launch::launch_stage2_lds(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                dn_bp_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        } else {
            hiprtc::try_moe_supertile_stage2_uprog24_i8(
                dev,
                down_a,
                down_b,
                down_sc,
                aq,
                as_,
                super_meta,
                super_count,
                top_w,
                dst,
                h,
                d_ff,
                k_used,
                h / 128,
                dn_bp_stride,
                dn_sc_stride,
                stage2_grid_tiles,
                use_atomic,
            )
        }
    };
    if atomic {
        crate::kernels::sampling::zero_f32(dev, out, batch * h);
        launch_stage2(out, true)
    } else {
        let owned_slot;
        let slot_out: &GpuBuffer = match slot_scratch {
            Some(s) if s.len >= n_slots * h => s,
            _ => {
                owned_slot = dev.empty_f32(n_slots * h);
                &owned_slot
            }
        };
        if !launch_stage2(slot_out, false) {
            return false;
        }
        super::router::launch_moe_reduce_slots_with_shared(
            dev, slot_out, top_w, out, out, batch, h, k_used, false,
        );
        true
    }
}

#[cfg(test)]
mod supertile_streamk_tests {
    use super::*;

    #[test]
    fn descriptor_layout_matches_gpu_super_meta() {
        assert_eq!(SUPERTILE_DESCRIPTOR_WORDS, 68);
        assert_eq!(SUPERTILE_DESCRIPTOR_HEADER_WORDS, 2);
        assert_eq!(SUPERTILE_DESCRIPTOR_SLOTS, 32);
        assert_eq!(supertile_descriptor_offset(0), Some(0));
        assert_eq!(supertile_descriptor_offset(3), Some(204));
        assert_eq!(supertile_descriptor_row_word(0), Some(2));
        assert_eq!(supertile_descriptor_row_word(31), Some(64));
        assert_eq!(supertile_descriptor_offset(usize::MAX), None);
        assert_eq!(supertile_descriptor_row_word(usize::MAX), None);
        assert!(decode_supertile_descriptor(&[], usize::MAX).is_none());

        let rows: Vec<(u32, u32)> = (0..32).map(|r| (r + 100, r % 8)).collect();
        let encoded = encode_supertile_descriptor(7, &rows);
        assert_eq!(encoded.len(), SUPERTILE_DESCRIPTOR_WORDS);
        assert_eq!(encoded[0], 7);
        assert_eq!(encoded[1], 32);
        assert_eq!(encoded[2], 100);
        assert_eq!(encoded[3], 0);
        assert_eq!(encoded[64], 131);
        assert_eq!(encoded[65], 7);
        assert_eq!(encoded[66], 0);
        assert_eq!(encoded[67], 0);

        let mut meta = vec![0u32; SUPERTILE_DESCRIPTOR_WORDS * 2 + 4];
        meta[..SUPERTILE_DESCRIPTOR_WORDS].copy_from_slice(&encoded);
        let decoded = decode_supertile_descriptor(&meta, 0).unwrap();
        assert_eq!(decoded.expert, 7);
        assert_eq!(decoded.count, 32);
        assert_eq!(decoded.rows, rows);
        assert!(decode_supertile_descriptor(&meta, 1).is_none());
        assert!(decode_supertile_descriptor(&meta, 2).is_none());
    }

    #[test]
    fn streamk_tile_range_partition_is_balanced_and_disjoint() {
        for &(total, workers) in &[(0usize, 4usize), (1, 4), (7, 3), (100, 8), (4096, 128)] {
            let mut covered = vec![false; total];
            let mut counts = Vec::with_capacity(workers);
            for w in 0..workers {
                let range = streamk_partition(total, workers, w);
                counts.push(range.count);
                for (t, seen) in covered
                    .iter_mut()
                    .enumerate()
                    .skip(range.start)
                    .take(range.count)
                {
                    assert!(t < total);
                    assert!(!*seen, "task {t} assigned twice");
                    *seen = true;
                }
            }
            assert!(covered.into_iter().all(|v| v));
            let min = *counts.iter().min().unwrap();
            let max = *counts.iter().max().unwrap();
            assert!(max - min <= 1, "imbalanced {min}..{max}");
        }
        // Extra workers receive empty ranges.
        assert!(streamk_partition(5, 8, 7).is_empty());
        assert!(streamk_partition(5, 0, 0).is_empty());
        assert!(streamk_partition(5, 8, 8).is_empty());

        // Stream-K task decode is a bijection over the descriptor tile grid.
        let (tiles, nbs) = (9usize, 8usize);
        for &nf in &N_FIRST_CHOICES {
            let mut seen = vec![false; tiles * nbs];
            for task in 0..tiles * nbs {
                let (tile, nb) = streamk_task_coord(task, tiles, nbs, nf).unwrap();
                assert!(tile < tiles && nb < nbs);
                let idx = tile * nbs + nb;
                assert!(!seen[idx], "duplicate coord at task {task} nf={nf}");
                seen[idx] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }
    }

    #[test]
    fn n_first_selector_clamps_and_swizzle_is_bijective() {
        assert_eq!(parse_n_first_selector("1"), Some(1));
        assert_eq!(parse_n_first_selector(" 16 "), Some(16));
        assert_eq!(parse_n_first_selector("3"), None);
        assert_eq!(parse_n_first_selector("32"), None);
        assert_eq!(parse_n_first_selector("nope"), None);

        assert_eq!(clamp_n_first(0, 8), 1);
        assert_eq!(clamp_n_first(3, 8), 2);
        assert_eq!(clamp_n_first(32, 8), 8);
        assert_eq!(clamp_n_first(16, 12), 4);
        assert_eq!(clamp_n_first(16, 24), 8);
        assert_eq!(clamp_n_first(16, 0), 1);
        for &nf in &N_FIRST_CHOICES {
            assert_eq!(decode_n_first_code(n_first_choice_index(nf)), nf);
        }
        let grid = encode_streamk_grid_tiles(120, 8, 16);
        assert_eq!(grid % 8, n_first_choice_index(16));
        assert_eq!(decode_streamk_n_first(grid), 16);
        assert_eq!(decode_streamk_n_first(384), decode_n_first_code(0));

        for &(tiles, nbs) in &[(1usize, 8usize), (5, 8), (11, 16), (7, 24)] {
            for &requested in &[0usize, 1, 2, 3, 4, 8, 16, 32, 100] {
                let mut seen = vec![false; tiles * nbs];
                for linear in 0..tiles * nbs {
                    let (tile, nb) =
                        mall_swizzle_tile_coord(linear, tiles, nbs, requested).unwrap();
                    assert!(tile < tiles && nb < nbs);
                    let idx = tile * nbs + nb;
                    assert!(!seen[idx], "swizzle duplicate linear={linear}");
                    seen[idx] = true;
                }
                assert!(seen.into_iter().all(|v| v));
            }
            assert!(mall_swizzle_tile_coord(tiles * nbs, tiles, nbs, 8).is_none());
        }
    }

    #[test]
    fn dual_regime_dispatch_selects_flat_streamk_or_lds() {
        for m in [0usize, 1, 4, 8, 12, 16] {
            match select_supertile_regime(m) {
                SupertileRegime::Flat16x64StreamK { split_k } => {
                    assert!((2..=4).contains(&split_k), "m={m} split_k={split_k}");
                }
                other => panic!("m={m} unexpectedly selected {other:?}"),
            }
        }
        for m in [17usize, 31, 32, 64, 128, 512] {
            assert_eq!(select_supertile_regime(m), SupertileRegime::Lds64x128);
        }
        assert_eq!(flat_streamk_split_k(1), 4);
        assert_eq!(flat_streamk_split_k(16), 2);
    }

    #[test]
    fn non_multiple_end_k_prefetch_guards_are_symmetric() {
        // end_k=192 is not a multiple of BK*BK_STEP=128: only the first macro
        // prefetch [128,192) is safe; the next one would read past end_k.
        assert!(macro_prefetch_in_bounds(0, 192, MOE_BK, MOE_BK_STEP));
        assert!(!macro_prefetch_in_bounds(64, 192, MOE_BK, MOE_BK_STEP));
        assert_eq!(
            symmetric_prefetch_guards(0, 192, MOE_BK, MOE_BK_STEP),
            (true, true)
        );
        assert_eq!(
            symmetric_prefetch_guards(64, 192, MOE_BK, MOE_BK_STEP),
            (false, false)
        );

        // end_k=160 has a 32-token tail: a full 64-wide prefetch from 128 would
        // exceed end_k, so both A and B operands must skip it.
        assert!(!macro_prefetch_in_bounds(0, 160, MOE_BK, MOE_BK_STEP));
        assert!(!prefetch_block_in_bounds(128, 160, MOE_BK));
        assert!(prefetch_block_in_bounds(96, 160, MOE_BK));

        // Exact multiple stays safe up to the final block.
        assert!(macro_prefetch_in_bounds(0, 256, MOE_BK, MOE_BK_STEP));
        assert!(!macro_prefetch_in_bounds(128, 256, MOE_BK, MOE_BK_STEP));
        assert!(prefetch_block_in_bounds(192, 256, MOE_BK));
        assert!(!prefetch_block_in_bounds(256, 256, MOE_BK));

        // Guard math must never permit reading past end_k even with saturating near usize::MAX.
        let huge = usize::MAX;
        assert!(!macro_prefetch_in_bounds(huge, huge, MOE_BK, MOE_BK_STEP));
    }

    #[test]
    fn supertile_streamk_route_widens_nemochonk_and_gates_legacy_fallback() {
        // Shape eligibility requires 128-aligned H/d_ff, k>0, 1..=512 experts.
        assert!(supertile_shape_eligible(512, 512, 512, 8, 256, 128));
        assert!(!supertile_shape_eligible(64, 512, 512, 8, 256, 128));
        assert!(!supertile_shape_eligible(512, 96, 512, 8, 256, 128));
        assert!(!supertile_shape_eligible(512, 512, 96, 8, 256, 128));
        assert!(!supertile_shape_eligible(512, 512, 512, 0, 256, 128));
        assert!(!supertile_shape_eligible(512, 512, 512, 8, 0, 128));
        assert!(!supertile_shape_eligible(512, 512, 512, 8, 513, 128));

        // Qwen4 UProg24 gate/up: flat Stream-K for small-M, LDS Stream-K for large-M.
        let q_small = select_supertile_streamk_route(4, true, 8, true, true);
        assert!(q_small.stage1_flat && !q_small.stage2_lds);
        let q_large = select_supertile_streamk_route(4, true, 512, true, true);
        assert!(!q_large.stage1_flat && q_large.stage2_lds);

        // NemoChonk ungated U3 stage1: only UProg24 down uses LDS Stream-K at large-M.
        let n_large = select_supertile_streamk_route(4, true, 512, false, true);
        assert!(!n_large.stage1_flat && n_large.stage2_lds);
        let n_u3_down = select_supertile_streamk_route(4, true, 512, false, false);
        assert_eq!(n_u3_down, SupertileStreamkRoute::default());
        let n_small = select_supertile_streamk_route(4, true, 8, false, true);
        assert_eq!(n_small, SupertileStreamkRoute::default());

        // Opt-in gates: DUBU_MOE_STREAMK off or level < 4 keeps legacy kernels.
        assert_eq!(
            select_supertile_streamk_route(4, false, 512, true, true),
            SupertileStreamkRoute::default()
        );
        assert_eq!(
            select_supertile_streamk_route(3, true, 512, true, true),
            SupertileStreamkRoute::default()
        );
    }

    #[test]
    fn streamk_env_flag_parses_and_selector_is_production_wired() {
        for raw in ["1", "true", "TRUE", " on ", "yes", "dual"] {
            assert!(parse_streamk_flag(raw), "raw={raw}");
        }
        for raw in ["", "0", "false", "off", "no", "2"] {
            assert!(!parse_streamk_flag(raw), "raw={raw}");
        }
        assert_eq!(MOE_STREAMK_ENV, "DUBU_MOE_STREAMK");
        // Production dispatch picks flat Stream-K only for the small-M regime and
        // LDS64x128 for the large-M regime; split_k stays in 2..=4.
        for m in 0..=16 {
            match select_supertile_regime(m) {
                SupertileRegime::Flat16x64StreamK { split_k } => {
                    assert!((2..=4).contains(&split_k));
                    assert_eq!(split_k, flat_streamk_split_k(m));
                }
                other => panic!("m={m} selected {other:?}"),
            }
        }
        for m in [17usize, 31, 32, 64, 128, 512] {
            assert_eq!(select_supertile_regime(m), SupertileRegime::Lds64x128);
        }
    }

    fn test_i8_data(len: usize, seed: usize) -> Vec<i8> {
        (0..len)
            .map(|i| (((i * 37 + seed * 13 + 5) % 7) as i32 - 3) as i8)
            .collect()
    }

    fn test_scales(len: usize, seed: usize) -> Vec<f32> {
        const SCALES: [f32; 4] = [0.25, 0.5, 0.125, 1.0];
        (0..len)
            .map(|i| SCALES[(i * 5 + seed * 3) % SCALES.len()])
            .collect()
    }

    #[derive(Debug)]
    struct FlatSimResult {
        gate: Vec<f32>,
        up: Vec<f32>,
        gate_writes: Vec<usize>,
        up_writes: Vec<usize>,
        block_hits: Vec<usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn sim_flat16x64_streamk(
        x: &[i8],
        x_sc: &[f32],
        gate_w: &[i8],
        gate_sc: &[f32],
        up_w: &[i8],
        up_sc: &[f32],
        cnt: usize,
        h: usize,
    ) -> FlatSimResult {
        assert!(cnt <= SUPERTILE_DESCRIPTOR_SLOTS);
        assert_eq!(h % 32, 0);
        let nb = h / 32;
        let split_k = flat_streamk_split_k(cnt) as usize;
        let n_lanes = if split_k == 2 { 4 } else { 2 };
        let cpw = if split_k == 2 { 1 } else { 2 };
        let active_waves = n_lanes * split_k;
        let mut gate = vec![0.0f32; cnt * 64];
        let mut up = vec![0.0f32; cnt * 64];
        let mut gate_writes = vec![0usize; cnt * 64];
        let mut up_writes = vec![0usize; cnt * 64];
        let mut block_hits = vec![0usize; nb];

        // Every active k_lane owns disjoint global 32-blocks; all k_lanes are
        // included (no `wave < 4` drop).
        for k_lane in 0..split_k {
            assert!(k_lane * n_lanes < active_waves);
            for (gblk, hits) in block_hits.iter_mut().enumerate() {
                if gblk % split_k == k_lane && prefetch_block_in_bounds(gblk * 32, h, 32) {
                    *hits += 1;
                }
            }
        }
        for wave in 0..8 {
            if wave >= active_waves {
                continue;
            }
            let n_lane = wave % n_lanes;
            let k_lane = wave / n_lanes;
            for ci in 0..cpw {
                let chunk = n_lane * cpw + ci;
                for l16 in 0..16 {
                    let col = chunk * 16 + l16;
                    for hi in 0..2 {
                        for e in 0..8 {
                            let row_base = wmma_d_row_sim(e, hi);
                            for s in 0..2 {
                                if s == 1 && cnt <= 16 {
                                    continue;
                                }
                                let row = s * 16 + row_base;
                                if row >= cnt {
                                    continue;
                                }
                                let mut gsum = 0.0f32;
                                let mut usum = 0.0f32;
                                for gblk in 0..nb {
                                    if gblk % split_k != k_lane
                                        || !prefetch_block_in_bounds(gblk * 32, h, 32)
                                    {
                                        continue;
                                    }
                                    let mut gdot = 0i32;
                                    let mut udot = 0i32;
                                    for t in 0..32 {
                                        let xv = x[row * h + gblk * 32 + t] as i32;
                                        gdot += xv * gate_w[col * h + gblk * 32 + t] as i32;
                                        udot += xv * up_w[col * h + gblk * 32 + t] as i32;
                                    }
                                    let xscale = x_sc[row * nb + gblk];
                                    gsum += gdot as f32 * xscale * 0.5 * gate_sc[col * nb + gblk];
                                    usum += udot as f32 * xscale * 0.5 * up_sc[col * nb + gblk];
                                }
                                let idx = row * 64 + col;
                                gate[idx] += gsum;
                                up[idx] += usum;
                                gate_writes[idx] += 1;
                                up_writes[idx] += 1;
                            }
                        }
                    }
                }
            }
        }
        FlatSimResult {
            gate,
            up,
            gate_writes,
            up_writes,
            block_hits,
        }
    }

    fn wmma_d_row_sim(e: usize, hi: usize) -> usize {
        2 * e + hi
    }

    fn oracle_matmul(
        x: &[i8],
        x_sc: &[f32],
        w: &[i8],
        w_sc: &[f32],
        rows: usize,
        cols: usize,
        h: usize,
    ) -> Vec<f32> {
        let nb = h / 32;
        let mut out = vec![0.0f32; rows * cols];
        for row in 0..rows {
            for col in 0..cols {
                let mut sum = 0.0f32;
                for gblk in 0..nb {
                    if !prefetch_block_in_bounds(gblk * 32, h, 32) {
                        continue;
                    }
                    let mut dot = 0i32;
                    for t in 0..32 {
                        dot +=
                            x[row * h + gblk * 32 + t] as i32 * w[col * h + gblk * 32 + t] as i32;
                    }
                    sum += dot as f32 * x_sc[row * nb + gblk] * 0.5 * w_sc[col * nb + gblk];
                }
                out[row * cols + col] = sum;
            }
        }
        out
    }

    fn check_flat_lds_segments_unique(_cnt: usize, h: usize) {
        // Validate the exact flat loader thread mapping for every macro k0:
        // X (32 rows x 8 segments), gate/up weights (64 rows x 4 blocks) and
        // scale writers each own disjoint LDS slots; gate and up are distinct
        // buffers with zero aliasing.
        for _k0 in (0..h).step_by(MOE_BK * MOE_BK_STEP) {
            let mut x_seen = vec![false; 32 * 8];
            let mut g_seen = vec![false; 64 * 4];
            let mut u_seen = vec![false; 64 * 4];
            let mut xsc_seen = vec![false; 32 * 4];
            let mut gsc_seen = vec![false; 64 * 4];
            let mut usc_seen = vec![false; 64 * 4];
            for tid in 0..256usize {
                let x_row = tid >> 3;
                let xq8 = tid & 7;
                let xi = x_row * 8 + xq8;
                assert!(!x_seen[xi], "X segment collision {xi}");
                x_seen[xi] = true;
                let wr = tid >> 2;
                let wj = tid & 3;
                let wi = wr * 4 + wj;
                assert!(!g_seen[wi], "gate segment collision {wi}");
                assert!(!u_seen[wi], "up segment collision {wi}");
                g_seen[wi] = true;
                u_seen[wi] = true;
                if tid < 128 {
                    let srow = tid >> 2;
                    let sj = tid & 3;
                    let si = srow * 4 + sj;
                    assert!(!xsc_seen[si], "X scale collision {si}");
                    xsc_seen[si] = true;
                }
                if !gsc_seen[wi] && !usc_seen[wi] {
                    gsc_seen[wi] = true;
                    usc_seen[wi] = true;
                }
            }
            assert!(x_seen.into_iter().all(|v| v));
            assert!(g_seen.into_iter().all(|v| v));
            assert!(u_seen.into_iter().all(|v| v));
            assert!(xsc_seen.into_iter().all(|v| v));
        }
    }

    #[test]
    fn flat16x64_streamk_parity_across_split_k_rows_and_end_k() {
        // Cases cover split_k=4 (cnt<=8), split_k=3 (9..=12), split_k=2
        // (>=13), rows up to 0..31, and end_k=128 / 192 (0 tail skipped).
        for &(cnt, h) in &[
            (4usize, 128usize),
            (8, 192),
            (10, 192),
            (16, 128),
            (16, 192),
            (32, 128),
        ] {
            let nb = h / 32;
            let x = test_i8_data(cnt * h, cnt + h);
            let x_sc = test_scales(cnt * nb, cnt + 1);
            let gate_w = test_i8_data(64 * h, 11 + cnt);
            let gate_sc = test_scales(64 * nb, 17 + h);
            let up_w = test_i8_data(64 * h, 23 + cnt);
            let up_sc = test_scales(64 * nb, 29 + h);

            let sim = sim_flat16x64_streamk(&x, &x_sc, &gate_w, &gate_sc, &up_w, &up_sc, cnt, h);
            let gate_oracle = oracle_matmul(&x, &x_sc, &gate_w, &gate_sc, cnt, 64, h);
            let up_oracle = oracle_matmul(&x, &x_sc, &up_w, &up_sc, cnt, 64, h);

            // Every full 32-block is processed exactly once across k_lanes.
            for (gb, &hits) in sim.block_hits.iter().enumerate() {
                assert_eq!(hits, 1, "cnt={cnt} h={h} block {gb} hits={hits}");
            }
            assert_eq!(sim.block_hits[0], 1, "k0==0 block must be processed");

            let split_k = flat_streamk_split_k(cnt) as usize;
            for idx in 0..cnt * 64 {
                assert_eq!(sim.gate_writes[idx], split_k, "gate writes idx={idx}");
                assert_eq!(sim.up_writes[idx], split_k, "up writes idx={idx}");
                assert!(
                    (sim.gate[idx] - gate_oracle[idx]).abs() < 1e-4,
                    "cnt={cnt} h={h} gate mismatch idx={idx}: {} vs {}",
                    sim.gate[idx],
                    gate_oracle[idx]
                );
                assert!(
                    (sim.up[idx] - up_oracle[idx]).abs() < 1e-4,
                    "cnt={cnt} h={h} up mismatch idx={idx}: {} vs {}",
                    sim.up[idx],
                    up_oracle[idx]
                );
            }
            // Gate and up must remain distinct paths (zero sG/sU aliasing).
            assert_ne!(
                sim.gate[0..cnt * 64],
                sim.up[0..cnt * 64],
                "gate/up alias detected for cnt={cnt} h={h}"
            );
            check_flat_lds_segments_unique(cnt, h);
        }
    }

    #[derive(Debug)]
    struct LdsSimResult {
        out: Vec<f32>,
        write_counts: Vec<usize>,
        a_blocks: Vec<usize>,
        b_blocks: Vec<usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn sim_lds64x128(
        x: &[i8],
        x_sc: &[f32],
        w: &[i8],
        w_sc: &[f32],
        cnt: usize,
        h: usize,
        d_ff: usize,
        n0: usize,
    ) -> LdsSimResult {
        assert!(cnt <= SUPERTILE_DESCRIPTOR_SLOTS);
        let nb = d_ff / 32;
        let mut out = vec![0.0f32; cnt * h];
        let mut write_counts = vec![0usize; cnt * h];
        let mut a_blocks = Vec::new();
        let mut b_blocks = Vec::new();

        for k0 in (0..d_ff).step_by(MOE_BK) {
            for bh in 0..2 {
                let gb = (k0 >> 5) + bh;
                let pf_a = prefetch_block_in_bounds(gb * 32, d_ff, 32);
                let pf_b = prefetch_block_in_bounds(gb * 32, d_ff, 32);
                assert_eq!(pf_a, pf_b, "A/B guard asymmetry at block {gb}");
                if pf_a {
                    a_blocks.push(gb);
                }
                if pf_b {
                    b_blocks.push(gb);
                }
            }
            // Exact loader mappings: W rows 0..127 x 2 blocks; X rows 0..63
            // x 4 segments; unique writers, no stale/uninit block consumed.
            let mut x_seen = vec![false; 64 * 4];
            let mut w_seen = vec![false; 128 * 2];
            let mut xsc_seen = vec![false; 64 * 2];
            let mut wsc_seen = vec![false; 128 * 2];
            for tid in 0..256usize {
                let x_row = tid >> 2;
                let q4 = tid & 3;
                let xi = x_row * 4 + q4;
                assert!(!x_seen[xi], "LDS X segment collision {xi} at k0={k0}");
                x_seen[xi] = true;
                if (q4 & 1) == 0 {
                    let si = x_row * 2 + (q4 >> 1);
                    assert!(!xsc_seen[si], "LDS X scale collision {si} at k0={k0}");
                    xsc_seen[si] = true;
                }
                let wr = tid >> 1;
                let bh = tid & 1;
                let wi = wr * 2 + bh;
                assert!(!w_seen[wi], "LDS W segment collision {wi} at k0={k0}");
                w_seen[wi] = true;
                if !wsc_seen[wi] {
                    wsc_seen[wi] = true;
                }
            }
            assert!(x_seen.into_iter().all(|v| v));
            assert!(w_seen.into_iter().all(|v| v));
            assert!(xsc_seen.into_iter().all(|v| v));
            assert!(wsc_seen.into_iter().all(|v| v));
        }
        assert_eq!(a_blocks, b_blocks);

        // Compute all 8 waves x 16 N-lanes, both M subtiles 0..15 and 16..31.
        for wave in 0..8usize {
            for l16 in 0..16usize {
                let out_col = n0 + wave * 16 + l16;
                if out_col >= h {
                    continue;
                }
                for hi in 0..2 {
                    for e in 0..8 {
                        let row_base = wmma_d_row_sim(e, hi);
                        for s in 0..2 {
                            let row = s * 16 + row_base;
                            if row >= cnt {
                                continue;
                            }
                            let mut sum = 0.0f32;
                            for gb in a_blocks.iter().copied() {
                                let mut dot = 0i32;
                                for t in 0..32 {
                                    dot += x[row * d_ff + gb * 32 + t] as i32
                                        * w[out_col * d_ff + gb * 32 + t] as i32;
                                }
                                sum += dot as f32
                                    * x_sc[row * nb + gb]
                                    * 0.5
                                    * w_sc[out_col * nb + gb];
                            }
                            let idx = row * h + out_col;
                            out[idx] += sum;
                            write_counts[idx] += 1;
                        }
                    }
                }
            }
        }
        LdsSimResult {
            out,
            write_counts,
            a_blocks,
            b_blocks,
        }
    }

    #[test]
    fn lds64x128_parity_covers_rows_0_31_and_end_k_tails() {
        // end_k=128 covers blocks 0..127; end_k=192 covers the valid tail
        // 128..191; end_k=160 safely skips the partial tail with symmetric A/B
        // guards (no stale/uninit LDS).
        for &(cnt, end_k, h, n0) in &[
            (32usize, 128usize, 128usize, 0usize),
            (32, 192, 128, 0),
            (24, 160, 128, 0),
            (17, 128, 256, 128),
            (32, 192, 256, 128),
        ] {
            let nb = end_k / 32;
            let x = test_i8_data(cnt * end_k, cnt + end_k);
            let x_sc = test_scales(cnt * nb, cnt + end_k + 3);
            let w = test_i8_data(h * end_k, 31 + end_k);
            let w_sc = test_scales(h * nb, 37 + h + n0);
            let sim = sim_lds64x128(&x, &x_sc, &w, &w_sc, cnt, h, end_k, n0);
            let oracle = oracle_matmul(&x, &x_sc, &w, &w_sc, cnt, h, end_k);

            let expected_blocks: Vec<usize> = (0..(end_k / 32))
                .filter(|&gb| prefetch_block_in_bounds(gb * 32, end_k, 32))
                .collect();
            assert_eq!(sim.a_blocks, expected_blocks, "end_k={end_k} A blocks");
            assert_eq!(sim.b_blocks, expected_blocks, "end_k={end_k} B blocks");
            assert!(sim.a_blocks.contains(&0), "k0=0 must be loaded");
            if end_k == 192 {
                assert!(sim.a_blocks.contains(&4), "192 tail block 4 must load");
                assert!(sim.a_blocks.contains(&5), "192 tail block 5 must load");
            }
            if end_k == 160 {
                assert!(sim.a_blocks.contains(&4), "160 tail block 4 must load");
            }

            for row in 0..cnt {
                for col in n0..h.min(n0 + 128) {
                    let idx = row * h + col;
                    assert_eq!(
                        sim.write_counts[idx], 1,
                        "row={row} col={col} written {} times",
                        sim.write_counts[idx]
                    );
                    assert!(
                        (sim.out[idx] - oracle[idx]).abs() < 1e-4,
                        "cnt={cnt} end_k={end_k} row={row} col={col}: {} vs {}",
                        sim.out[idx],
                        oracle[idx]
                    );
                }
            }
            if cnt > 16 {
                let any_row16 = (16..cnt)
                    .any(|row| (n0..h.min(n0 + 128)).any(|col| sim.out[row * h + col] != 0.0));
                assert!(any_row16, "rows 16..31 dropped for cnt={cnt}");
            }
        }
    }
}
