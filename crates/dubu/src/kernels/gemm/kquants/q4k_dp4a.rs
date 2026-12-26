//! Q4_K SoA prefill GEMM paths for Qualcomm Adreno (`DUBU_Q4K_PREFILL_DP4A`).
//!
//! `Dp4a` (`=1` or default on validated Gemma4) uses `Q4_K` weights (nibble-packed SoA) x
//! `Q8_1` activations with integer `dp4a` (`dot4I8Packed` -> `OpSDot`) tiles, one 64-K
//! Q4_K chunk per barrier step. `F32Exact` (`=2`) is the exact-parity f32 fallback
//! (`gemm_64x64_q4k_f32_nib_kernel`).
//!
//! Default (env unset/empty) is `Dp4a` on Gemma4 (validated byte-exact greedy parity) and
//! `Off` (legacy `gemm_64x64_q4k_f32_vec4_kernel`) on Qwen3/other models, where Q8_1
//! activation rounding drifts greedy tokens; `=1` forces `Dp4a` with an opt-in warning.
//! Diagnostic layer/projection filters live in
//! `DUBU_Q4K_PREFILL_DP4A_{LAYERS,EXACT_LAYERS,PROJ,EXACT_PROJ}`.
//!
//! The device predicate is `Adreno && plane_dim == 64 && wgpu* && !wasm` and is scoped
//! to Q4_K SoA only.

use super::super::*;
use crate::kernels::backend::{Device, GpuBuffer};
use crate::kernels::fp16_util::{unpack_f16_hi, unpack_f16_lo};
use crate::kernels::q4k_scales::{decode_q4k_compact_words, q4k_soa_is_compact};
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Q4_K SoA prefill GEMM path selector (`DUBU_Q4K_PREFILL_DP4A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillDp4aMode {
    /// Default: legacy f32 vec4 kernel (env unset on non-validated models / `0`).
    Off,
    /// Q8_1 activation DP4A (`dot4I8Packed`) tile kernel (`=1`, or default on gemma4).
    Dp4a,
    /// Exact-parity f32 nibble-staged fallback (`=2`).
    F32Exact,
}

/// Model class for the per-model default of `DUBU_Q4K_PREFILL_DP4A`.
/// Only Gemma4 has validated byte-exact greedy parity with D1 and defaults on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillModel {
    /// Qwen3 and every other architecture: D1 default off unless forced with `=1`.
    Other,
    /// Gemma4: D1 validated byte-exact; default on when the env is unset.
    Gemma4,
}

impl Q4kPrefillModel {
    const fn index(self) -> usize {
        match self {
            Self::Other => 0,
            Self::Gemma4 => 1,
        }
    }

    pub const fn from_gemma4(is_gemma4: bool) -> Self {
        if is_gemma4 { Self::Gemma4 } else { Self::Other }
    }
}

thread_local! {
    static CURRENT_Q4K_PREFILL_MODEL: Cell<Q4kPrefillModel> =
        const { Cell::new(Q4kPrefillModel::Other) };
}

/// Current model class for arch-specific forward paths that do not pass a
/// [`Q4kPrefillSite`] layer/projection label.
pub fn current_q4k_prefill_model() -> Q4kPrefillModel {
    CURRENT_Q4K_PREFILL_MODEL.with(Cell::get)
}

/// RAII guard setting the model class for the duration of a forward pass.
pub struct Q4kPrefillModelGuard {
    prev: Q4kPrefillModel,
}

impl Q4kPrefillModelGuard {
    pub fn enter(model: Q4kPrefillModel) -> Self {
        let prev = CURRENT_Q4K_PREFILL_MODEL.with(|cur| cur.replace(model));
        Self { prev }
    }
}

impl Drop for Q4kPrefillModelGuard {
    fn drop(&mut self) {
        CURRENT_Q4K_PREFILL_MODEL.with(|cur| cur.set(self.prev));
    }
}

/// Projection role of a `Q4_K` prefill GEMM call site, used by the env-gated
/// layer/projection masks (`DUBU_Q4K_PREFILL_DP4A_{LAYERS,EXACT_LAYERS,PROJ,EXACT_PROJ}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillProj {
    AttnQ,
    AttnK,
    AttnV,
    AttnO,
    FfnGate,
    FfnUp,
    FfnDown,
    LmHead,
    /// Call site without layer/projection labelling (arch-specific prefill paths).
    Unspecified,
}

impl Q4kPrefillProj {
    fn bit(self) -> u16 {
        match self {
            Self::AttnQ => Q4K_PROJ_Q,
            Self::AttnK => Q4K_PROJ_K,
            Self::AttnV => Q4K_PROJ_V,
            Self::AttnO => Q4K_PROJ_O,
            Self::FfnGate => Q4K_PROJ_GATE,
            Self::FfnUp => Q4K_PROJ_UP,
            Self::FfnDown => Q4K_PROJ_DOWN,
            Self::LmHead => Q4K_PROJ_LM_HEAD,
            Self::Unspecified => 0,
        }
    }
}

/// Call-site context for masking the DP4A prefill path by layer/projection and
/// resolving the per-model default policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4kPrefillSite {
    pub layer: Option<usize>,
    pub total_layers: Option<usize>,
    pub proj: Q4kPrefillProj,
    /// Explicit model class; `None` inherits [`current_q4k_prefill_model`].
    pub model: Option<Q4kPrefillModel>,
}

impl Q4kPrefillSite {
    pub const fn layer(layer: usize, total_layers: usize, proj: Q4kPrefillProj) -> Self {
        Self {
            layer: Some(layer),
            total_layers: Some(total_layers),
            proj,
            model: None,
        }
    }

    pub const fn lm_head(total_layers: usize) -> Self {
        Self {
            layer: None,
            total_layers: Some(total_layers),
            proj: Q4kPrefillProj::LmHead,
            model: None,
        }
    }

    pub const fn unspecified() -> Self {
        Self {
            layer: None,
            total_layers: None,
            proj: Q4kPrefillProj::Unspecified,
            model: None,
        }
    }

    pub const fn with_model(mut self, model: Q4kPrefillModel) -> Self {
        self.model = Some(model);
        self
    }

    pub fn effective_model(self) -> Q4kPrefillModel {
        self.model.unwrap_or_else(current_q4k_prefill_model)
    }
}

const Q4K_PROJ_Q: u16 = 1 << 0;
const Q4K_PROJ_K: u16 = 1 << 1;
const Q4K_PROJ_V: u16 = 1 << 2;
const Q4K_PROJ_O: u16 = 1 << 3;
const Q4K_PROJ_GATE: u16 = 1 << 4;
const Q4K_PROJ_UP: u16 = 1 << 5;
const Q4K_PROJ_DOWN: u16 = 1 << 6;
const Q4K_PROJ_LM_HEAD: u16 = 1 << 7;
const Q4K_PROJ_ATTN: u16 = Q4K_PROJ_Q | Q4K_PROJ_K | Q4K_PROJ_V | Q4K_PROJ_O;
const Q4K_PROJ_QKV: u16 = Q4K_PROJ_Q | Q4K_PROJ_K | Q4K_PROJ_V;
const Q4K_PROJ_FFN: u16 = Q4K_PROJ_GATE | Q4K_PROJ_UP | Q4K_PROJ_DOWN;
const Q4K_PROJ_ALL: u16 = Q4K_PROJ_ATTN | Q4K_PROJ_FFN | Q4K_PROJ_LM_HEAD;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Q4kLayerTerm {
    All,
    First(usize),
    Last(usize),
    Middle(usize),
    Range(usize, usize),
    Stride { step: usize, offset: usize },
    Index(usize),
    BitMask(u128),
}

impl Q4kLayerTerm {
    fn matches(&self, layer: usize, total_layers: Option<usize>) -> bool {
        match *self {
            Self::All => true,
            Self::First(n) => layer < n,
            Self::Last(n) => total_layers.is_some_and(|total| layer.saturating_add(n) >= total),
            Self::Middle(n) => {
                total_layers.is_some_and(|total| layer >= n && layer.saturating_add(n) < total)
            }
            Self::Range(first, last) => layer >= first && layer <= last,
            Self::Stride { step, offset } => step > 0 && offset < step && layer % step == offset,
            Self::Index(idx) => layer == idx,
            Self::BitMask(bits) => layer < 128 && ((bits >> layer) & 1) == 1,
        }
    }
}

/// Layer-selector grammar: `all`, `none`, `N`, `A-B`, `first:N`, `last:N`,
/// `middle:N` (all but first/last N), `stride:K[:offset]`, `mask:HEX`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Q4kLayerSelector {
    specified: bool,
    terms: Vec<Q4kLayerTerm>,
}

impl Q4kLayerSelector {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        let Some(raw) = raw else {
            return Ok(Self {
                specified: false,
                terms: Vec::new(),
            });
        };
        let raw = raw.trim();
        if raw.is_empty() {
            return Ok(Self {
                specified: false,
                terms: Vec::new(),
            });
        }
        let mut terms = Vec::new();
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let lower = tok.to_ascii_lowercase();
            let term = if lower == "all" || lower == "*" {
                Q4kLayerTerm::All
            } else if lower == "none" {
                continue;
            } else if let Some(n) = layer_arg(&lower, "first")? {
                Q4kLayerTerm::First(n)
            } else if let Some(n) = layer_arg(&lower, "last")? {
                Q4kLayerTerm::Last(n)
            } else if let Some(n) = layer_arg(&lower, "middle")? {
                Q4kLayerTerm::Middle(n)
            } else if let Some(rest) = lower.strip_prefix("stride:") {
                let mut parts = rest.split(':');
                let step = parse_usize_arg(parts.next().unwrap_or(""), tok)?;
                if step == 0 {
                    return Err(format!("zero stride in layer token `{tok}`"));
                }
                let offset = match parts.next() {
                    Some(raw_off) => parse_usize_arg(raw_off, tok)?,
                    None => 0,
                };
                if parts.next().is_some() || offset >= step {
                    return Err(format!("invalid stride in layer token `{tok}`"));
                }
                Q4kLayerTerm::Stride { step, offset }
            } else if let Some(rest) = lower.strip_prefix("mask:") {
                let hex = rest.trim_start_matches("0x");
                if hex.is_empty() {
                    return Err(format!("empty bitmask in layer token `{tok}`"));
                }
                let bits = u128::from_str_radix(hex, 16)
                    .map_err(|_| format!("invalid hex bitmask in layer token `{tok}`"))?;
                Q4kLayerTerm::BitMask(bits)
            } else if let Some((a, b)) = lower.split_once('-') {
                let first = parse_usize_arg(a, tok)?;
                let last = parse_usize_arg(b, tok)?;
                if first > last {
                    return Err(format!("inverted layer range `{tok}`"));
                }
                Q4kLayerTerm::Range(first, last)
            } else {
                Q4kLayerTerm::Index(parse_usize_arg(&lower, tok)?)
            };
            terms.push(term);
        }
        Ok(Self {
            specified: true,
            terms,
        })
    }

    fn matches(&self, layer: usize, total_layers: Option<usize>) -> bool {
        self.terms.iter().any(|t| t.matches(layer, total_layers))
    }
}

fn layer_arg(raw: &str, prefix: &str) -> Result<Option<usize>, String> {
    let Some(rest) = raw.strip_prefix(prefix).and_then(|r| r.strip_prefix(':')) else {
        return Ok(None);
    };
    parse_usize_arg(rest, raw).map(Some)
}

fn parse_usize_arg(raw: &str, tok: &str) -> Result<usize, String> {
    raw.trim()
        .parse::<usize>()
        .map_err(|_| format!("invalid layer token `{tok}`"))
}

/// Projection-selector grammar (comma-separated union): `all`, `none`, `attn`,
/// `qkv`, `q`, `k`, `v`, `o`, `ffn`, `gate`, `up`, `down`, `lm_head` (also
/// `attn.q`/`ffn.gate` spellings).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Q4kProjSelector {
    specified: bool,
    mask: u16,
}

impl Q4kProjSelector {
    fn parse(raw: Option<&str>) -> Result<Self, String> {
        let Some(raw) = raw else {
            return Ok(Self {
                specified: false,
                mask: Q4K_PROJ_ALL,
            });
        };
        let raw = raw.trim();
        if raw.is_empty() {
            return Ok(Self {
                specified: false,
                mask: Q4K_PROJ_ALL,
            });
        }
        let mut mask = 0u16;
        for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let lower = tok.to_ascii_lowercase();
            let bits = match lower.as_str() {
                "all" | "*" => Q4K_PROJ_ALL,
                "none" => 0,
                "attn" => Q4K_PROJ_ATTN,
                "qkv" | "attn.qkv" | "attn_qkv" => Q4K_PROJ_QKV,
                "q" | "attn.q" | "attn_q" => Q4K_PROJ_Q,
                "k" | "attn.k" | "attn_k" => Q4K_PROJ_K,
                "v" | "attn.v" | "attn_v" => Q4K_PROJ_V,
                "o" | "attn.o" | "attn_o" | "attn_output" => Q4K_PROJ_O,
                "ffn" => Q4K_PROJ_FFN,
                "gate" | "ffn.gate" | "ffn_gate" => Q4K_PROJ_GATE,
                "up" | "ffn.up" | "ffn_up" => Q4K_PROJ_UP,
                "down" | "ffn.down" | "ffn_down" => Q4K_PROJ_DOWN,
                "lm_head" | "lmhead" | "output" => Q4K_PROJ_LM_HEAD,
                _ => return Err(format!("unknown projection token `{tok}`")),
            };
            mask |= bits;
        }
        Ok(Self {
            specified: true,
            mask,
        })
    }

    fn contains(&self, proj: Q4kPrefillProj) -> bool {
        let bit = proj.bit();
        bit != 0 && (self.mask & bit) != 0
    }
}

/// Parsed env layer/projection mask for the DP4A prefill path.
/// Unset selectors impose no restriction; any invalid token disables D1 entirely.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Q4kPrefillMask {
    layer_incl: Q4kLayerSelector,
    layer_excl: Q4kLayerSelector,
    proj_incl: Q4kProjSelector,
    proj_excl: Q4kProjSelector,
    invalid_reason: Option<String>,
}

impl Q4kPrefillMask {
    fn is_valid(&self) -> bool {
        self.invalid_reason.is_none()
    }

    /// Whether the DP4A prefill dispatch is allowed at `site` under this mask.
    /// Restrictive masks require matching layer/projection metadata; unscoped
    /// call sites (`Unspecified` projection or missing layer) are denied.
    fn allows(&self, site: Q4kPrefillSite) -> bool {
        if !self.is_valid() {
            return false;
        }
        let layer_restricted = self.layer_incl.specified || self.layer_excl.specified;
        if layer_restricted {
            let Some(layer) = site.layer else {
                return false;
            };
            let total = site.total_layers;
            if self.layer_incl.specified && !self.layer_incl.matches(layer, total) {
                return false;
            }
            if self.layer_excl.specified && self.layer_excl.matches(layer, total) {
                return false;
            }
        }
        let proj_restricted = self.proj_incl.specified || self.proj_excl.specified;
        if proj_restricted {
            if site.proj == Q4kPrefillProj::Unspecified {
                return false;
            }
            if self.proj_incl.specified && !self.proj_incl.contains(site.proj) {
                return false;
            }
            if self.proj_excl.specified && self.proj_excl.contains(site.proj) {
                return false;
            }
        }
        true
    }
}

pub(crate) fn parse_q4k_prefill_mask(
    layers: Option<&str>,
    exact_layers: Option<&str>,
    proj: Option<&str>,
    exact_proj: Option<&str>,
) -> Q4kPrefillMask {
    let mut errors = Vec::new();
    let parse_layer =
        |label: &str, raw: Option<&str>, errors: &mut Vec<String>| match Q4kLayerSelector::parse(
            raw,
        ) {
            Ok(sel) => sel,
            Err(err) => {
                errors.push(format!("{label}: {err}"));
                Q4kLayerSelector {
                    specified: true,
                    terms: Vec::new(),
                }
            }
        };
    let parse_proj = |label: &str, raw: Option<&str>, errors: &mut Vec<String>| {
        match Q4kProjSelector::parse(raw) {
            Ok(sel) => sel,
            Err(err) => {
                errors.push(format!("{label}: {err}"));
                Q4kProjSelector {
                    specified: true,
                    mask: 0,
                }
            }
        }
    };
    let layer_incl = parse_layer("DUBU_Q4K_PREFILL_DP4A_LAYERS", layers, &mut errors);
    let layer_excl = parse_layer(
        "DUBU_Q4K_PREFILL_DP4A_EXACT_LAYERS",
        exact_layers,
        &mut errors,
    );
    let proj_incl = parse_proj("DUBU_Q4K_PREFILL_DP4A_PROJ", proj, &mut errors);
    let proj_excl = parse_proj("DUBU_Q4K_PREFILL_DP4A_EXACT_PROJ", exact_proj, &mut errors);
    Q4kPrefillMask {
        layer_incl,
        layer_excl,
        proj_incl,
        proj_excl,
        invalid_reason: (!errors.is_empty()).then(|| errors.join("; ")),
    }
}

fn env_q4k_prefill_mask() -> &'static Q4kPrefillMask {
    static MASK: OnceLock<Q4kPrefillMask> = OnceLock::new();
    MASK.get_or_init(|| {
        let layers = std::env::var("DUBU_Q4K_PREFILL_DP4A_LAYERS").ok();
        let exact_layers = std::env::var("DUBU_Q4K_PREFILL_DP4A_EXACT_LAYERS").ok();
        let proj = std::env::var("DUBU_Q4K_PREFILL_DP4A_PROJ").ok();
        let exact_proj = std::env::var("DUBU_Q4K_PREFILL_DP4A_EXACT_PROJ").ok();
        let mask = parse_q4k_prefill_mask(
            layers.as_deref(),
            exact_layers.as_deref(),
            proj.as_deref(),
            exact_proj.as_deref(),
        );
        if let Some(reason) = &mask.invalid_reason {
            eprintln!(
                "dubu: invalid Q4K prefill DP4A layer/projection mask ({reason}); disabling DP4A prefill"
            );
        }
        mask
    })
}

/// Whether the env layer/projection mask allows the DP4A prefill dispatch at `site`.
pub fn q4k_prefill_dp4a_site_allowed(site: Q4kPrefillSite) -> bool {
    env_q4k_prefill_mask().allows(site)
}

/// Pure dispatch selection including a layer/projection mask (device + mode + kind + shape + site).
#[cfg(test)]
pub(crate) fn q4k_prefill_dp4a_site_dispatch_enabled(
    device_supported: bool,
    mode: Q4kPrefillDp4aMode,
    is_q4k_soa: bool,
    shape_ok: bool,
    mask: &Q4kPrefillMask,
    site: Q4kPrefillSite,
) -> bool {
    q4k_prefill_dp4a_dispatch_enabled(device_supported, mode, is_q4k_soa, shape_ok)
        && mask.allows(site)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q4kPrefillEnvSetting {
    Default,
    Off,
    Dp4a,
    F32Exact,
    Invalid,
}

fn parse_q4k_prefill_dp4a_env_setting(raw: Option<&str>) -> Q4kPrefillEnvSetting {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") => Q4kPrefillEnvSetting::Default,
        Some("0") | Some("false") | Some("off") | Some("no") => Q4kPrefillEnvSetting::Off,
        Some("1") | Some("true") | Some("on") | Some("yes") => Q4kPrefillEnvSetting::Dp4a,
        Some("2") => Q4kPrefillEnvSetting::F32Exact,
        _ => Q4kPrefillEnvSetting::Invalid,
    }
}

/// Resolve the prefill GEMM path with per-model default gating:
/// - `DUBU_Q4K_PREFILL_DP4A` unset/empty: `Dp4a` on `Gemma4` (validated byte-exact),
///   `Off` on `Qwen3`/other models (D1 drifts on Qwen greedy parity).
/// - `0|false|off|no`: `Off` everywhere.
/// - `1|true|on|yes`: force `Dp4a` (explicit opt-in; Qwen parity not guaranteed).
/// - `2`: exact-parity f32 fallback (`F32Exact`).
///
/// Any requested mode stays off unless the Adreno/wgpu Q4_K-SoA predicate holds;
/// invalid values resolve `Off`.
pub(crate) fn resolve_q4k_prefill_dp4a_mode(
    device_supported: bool,
    model: Q4kPrefillModel,
    raw: Option<&str>,
) -> Q4kPrefillDp4aMode {
    if !device_supported {
        return Q4kPrefillDp4aMode::Off;
    }
    match parse_q4k_prefill_dp4a_env_setting(raw) {
        Q4kPrefillEnvSetting::Default => match model {
            Q4kPrefillModel::Gemma4 => Q4kPrefillDp4aMode::Dp4a,
            Q4kPrefillModel::Other => Q4kPrefillDp4aMode::Off,
        },
        Q4kPrefillEnvSetting::Off | Q4kPrefillEnvSetting::Invalid => Q4kPrefillDp4aMode::Off,
        Q4kPrefillEnvSetting::Dp4a => Q4kPrefillDp4aMode::Dp4a,
        Q4kPrefillEnvSetting::F32Exact => Q4kPrefillDp4aMode::F32Exact,
    }
}

fn q4k_prefill_dp4a_env_raw() -> &'static Option<String> {
    static RAW: OnceLock<Option<String>> = OnceLock::new();
    RAW.get_or_init(|| std::env::var("DUBU_Q4K_PREFILL_DP4A").ok())
}

fn log_q4k_prefill_dp4a_decision_once(model: Q4kPrefillModel) {
    static LOGGED: [AtomicBool; 2] = [AtomicBool::new(false), AtomicBool::new(false)];
    if LOGGED[model.index()].swap(true, Ordering::Relaxed) {
        return;
    }
    let raw = q4k_prefill_dp4a_env_raw().as_deref();
    match parse_q4k_prefill_dp4a_env_setting(raw) {
        Q4kPrefillEnvSetting::Default => match model {
            Q4kPrefillModel::Gemma4 => tracing::warn!(
                "Q4_K prefill DP4A default-on for validated gemma4 (byte-exact greedy parity); set DUBU_Q4K_PREFILL_DP4A=0 to disable"
            ),
            Q4kPrefillModel::Other => tracing::warn!(
                "Q4_K prefill DP4A default-off for this model: only gemma4 is validated byte-exact; set DUBU_Q4K_PREFILL_DP4A=1 to force D1 (Qwen3 parity drifts), =2 for exact f32 fallback"
            ),
        },
        Q4kPrefillEnvSetting::Dp4a => match model {
            Q4kPrefillModel::Gemma4 => tracing::warn!(
                "Q4_K prefill DP4A forced on via DUBU_Q4K_PREFILL_DP4A=1 (gemma4 validated)"
            ),
            Q4kPrefillModel::Other => tracing::warn!(
                "Q4_K prefill DP4A forced on via DUBU_Q4K_PREFILL_DP4A=1; greedy parity is NOT validated on this model (Qwen3 drifts; use =2 for exact f32 fallback)"
            ),
        },
        Q4kPrefillEnvSetting::F32Exact => tracing::warn!(
            "Q4_K prefill DP4A exact f32 fallback enabled via DUBU_Q4K_PREFILL_DP4A=2 (byte-exact, slower)"
        ),
        Q4kPrefillEnvSetting::Off | Q4kPrefillEnvSetting::Invalid => {}
    }
}

/// Mode for the active device and `model` class.
pub fn q4k_prefill_dp4a_mode_for(dev: &Device, model: Q4kPrefillModel) -> Q4kPrefillDp4aMode {
    let supported = dev.supports_q4k_soa_dp4a();
    let raw = q4k_prefill_dp4a_env_raw().as_deref();
    let mode = resolve_q4k_prefill_dp4a_mode(supported, model, raw);
    if supported {
        log_q4k_prefill_dp4a_decision_once(model);
    }
    mode
}

/// Mode for the active device and current model class (thread-local guard).
pub fn q4k_prefill_dp4a_mode(dev: &Device) -> Q4kPrefillDp4aMode {
    q4k_prefill_dp4a_mode_for(dev, current_q4k_prefill_model())
}

/// Shape/buffer gate for the Q4_K SoA DP4A prefill GEMM (`cols % 256 == 0`, `batch >= 8`,
/// vec4-aligned `qs`/`x_q8_qs`, and sized Q8_1 scratch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_prefill_dp4a_shape_ok(
    batch: usize,
    rows: usize,
    cols: usize,
    qs_len: usize,
    scales_len: usize,
    x_len: usize,
    x_qs_len: usize,
    x_scales_len: usize,
    x_sums_len: usize,
) -> bool {
    if batch < 8 || rows == 0 || cols < 256 || !cols.is_multiple_of(256) {
        return false;
    }
    let total = batch * cols;
    let blocks = total / 32;
    x_len >= total
        && x_len.is_multiple_of(4)
        && qs_len >= rows * (cols / 8)
        && qs_len.is_multiple_of(4)
        && scales_len >= rows * (cols / 256) * 5
        && x_qs_len >= total / 4
        && x_qs_len.is_multiple_of(4)
        && x_scales_len >= blocks
        && x_sums_len >= blocks
}

/// Whether the Q4_K SoA DP4A prefill dispatch applies to a matrix of kind `is_q4k_soa` with
/// an already-successful device predicate and shape check.
pub(crate) fn q4k_prefill_dp4a_dispatch_enabled(
    device_supported: bool,
    mode: Q4kPrefillDp4aMode,
    is_q4k_soa: bool,
    shape_ok: bool,
) -> bool {
    device_supported && mode == Q4kPrefillDp4aMode::Dp4a && is_q4k_soa && shape_ok
}

/// Whether a `WeightMatrix::Q4KSoA` prefill call can try the DP4A path right now.
#[allow(clippy::too_many_arguments)]
pub(crate) fn q4k_prefill_dp4a_ready(
    dev: &Device,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_len: usize,
    scales_len: usize,
    x_len: usize,
    x_qs_len: usize,
    x_scales_len: usize,
    x_sums_len: usize,
    site: Q4kPrefillSite,
) -> bool {
    q4k_prefill_dp4a_dispatch_enabled(
        dev.supports_q4k_soa_dp4a(),
        q4k_prefill_dp4a_mode_for(dev, site.effective_model()),
        true,
        q4k_prefill_dp4a_shape_ok(
            batch,
            rows,
            cols,
            qs_len,
            scales_len,
            x_len,
            x_qs_len,
            x_scales_len,
            x_sums_len,
        ),
    )
}

/// Tile shape for the Q4_K SoA DP4A prefill GEMM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Q4kPrefillTile {
    T64x64,
    T64x32,
    T32x64,
}

impl Q4kPrefillTile {
    /// `(rows_tile, tokens_tile)`.
    pub(crate) const fn dims(self) -> (usize, usize) {
        match self {
            Self::T64x64 => (64, 64),
            Self::T64x32 => (64, 32),
            Self::T32x64 => (32, 64),
        }
    }

    /// Shared memory bytes per 64-K chunk: `rows_tile * (32 + 16) + tokens_tile * (64 + 16)`.
    pub(crate) const fn shared_bytes(self) -> usize {
        let (rows_tile, tokens_tile) = self.dims();
        rows_tile * (8 + 4) * 4 + tokens_tile * (16 + 4) * 4
    }
}

pub(crate) fn parse_q4k_prefill_tile(raw: Option<&str>) -> Option<Q4kPrefillTile> {
    match raw.map(str::trim) {
        Some("64x64") => Some(Q4kPrefillTile::T64x64),
        Some("64x32") => Some(Q4kPrefillTile::T64x32),
        Some("32x64") => Some(Q4kPrefillTile::T32x64),
        _ => None,
    }
}

fn q4k_prefill_tile_env() -> Option<Q4kPrefillTile> {
    static TILE: OnceLock<Option<Q4kPrefillTile>> = OnceLock::new();
    *TILE.get_or_init(|| {
        std::env::var("DUBU_DEV_Q4K_PREFILL_TILE")
            .ok()
            .as_deref()
            .and_then(|raw| parse_q4k_prefill_tile(Some(raw)))
    })
}

/// Pick the DP4A tile variant: `batch <= 32` uses the narrower token tile (`64x32`),
/// otherwise the full `64x64` tile (the `32x64` variant stays available via
/// `DUBU_DEV_Q4K_PREFILL_TILE=32x64` sweep override; it measured much slower on X2-90).
pub(crate) fn select_q4k_prefill_tile(
    batch: usize,
    _rows: usize,
    override_tile: Option<Q4kPrefillTile>,
) -> Q4kPrefillTile {
    if let Some(tile) = override_tile {
        return tile;
    }
    if batch <= 32 {
        Q4kPrefillTile::T64x32
    } else {
        Q4kPrefillTile::T64x64
    }
}

/// Grid + split-K geometry for a tile variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Q4kPrefillGrid {
    pub n_tiles: usize,
    pub m_tiles: usize,
    pub k_units: usize,
}

pub(crate) fn q4k_prefill_grid(
    batch: usize,
    rows: usize,
    cols: usize,
    tile: Q4kPrefillTile,
) -> Q4kPrefillGrid {
    let (rows_tile, tokens_tile) = tile.dims();
    Q4kPrefillGrid {
        n_tiles: rows.div_ceil(rows_tile),
        m_tiles: batch.div_ceil(tokens_tile),
        k_units: cols / 64,
    }
}

/// Shared Q4_K x Q8_1 DP4A tile body (`CubeDim = 128`, 16 or 8 row-groups x 4 rows,
/// 8 or 16 token-groups x `tok_pt` tokens). One 64-K Q4_K chunk (`BK_STEP = 2` legacy
/// 32-K blocks) per loop iteration, two `sync_cube()` per chunk.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gemm_q4k_q8_1_dp4a_tile_body(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] rows_tile: usize,
    #[comptime] tokens_tile: usize,
    #[comptime] compact: bool,
) {
    let tid = UNIT_POS_X as usize;
    let r_base = (CUBE_POS_X as usize) * rows_tile;
    let b_base = (CUBE_POS_Y as usize) * tokens_tile;
    let split_id = CUBE_POS_Z as usize;
    let ks = k_split as usize;
    let batch_u = batch as usize;
    let rows_u = rows as usize;
    let cols_u = cols as usize;
    let qk_blocks = cols_u / 256usize;
    let x_blocks = cols_u / 32usize;
    let k_chunks = qk_blocks * 4usize;
    let chunks_per_split = k_chunks.div_ceil(ks);
    let c_start = split_id * chunks_per_split;
    let c_end_raw = c_start + chunks_per_split;
    let c_end = select(c_end_raw < k_chunks, c_end_raw, k_chunks);
    let qs_vec4_stride = qk_blocks * 8usize;
    let x_vec4_stride = x_blocks * 2usize;

    let tr_count = comptime!(rows_tile / 4usize);
    let tg_count = comptime!(128usize / tr_count);
    let tok_pt = comptime!(tokens_tile / tg_count);
    let x_passes = comptime!((tokens_tile * 4usize) / 128usize);
    let acc_len = comptime!(4usize * tok_pt);

    // Transposed weight layout `[qword 0..8][row]` (scalar u32) puts the 16/8 lanes of a
    // wave that differ in `tr` on consecutive words (conflict-free LDS reads); scales stay
    // `sh_wdm[row]` as vec4 over consecutive rows. Activations are stored transposed as
    // `[qidx 0..4][token]` (vec4) so lanes that differ in `tg` hit consecutive vec4s.
    let mut sh_wq = Shared::<[u32]>::new_slice(comptime!(rows_tile * 8usize));
    let mut sh_wdm = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(rows_tile));
    let mut sh_xq = Shared::<[Vector<u32, Const<4>>]>::new_slice(comptime!(tokens_tile * 4usize));
    let mut sh_xds = Shared::<[Vector<f32, Const<4>>]>::new_slice(comptime!(tokens_tile));

    let tr = tid % tr_count;
    let tg = tid / tr_count;

    let mut acc = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..acc_len {
        acc[i] = 0.0f32;
    }

    if c_start < c_end {
        for cc in c_start..c_end {
            let sb = cc / 4usize;
            let chunk = cc % 4usize;

            // Weight qwords: one vec4 per thread (64-row tiles: 128 threads; 32-row: 64).
            if tid < rows_tile * 2usize {
                let lrow = tid / 2usize;
                let half = tid % 2usize;
                let gr = r_base + lrow;
                let qv = if gr < rows_u {
                    qs[gr * qs_vec4_stride + sb * 8usize + chunk * 2usize + half]
                } else {
                    Vector::new(0u32)
                };
                #[unroll]
                for i in 0..4usize {
                    sh_wq[(half * 4usize + i) * rows_tile + lrow] = qv.extract(i);
                }
            }
            // Weight scales: `(d1, m1, d2, m2)` per row per chunk.
            if tid < rows_tile {
                let lrow = tid;
                let gr = r_base + lrow;
                let (d1, m1, d2, m2) = if gr < rows_u {
                    if compact {
                        let rec = gr * (qk_blocks * 5usize) + sb * 5usize;
                        decode_q4k_compact_words(
                            scales_mins[rec],
                            scales_mins[rec + 1usize + chunk],
                        )
                    } else {
                        let sm_base = gr * (qk_blocks * 8usize) + sb * 8usize + chunk * 2usize;
                        let sm0 = scales_mins[sm_base];
                        let sm1 = scales_mins[sm_base + 1usize];
                        (
                            unpack_f16_lo(sm0),
                            unpack_f16_hi(sm0),
                            unpack_f16_lo(sm1),
                            unpack_f16_hi(sm1),
                        )
                    }
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_wdm[tid] = pack_f32_vec4(d1, m1, d2, m2);
            }
            // Activation qwords: 4 vec4 per token (2 Q8_1 blocks: lo 32 values, hi 32 values).
            #[unroll]
            for pass in 0..x_passes {
                let idx = tid + pass * 128usize;
                let tok_loc = idx / 4usize;
                let qidx = idx % 4usize;
                let gt = b_base + tok_loc;
                sh_xq[qidx * tokens_tile + tok_loc] = if gt < batch_u {
                    x_q8_qs[gt * x_vec4_stride + sb * 16usize + chunk * 4usize + qidx]
                } else {
                    Vector::new(0u32)
                };
            }
            // Activation scales + folded `x_scale * sum(q)` for both Q8_1 blocks.
            if tid < tokens_tile {
                let tok_loc = tid;
                let gt = b_base + tok_loc;
                let (xs_lo, xs_hi, xs_sum_lo, xs_sum_hi) = if gt < batch_u {
                    let blk = sb * 8usize + chunk * 2usize;
                    let sc_off = gt * x_blocks + blk;
                    let s_lo = x_q8_scales[sc_off];
                    let s_hi = x_q8_scales[sc_off + 1usize];
                    let sum_lo = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off]));
                    let sum_hi = f32::cast_from(i32::reinterpret(x_q8_sums[sc_off + 1usize]));
                    (s_lo, s_hi, s_lo * sum_lo, s_hi * sum_hi)
                } else {
                    (0.0f32, 0.0f32, 0.0f32, 0.0f32)
                };
                sh_xds[tid] = pack_f32_vec4(xs_lo, xs_hi, xs_sum_lo, xs_sum_hi);
            }
            sync_cube();

            let mut qreg = Array::<u32>::new(32usize);
            let mut wds = Array::<Vector<f32, Const<4>>>::new(4usize);
            #[unroll]
            for r in 0..4usize {
                let rl = tr + r * tr_count;
                wds[r] = sh_wdm[rl];
                #[unroll]
                for j in 0..8usize {
                    qreg[r * 8usize + j] = sh_wq[j * rows_tile + rl];
                }
            }
            #[unroll]
            for t in 0..tok_pt {
                let tl = tg + t * tg_count;
                let xl0 = sh_xq[tl];
                let xl1 = sh_xq[tokens_tile + tl];
                let xh0 = sh_xq[2usize * tokens_tile + tl];
                let xh1 = sh_xq[3usize * tokens_tile + tl];
                let xd = sh_xds[tl];
                let xs_lo = xd.extract(0usize);
                let xs_hi = xd.extract(1usize);
                let xs_sum_lo = xd.extract(2usize);
                let xs_sum_hi = xd.extract(3usize);
                #[unroll]
                for r in 0..4usize {
                    let mut s_lo = 0i32;
                    let mut s_hi = 0i32;
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl0.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh0.extract(wi)),
                            s_hi,
                        );
                    }
                    #[unroll]
                    for wi in 0..4usize {
                        let q = qreg[r * 8usize + 4usize + wi];
                        let lo = q & 0x0F0F_0F0Fu32;
                        let hi = (q >> 4u32) & 0x0F0F_0F0Fu32;
                        s_lo = dp4a(
                            i32::reinterpret(lo),
                            i32::reinterpret(xl1.extract(wi)),
                            s_lo,
                        );
                        s_hi = dp4a(
                            i32::reinterpret(hi),
                            i32::reinterpret(xh1.extract(wi)),
                            s_hi,
                        );
                    }
                    let wd = wds[r];
                    let d1 = wd.extract(0usize);
                    let m1 = wd.extract(1usize);
                    let d2 = wd.extract(2usize);
                    let m2 = wd.extract(3usize);
                    let ai = r * tok_pt + t;
                    let mut a = acc[ai];
                    a = fma(xs_lo * d1, f32::cast_from(s_lo), a);
                    a = fma(xs_hi * d2, f32::cast_from(s_hi), a);
                    a = fma(-m1, xs_sum_lo, a);
                    a = fma(-m2, xs_sum_hi, a);
                    acc[ai] = a;
                }
            }
            sync_cube();
        }
    }

    let out_base = split_id * batch_u * rows_u;
    #[unroll]
    for r in 0..4usize {
        let gr = r_base + tr + r * tr_count;
        if gr < rows_u {
            #[unroll]
            for t in 0..tok_pt {
                let gt = b_base + tg + t * tg_count;
                if gt < batch_u {
                    out[out_base + gt * rows_u + gr] = acc[r * tok_pt + t];
                }
            }
        }
    }
}

/// `64x64` Q4_K SoA x Q8_1 `dp4a` prefill tile (`8 KiB` shared, `CubeDim = 128`,
/// 4 rows x 8 tokens = 32 f32 accumulators per thread).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        64usize,
        compact,
    );
}

/// `64x32` Q4_K SoA x Q8_1 `dp4a` tile for small batches (`5.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_64x32_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        64usize,
        32usize,
        compact,
    );
}

/// `32x64` Q4_K SoA x Q8_1 `dp4a` tile for underfilled row grids (`6.5 KiB` shared, 4 rows x 4 tokens).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_q8_1_dp4a_32x64_kernel(
    qs: &[Vector<u32, Const<4>>],
    scales_mins: &[u32],
    x_q8_qs: &[Vector<u32, Const<4>>],
    x_q8_scales: &[f32],
    x_q8_sums: &[u32],
    out: &mut [f32],
    batch: u32,
    rows: u32,
    cols: u32,
    k_split: u32,
    #[comptime] compact: bool,
) {
    gemm_q4k_q8_1_dp4a_tile_body(
        qs,
        scales_mins,
        x_q8_qs,
        x_q8_scales,
        x_q8_sums,
        out,
        batch,
        rows,
        cols,
        k_split,
        32usize,
        64usize,
        compact,
    );
}

/// Launch the Q4_K SoA x Q8_1 `dp4a` prefill GEMM when the device/shape gate holds.
/// Consumes pre-quantized `(x_q8_qs, x_q8_scales, x_q8_sums)` (see `moe::quantize_f32_to_q8_1_sums`).
/// Returns `false` if the dispatch predicate does not hold (caller falls back).
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_q4k_soa_dp4a(
    dev: &Device,
    qs: &GpuBuffer,
    scales_mins: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !q4k_prefill_dp4a_ready(
        dev,
        batch,
        rows,
        cols,
        qs.len,
        scales_mins.len,
        batch * cols,
        x_q8_qs.len,
        x_q8_scales.len,
        x_q8_sums.len,
        Q4kPrefillSite::unspecified(),
    ) {
        return false;
    }
    let compact = q4k_soa_is_compact(scales_mins.len, rows, cols);
    let tile = select_q4k_prefill_tile(batch, rows, q4k_prefill_tile_env());
    debug_assert!(tile.shared_bytes() <= 8 * 1024);
    let grid = q4k_prefill_grid(batch, rows, cols, tile);
    let k_split = super::super::pick_gemm_ksplit(
        partial_scratch,
        grid.m_tiles,
        grid.n_tiles,
        grid.k_units,
        batch,
        rows,
        cols,
    );
    let target = if k_split > 1 {
        match partial_scratch {
            Some(ps) => ps,
            None => return false,
        }
    } else {
        out
    };
    let count = CubeCount::Static(grid.n_tiles as u32, grid.m_tiles as u32, k_split);
    let dim = CubeDim::new_1d(128);
    unsafe {
        match tile {
            Q4kPrefillTile::T64x64 => gemm_q4k_q8_1_dp4a_64x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
            Q4kPrefillTile::T64x32 => gemm_q4k_q8_1_dp4a_64x32_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
            Q4kPrefillTile::T32x64 => gemm_q4k_q8_1_dp4a_32x64_kernel::launch_unchecked(
                &dev.client,
                count,
                dim,
                qs.as_vec4_arg(),
                scales_mins.as_arg(),
                x_q8_qs.as_vec4_arg(),
                x_q8_scales.as_arg(),
                x_q8_sums.as_arg(),
                target.as_arg(),
                batch as u32,
                rows as u32,
                cols as u32,
                k_split,
                compact,
            ),
        }
    }
    dev.record_launch();
    if k_split > 1 {
        super::super::reduce_gemm_ksplit(dev, target, out, batch, rows, k_split);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_prefill_dp4a_env_mode_resolution() {
        // Model-gated default when env is unset/empty: Gemma4 default-on, others off.
        for raw in [None, Some(""), Some("  ")] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Gemma4, raw),
                Q4kPrefillDp4aMode::Dp4a,
                "raw={raw:?}"
            );
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, raw),
                Q4kPrefillDp4aMode::Off,
                "raw={raw:?}"
            );
        }
        // Explicit off disables even validated Gemma4.
        for raw in [Some("0"), Some("false"), Some("off"), Some(" NO ")] {
            for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
                assert_eq!(
                    resolve_q4k_prefill_dp4a_mode(true, model, raw),
                    Q4kPrefillDp4aMode::Off,
                    "model={model:?} raw={raw:?}"
                );
            }
        }
        // Explicit =1 forces Dp4a on every model (Qwen opt-in).
        for raw in [Some("1"), Some("true"), Some(" ON "), Some("yes")] {
            for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
                assert_eq!(
                    resolve_q4k_prefill_dp4a_mode(true, model, raw),
                    Q4kPrefillDp4aMode::Dp4a,
                    "model={model:?} raw={raw:?}"
                );
            }
        }
        // =2 is the exact-parity f32 fallback on every model.
        for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
            assert_eq!(
                resolve_q4k_prefill_dp4a_mode(true, model, Some("2")),
                Q4kPrefillDp4aMode::F32Exact
            );
        }
        // Invalid raw resolves Off.
        for raw in [Some("3"), Some("bogus")] {
            for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
                assert_eq!(
                    resolve_q4k_prefill_dp4a_mode(true, model, raw),
                    Q4kPrefillDp4aMode::Off,
                    "model={model:?} raw={raw:?}"
                );
            }
        }
        // Non-eligible device never enables any requested/default mode.
        for raw in [None, Some("0"), Some("1"), Some("2")] {
            for model in [Q4kPrefillModel::Other, Q4kPrefillModel::Gemma4] {
                assert_eq!(
                    resolve_q4k_prefill_dp4a_mode(false, model, raw),
                    Q4kPrefillDp4aMode::Off,
                    "model={model:?} raw={raw:?}"
                );
            }
        }
    }

    #[test]
    fn q4k_prefill_model_guard_and_site_inheritance() {
        assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Other);
        let site = Q4kPrefillSite::unspecified();
        assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
        {
            let _guard = Q4kPrefillModelGuard::enter(Q4kPrefillModel::Gemma4);
            assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Gemma4);
            assert_eq!(site.effective_model(), Q4kPrefillModel::Gemma4);
            assert_eq!(
                Q4kPrefillSite::layer(3, 61, Q4kPrefillProj::FfnUp).effective_model(),
                Q4kPrefillModel::Gemma4
            );
            // Explicit model on the site overrides the thread-local guard.
            assert_eq!(
                site.with_model(Q4kPrefillModel::Other).effective_model(),
                Q4kPrefillModel::Other
            );
            {
                let _inner = Q4kPrefillModelGuard::enter(Q4kPrefillModel::Other);
                assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
            }
            assert_eq!(site.effective_model(), Q4kPrefillModel::Gemma4);
        }
        assert_eq!(current_q4k_prefill_model(), Q4kPrefillModel::Other);
        assert_eq!(site.effective_model(), Q4kPrefillModel::Other);
    }

    fn mask_site(layer: usize, total: usize, proj: Q4kPrefillProj) -> Q4kPrefillSite {
        Q4kPrefillSite::layer(layer, total, proj)
    }

    #[test]
    fn q4k_prefill_mask_defaults_allow_all_scopes() {
        let mask = parse_q4k_prefill_mask(None, None, None, None);
        assert!(mask.is_valid());
        for proj in [
            Q4kPrefillProj::AttnQ,
            Q4kPrefillProj::AttnK,
            Q4kPrefillProj::AttnV,
            Q4kPrefillProj::AttnO,
            Q4kPrefillProj::FfnGate,
            Q4kPrefillProj::FfnUp,
            Q4kPrefillProj::FfnDown,
            Q4kPrefillProj::LmHead,
            Q4kPrefillProj::Unspecified,
        ] {
            assert!(mask.allows(mask_site(0, 36, proj)), "proj={proj:?}");
        }
        assert!(mask.allows(Q4kPrefillSite::unspecified()));
        assert!(mask.allows(Q4kPrefillSite::lm_head(36)));
        // Empty env values behave as unset.
        let empty = parse_q4k_prefill_mask(Some(""), Some(" "), Some(""), Some(""));
        assert!(empty.is_valid());
        assert!(empty.allows(mask_site(17, 36, Q4kPrefillProj::AttnO)));
        assert!(empty.allows(Q4kPrefillSite::unspecified()));
    }

    #[test]
    fn q4k_prefill_mask_layer_selectors() {
        let layer_ok = |mask: &Q4kPrefillMask, layer: usize| {
            mask.allows(mask_site(layer, 36, Q4kPrefillProj::AttnQ))
        };

        // Inclusion `first:2`: only the first two layers use D1.
        let mask = parse_q4k_prefill_mask(Some("first:2"), None, None, None);
        assert!(mask.is_valid());
        assert!(layer_ok(&mask, 0));
        assert!(layer_ok(&mask, 1));
        assert!(!layer_ok(&mask, 2));
        assert!(!layer_ok(&mask, 35));

        // Inclusion `last:2`: only the final two layers use D1.
        let mask = parse_q4k_prefill_mask(Some("last:2"), None, None, None);
        assert!(!layer_ok(&mask, 33));
        assert!(layer_ok(&mask, 34));
        assert!(layer_ok(&mask, 35));
        assert!(!layer_ok(&mask, 0));

        // Inclusion `middle:2`: all layers except the first and last two.
        let mask = parse_q4k_prefill_mask(Some("middle:2"), None, None, None);
        assert!(!layer_ok(&mask, 0));
        assert!(!layer_ok(&mask, 1));
        assert!(layer_ok(&mask, 2));
        assert!(layer_ok(&mask, 33));
        assert!(!layer_ok(&mask, 34));
        assert!(!layer_ok(&mask, 35));

        // `EXACT_LAYERS=middle:2` (default all minus first/last 2) is the complement.
        let mask = parse_q4k_prefill_mask(None, Some("middle:2"), None, None);
        assert!(layer_ok(&mask, 0));
        assert!(layer_ok(&mask, 1));
        assert!(!layer_ok(&mask, 2));
        assert!(!layer_ok(&mask, 33));
        assert!(layer_ok(&mask, 34));
        assert!(layer_ok(&mask, 35));

        // List/range/stride: `3,5-7,stride:10:2` -> {2,3,5,6,7,12,22,32}.
        let mask = parse_q4k_prefill_mask(Some("3,5-7,stride:10:2"), None, None, None);
        let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
        assert_eq!(allowed, vec![2, 3, 5, 6, 7, 12, 22, 32]);

        // `EXACT_LAYERS` subtracts from an inclusion selector.
        let mask = parse_q4k_prefill_mask(Some("0-9"), Some("first:2,7-8"), None, None);
        let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
        assert_eq!(allowed, vec![2, 3, 4, 5, 6, 9]);

        // Explicit `none` allows no layers.
        let mask = parse_q4k_prefill_mask(Some("none"), None, None, None);
        assert!((0..36).all(|l| !layer_ok(&mask, l)));

        // `mask:HEX` bitmask (bits 0 and 3).
        let mask = parse_q4k_prefill_mask(Some("mask:0x9"), None, None, None);
        let allowed: Vec<usize> = (0..36).filter(|l| layer_ok(&mask, *l)).collect();
        assert_eq!(allowed, vec![0, 3]);

        // `all` inclusion (default) minus `middle:2` restriction keeps the ends.
        let mask = parse_q4k_prefill_mask(Some("all"), Some("middle:2"), None, None);
        assert!((0..36).all(|l| layer_ok(&mask, l) == !(2..=33).contains(&l)));

        // Restrictive layer masks deny unscoped / layerless call sites.
        let mask = parse_q4k_prefill_mask(Some("middle:2"), None, None, None);
        assert!(!mask.allows(Q4kPrefillSite::unspecified()));
        assert!(!mask.allows(Q4kPrefillSite::lm_head(36)));
        // Default-include + exclusion also requires a layer to evaluate.
        let mask = parse_q4k_prefill_mask(None, Some("first:2"), None, None);
        assert!(!mask.allows(Q4kPrefillSite::unspecified()));

        // `last`/`middle` require a total layer count; without it they fail closed.
        let mask = parse_q4k_prefill_mask(Some("last:2"), None, None, None);
        let no_total = Q4kPrefillSite {
            layer: Some(35),
            total_layers: None,
            proj: Q4kPrefillProj::AttnQ,
            model: None,
        };
        assert!(!mask.allows(no_total));
    }

    #[test]
    fn q4k_prefill_mask_projection_selectors() {
        let proj_ok =
            |mask: &Q4kPrefillMask, proj: Q4kPrefillProj| mask.allows(mask_site(4, 36, proj));

        let attn = parse_q4k_prefill_mask(None, None, Some("attn"), None);
        assert!(attn.is_valid());
        for proj in [
            Q4kPrefillProj::AttnQ,
            Q4kPrefillProj::AttnK,
            Q4kPrefillProj::AttnV,
            Q4kPrefillProj::AttnO,
        ] {
            assert!(proj_ok(&attn, proj), "proj={proj:?}");
        }
        for proj in [
            Q4kPrefillProj::FfnGate,
            Q4kPrefillProj::FfnUp,
            Q4kPrefillProj::FfnDown,
            Q4kPrefillProj::LmHead,
            Q4kPrefillProj::Unspecified,
        ] {
            assert!(!proj_ok(&attn, proj), "proj={proj:?}");
        }

        // `EXACT_PROJ=attn` keeps D1 on FFN + lm_head only.
        let ffn = parse_q4k_prefill_mask(None, None, None, Some("attn"));
        assert!(ffn.is_valid());
        assert!(!proj_ok(&ffn, Q4kPrefillProj::AttnQ));
        assert!(!proj_ok(&ffn, Q4kPrefillProj::AttnO));
        assert!(proj_ok(&ffn, Q4kPrefillProj::FfnGate));
        assert!(proj_ok(&ffn, Q4kPrefillProj::FfnUp));
        assert!(proj_ok(&ffn, Q4kPrefillProj::FfnDown));
        assert!(ffn.allows(Q4kPrefillSite::lm_head(36)));
        assert!(!ffn.allows(Q4kPrefillSite::unspecified()));

        let qkv_gate = parse_q4k_prefill_mask(None, None, None, Some("qkv,ffn.gate"));
        for proj in [
            Q4kPrefillProj::AttnQ,
            Q4kPrefillProj::AttnK,
            Q4kPrefillProj::AttnV,
            Q4kPrefillProj::FfnGate,
        ] {
            assert!(!proj_ok(&qkv_gate, proj), "proj={proj:?}");
        }
        for proj in [
            Q4kPrefillProj::AttnO,
            Q4kPrefillProj::FfnUp,
            Q4kPrefillProj::FfnDown,
            Q4kPrefillProj::LmHead,
        ] {
            assert!(proj_ok(&qkv_gate, proj), "proj={proj:?}");
        }

        // Inclusion list with aliases: only `down`, `q`, and `lm_head`.
        let only = parse_q4k_prefill_mask(None, None, Some("ffn.down, attn.q ,lm_head"), None);
        assert!(only.is_valid());
        assert!(proj_ok(&only, Q4kPrefillProj::FfnDown));
        assert!(proj_ok(&only, Q4kPrefillProj::AttnQ));
        assert!(proj_ok(&only, Q4kPrefillProj::LmHead));
        assert!(!proj_ok(&only, Q4kPrefillProj::FfnUp));
        assert!(!proj_ok(&only, Q4kPrefillProj::AttnK));

        // Projection restriction does not require layer metadata on scoped sites.
        assert!(only.allows(mask_site(35, 36, Q4kPrefillProj::FfnDown)));
        // But unscoped projection sites fail closed.
        assert!(!only.allows(Q4kPrefillSite::unspecified()));

        // `all` minus `ffn` leaves attention + lm_head.
        let no_ffn = parse_q4k_prefill_mask(None, None, Some("all"), Some("ffn"));
        assert!(proj_ok(&no_ffn, Q4kPrefillProj::AttnQ));
        assert!(proj_ok(&no_ffn, Q4kPrefillProj::LmHead));
        assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnGate));
        assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnUp));
        assert!(!proj_ok(&no_ffn, Q4kPrefillProj::FfnDown));

        // Layer + projection restrictions combine (conjunction).
        let combo = parse_q4k_prefill_mask(Some("middle:2"), None, None, Some("attn"));
        assert!(combo.allows(mask_site(10, 36, Q4kPrefillProj::FfnUp)));
        assert!(!combo.allows(mask_site(10, 36, Q4kPrefillProj::AttnQ)));
        assert!(!combo.allows(mask_site(0, 36, Q4kPrefillProj::FfnUp)));
        assert!(!combo.allows(mask_site(35, 36, Q4kPrefillProj::FfnUp)));
    }

    #[test]
    fn q4k_prefill_mask_invalid_disables_dispatch() {
        let invalid_layer_tokens = [
            "first:abc",
            "first:",
            "last:-1",
            "middle:",
            "stride:0",
            "stride:4:4",
            "stride:4:1:0",
            "mask:",
            "mask:zz",
            "3-1",
            "7-",
            "-3",
            "all,bogus",
        ];
        for raw in invalid_layer_tokens {
            let mask = parse_q4k_prefill_mask(Some(raw), None, None, None);
            assert!(!mask.is_valid(), "raw={raw}");
            assert!(
                !mask.allows(mask_site(5, 36, Q4kPrefillProj::AttnQ)),
                "raw={raw}"
            );
            // Any mask restriction is bypassed by an invalid selector: D1 stays off.
            assert!(!mask.allows(Q4kPrefillSite::unspecified()), "raw={raw}");
        }
        for raw in ["bogus", "attn,bogus", "ffn.foo"] {
            let mask = parse_q4k_prefill_mask(None, None, None, Some(raw));
            assert!(!mask.is_valid(), "raw={raw}");
            assert!(
                !mask.allows(mask_site(5, 36, Q4kPrefillProj::FfnUp)),
                "raw={raw}"
            );
        }
        // Invalid exclusion selector also fails closed.
        let mask = parse_q4k_prefill_mask(None, Some("last:x"), None, None);
        assert!(!mask.is_valid());
        assert!(!mask.allows(mask_site(5, 36, Q4kPrefillProj::AttnQ)));
    }

    #[test]
    fn q4k_prefill_dp4a_site_dispatch_selection() {
        let ffn_only = parse_q4k_prefill_mask(None, None, None, Some("attn"));
        let ffn_site = mask_site(4, 36, Q4kPrefillProj::FfnUp);
        let attn_site = mask_site(4, 36, Q4kPrefillProj::AttnQ);

        assert!(q4k_prefill_dp4a_site_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true,
            &ffn_only,
            ffn_site,
        ));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true,
            &ffn_only,
            attn_site,
        ));

        let default = parse_q4k_prefill_mask(None, None, None, None);
        // Device predicate, mode, Q4_K SoA kind, and shape gate all still apply.
        assert!(q4k_prefill_dp4a_site_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true,
            &default,
            attn_site,
        ));
        for (dev, mode, q4k, shape) in [
            (false, Q4kPrefillDp4aMode::Dp4a, true, true),
            (true, Q4kPrefillDp4aMode::Off, true, true),
            (true, Q4kPrefillDp4aMode::F32Exact, true, true),
            (true, Q4kPrefillDp4aMode::Dp4a, false, true),
            (true, Q4kPrefillDp4aMode::Dp4a, true, false),
        ] {
            assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
                dev, mode, q4k, shape, &default, attn_site
            ));
        }
        // Restrictive mask denies unscoped calls even when the dispatch gates pass.
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true,
            &ffn_only,
            Q4kPrefillSite::unspecified(),
        ));
        // Invalid mask denies everything.
        let invalid = parse_q4k_prefill_mask(Some("bogus"), None, None, None);
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true,
            &invalid,
            ffn_site,
        ));
    }

    #[test]
    fn q4k_prefill_dp4a_model_default_dispatch() {
        let mask = parse_q4k_prefill_mask(None, None, None, None);
        let site = mask_site(4, 36, Q4kPrefillProj::FfnUp);
        // Unset env: Gemma4 resolves Dp4a and dispatches; Qwen3/other resolves Off.
        let gemma = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Gemma4, None);
        let other = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, None);
        assert!(q4k_prefill_dp4a_site_dispatch_enabled(
            true, gemma, true, true, &mask, site
        ));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true, other, true, true, &mask, site
        ));
        // =1 forces DP4A dispatch on non-validated models; =2 never dispatches D1.
        let forced = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, Some("1"));
        assert!(q4k_prefill_dp4a_site_dispatch_enabled(
            true, forced, true, true, &mask, site
        ));
        let exact = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Other, Some("2"));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true, exact, true, true, &mask, site
        ));
        // =0 disables even the validated model.
        let off = resolve_q4k_prefill_dp4a_mode(true, Q4kPrefillModel::Gemma4, Some("0"));
        assert!(!q4k_prefill_dp4a_site_dispatch_enabled(
            true, off, true, true, &mask, site
        ));
    }

    #[test]
    fn q4k_prefill_dp4a_requires_q4k_soa_and_shape() {
        // Device + mode + Q4_K SoA kind + shape all required.
        assert!(q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            false,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Off,
            true,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::F32Exact,
            true,
            true
        ));
        // Only `WeightMatrix::Q4KSoA` (not Q4KDirect/Q5K/Q6K/Q8_0) may dispatch.
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            false,
            true
        ));
        assert!(!q4k_prefill_dp4a_dispatch_enabled(
            true,
            Q4kPrefillDp4aMode::Dp4a,
            true,
            false
        ));

        let (batch, rows, cols) = (64usize, 128usize, 512usize);
        let total = batch * cols;
        let ok = |b, r, c, ql, sl, xl, qsl, scl, suml| {
            q4k_prefill_dp4a_shape_ok(b, r, c, ql, sl, xl, qsl, scl, suml)
        };
        let good = (
            rows * cols / 8,
            rows * (cols / 256) * 5,
            total,
            total / 4,
            total / 32,
            total / 32,
        );
        assert!(ok(
            batch, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
        ));
        // batch >= 8, cols multiple of 256, rows > 0.
        assert!(!ok(
            7, rows, cols, good.0, good.1, good.2, good.3, good.4, good.5
        ));
        assert!(!ok(
            batch, rows, 384, good.0, 0, good.2, good.3, good.4, good.5
        ));
        assert!(!ok(batch, 0, cols, 0, 0, good.2, good.3, good.4, good.5));
        // Vec4 alignment + scratch sizing.
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0 + 1,
            good.1,
            good.2,
            good.3,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total - 1,
            good.3,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3 + 1,
            good.4,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3,
            good.4 - 1,
            good.5
        ));
        assert!(!ok(
            batch,
            rows,
            cols,
            good.0,
            good.1,
            total,
            good.3,
            good.4,
            good.5 - 1
        ));
    }

    #[test]
    fn q4k_prefill_dp4a_tile_geometry_and_shared_budget() {
        assert_eq!(Q4kPrefillTile::T64x64.dims(), (64, 64));
        assert_eq!(Q4kPrefillTile::T64x32.dims(), (64, 32));
        assert_eq!(Q4kPrefillTile::T32x64.dims(), (32, 64));
        // 4 KiB per 32-K unit -> 4 WGs per 32 KiB shared budget on 64x64.
        assert_eq!(Q4kPrefillTile::T64x64.shared_bytes(), 8192);
        assert_eq!(Q4kPrefillTile::T64x32.shared_bytes(), 5632);
        assert_eq!(Q4kPrefillTile::T32x64.shared_bytes(), 6656);
        assert_eq!(
            parse_q4k_prefill_tile(Some("64x64")),
            Some(Q4kPrefillTile::T64x64)
        );
        assert_eq!(
            parse_q4k_prefill_tile(Some("64x32")),
            Some(Q4kPrefillTile::T64x32)
        );
        assert_eq!(
            parse_q4k_prefill_tile(Some("32x64")),
            Some(Q4kPrefillTile::T32x64)
        );
        assert_eq!(parse_q4k_prefill_tile(Some("bogus")), None);
        assert_eq!(parse_q4k_prefill_tile(None), None);

        // Auto selection: small batches use 64x32; prefill batches use 64x64.
        assert_eq!(
            select_q4k_prefill_tile(32, 4096, None),
            Q4kPrefillTile::T64x32
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 4096, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 5376, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(64, 21504, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(128, 4096, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(128, 5376, None),
            Q4kPrefillTile::T64x64
        );
        assert_eq!(
            select_q4k_prefill_tile(16, 5376, None),
            Q4kPrefillTile::T64x32
        );
        // Explicit override wins.
        assert_eq!(
            select_q4k_prefill_tile(128, 4096, Some(Q4kPrefillTile::T64x32)),
            Q4kPrefillTile::T64x32
        );

        // Grid geometry: gemma-4-31B down shape pp64 / pp128 and 32x64 row doubling.
        let g64 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T64x64);
        assert_eq!(g64.n_tiles, 84);
        assert_eq!(g64.m_tiles, 1);
        assert_eq!(g64.k_units, 5376 / 64);
        let g32 = q4k_prefill_grid(64, 5376, 5376, Q4kPrefillTile::T32x64);
        assert_eq!(g32.n_tiles, 168);
        assert_eq!(g32.k_units, 84);
        let p128 = q4k_prefill_grid(128, 5376, 5376, Q4kPrefillTile::T64x64);
        assert_eq!(p128.m_tiles, 2);
        assert_eq!(p128.n_tiles, 84);
        // 64x32 small-batch tile covers batch 32 in one token tile.
        let small = q4k_prefill_grid(32, 4096, 4096, Q4kPrefillTile::T64x32);
        assert_eq!(small.m_tiles, 1);
        assert_eq!(small.n_tiles, 64);
    }

    /// CPU reference of Q8_1 quantization + integer sums and the Q4_K chunk dot math.
    /// `(q_sum, dot_low, dot_high)` per block.
    fn q8_1_ref(x: &[f32]) -> (i32, Vec<i32>, f32) {
        let amax = x.iter().fold(0.0f32, |m, v| f32::max(m, v.abs()));
        let d = amax / 127.0f32;
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let q: Vec<i32> = x
            .iter()
            .map(|v| (v * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32)
            .collect();
        let sum: i32 = q.iter().sum();
        (sum, q, d)
    }

    #[test]
    fn q8_1_sums_and_q4k_chunk_scale_math_reference() {
        let x: Vec<f32> = (0..32usize)
            .map(|i| ((i as f32) * 0.37).sin() * 1.7)
            .collect();
        let (sum, q, xs) = q8_1_ref(&x);
        assert_eq!(sum, q.iter().sum::<i32>());
        assert!(q.iter().all(|&v| (-127..=127).contains(&v)));
        assert!((xs - x.iter().map(|v| v.abs()).fold(0.0f32, f32::max) / 127.0).abs() < 1e-7);

        // One 32-value nibble half: int dot and min correction vs dequantized reference.
        let nibbles: Vec<u32> = (0..32usize).map(|i| ((i * 5 + 3) % 16) as u32).collect();
        let d = 0.031f32;
        let m = 0.17f32;
        let dot: i32 = nibbles
            .iter()
            .zip(q.iter())
            .map(|(&n, &qv)| n as i32 * qv)
            .sum();
        let folded = xs * sum as f32;
        let kernel_style = xs * d * dot as f32 - m * folded;
        let dequant: f32 = nibbles
            .iter()
            .zip(q.iter())
            .map(|(&n, &qv)| (d * n as f32 - m) * qv as f32)
            .sum();
        let reference = dequant * xs;
        assert!(
            (kernel_style - reference).abs() < 1e-4,
            "kernel-style {kernel_style} vs reference {reference}"
        );

        // Packed 4-byte dp4a order matches `q & 0x0F0F0F0F` / `(q >> 4) & 0x0F0F0F0F`.
        let mut lo_words = [0u32; 8];
        let mut hi_words = [0u32; 8];
        for j in 0..8usize {
            for b in 0..4usize {
                lo_words[j] |= nibbles[j * 4 + b] << (b * 8);
                hi_words[j] |= ((j * 4 + b) as u32 % 16) << (b * 8 + 4);
            }
        }
        let packed_lo: u32 = lo_words[0] & 0x0F0F_0F0Fu32;
        assert_eq!(packed_lo & 0xFF, nibbles[0]);
        assert_eq!((packed_lo >> 8) & 0xFF, nibbles[1]);
        assert_eq!((packed_lo >> 16) & 0xFF, nibbles[2]);
        assert_eq!((packed_lo >> 24) & 0xFF, nibbles[3]);
        let packed_hi = (hi_words[0] >> 4u32) & 0x0F0F_0F0Fu32;
        assert_eq!(packed_hi & 0xFF, 0);
        assert_eq!((packed_hi >> 8) & 0xFF, 1);
        assert_eq!((packed_hi >> 16) & 0xFF, 2);
        assert_eq!((packed_hi >> 24) & 0xFF, 3);
    }

    #[cfg(feature = "wgpu")]
    fn compile_kernel_wgsl(kernel: impl cubecl::CubeKernel, supports_wgsl_dp4a: bool) -> String {
        use cubecl::wgpu::WgslCompiler;
        use cubecl::{Compiler, WgpuCompilationOptions};

        let options = WgpuCompilationOptions {
            supports_wgsl_dp4a,
            ..Default::default()
        };
        WgslCompiler
            .compile(kernel.define(), &options)
            .expect("kernel compiles")
            .to_string()
    }

    #[cfg(feature = "wgpu")]
    fn offline_properties() -> cubecl::prelude::DeviceProperties {
        use cubecl::ir::{
            DeviceIdentity, HardwareProperties, MemoryDeviceProperties, VectorSize,
            features::Features,
        };
        use cubecl::prelude::DeviceProperties;
        use cubecl::profile::TimingMethod;

        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            max_unit_register_count: None,
            plane_size_min: 64,
            plane_size_max: 64,
            max_bindings: 32,
            max_shared_memory_size: 65536,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        DeviceProperties::new(
            Features::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity {
                name: "offline".to_string(),
                fingerprint: "offline".to_string(),
                physical: None,
            },
        )
    }

    #[cfg(feature = "wgpu")]
    fn compile_d1_wgsl(tile: Q4kPrefillTile, compact: bool) -> String {
        use std::sync::Arc;

        use cubecl::ir::{
            ElemType, FloatKind, IntKind, UIntKind,
            features::TypeUsage,
            settings::{ExecutionMode, KernelSettings},
        };
        use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};

        let mut props = offline_properties();
        props.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::Int(IntKind::I32),
            ElemType::UInt(UIntKind::U32),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            props.register_type_usage(ty, TypeUsage::all());
        }
        let settings = KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let buf = || BufferCompilationArg { inplace: None };
        let props = Arc::new(props);
        let target = Arc::new(TargetProperties::default());
        match tile {
            Q4kPrefillTile::T64x64 => {
                let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
            Q4kPrefillTile::T64x32 => {
                let kernel = gemm_q4k_q8_1_dp4a_64x32_kernel::GemmQ4kQ81Dp4a64x32Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
            Q4kPrefillTile::T32x64 => {
                let kernel = gemm_q4k_q8_1_dp4a_32x64_kernel::GemmQ4kQ81Dp4a32x64Kernel::new(
                    settings,
                    props,
                    target,
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    buf(),
                    (),
                    (),
                    (),
                    (),
                    compact,
                );
                compile_kernel_wgsl(kernel, true)
            }
        }
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn q4k_prefill_dp4a_wgsl_uses_dot4_i8_packed() {
        let wgsl_64 = compile_d1_wgsl(Q4kPrefillTile::T64x64, true);
        // 4 rows x 8 tokens x (2 vec4 x 4 lanes x 2 halves) = 512 packed dots.
        assert_eq!(
            wgsl_64.matches("dot4I8Packed(").count(),
            512,
            "expected 512 native dp4a per 64x64 kernel"
        );
        assert!(
            !wgsl_64.contains("0x80u"),
            "dp4a polyfill must not be emitted"
        );
        assert!(
            !wgsl_64.contains("var<private>"),
            "transposed weight/accumulator arrays must scalarize into registers"
        );
        // Tile variants halve tokens/rows -> 256 packed dots each.
        for tile in [Q4kPrefillTile::T64x32, Q4kPrefillTile::T32x64] {
            let wgsl = compile_d1_wgsl(tile, true);
            assert_eq!(
                wgsl.matches("dot4I8Packed(").count(),
                256,
                "expected 256 packed dots for {tile:?}"
            );
            assert!(!wgsl.contains("0x80u"));
            assert!(
                !wgsl.contains("var<private>"),
                "arrays must scalarize for {tile:?}"
            );
        }
        // Legacy scale path compiles too and still uses native dp4a (compact switches only loader).
        let wgsl_legacy = compile_d1_wgsl(Q4kPrefillTile::T64x64, false);
        assert!(wgsl_legacy.contains("dot4I8Packed("));
        // Without native dp4a support the WGSL polyfill is emitted instead.
        let mut props = offline_properties();
        props.register_address_type(cubecl::prelude::AddressType::U32);
        for ty in [
            cubecl::ir::ElemType::Index,
            cubecl::ir::ElemType::Int(cubecl::ir::IntKind::I32),
            cubecl::ir::ElemType::UInt(cubecl::ir::UIntKind::U32),
            cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32),
            cubecl::ir::ElemType::Bool,
        ] {
            props.register_type_usage(ty, cubecl::ir::features::TypeUsage::all());
        }
        let settings = cubecl::ir::settings::KernelSettings::new(
            *cubecl::prelude::CubeDim::new_1d(128),
            cubecl::ir::settings::ExecutionMode::Unchecked,
            cubecl::prelude::AddressType::U32,
        );
        let kernel = gemm_q4k_q8_1_dp4a_64x64_kernel::GemmQ4kQ81Dp4a64x64Kernel::new(
            settings,
            std::sync::Arc::new(props),
            std::sync::Arc::new(cubecl::prelude::TargetProperties::default()),
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            cubecl::prelude::BufferCompilationArg { inplace: None },
            (),
            (),
            (),
            (),
            true,
        );
        let polyfill = compile_kernel_wgsl(kernel, false);
        assert!(!polyfill.contains("dot4I8Packed("));
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn q4k_prefill_d2_wgsl_compiles_exact_no_contraction() {
        use std::sync::Arc;

        use cubecl::ir::{
            ElemType, FloatKind, IntKind, UIntKind,
            features::TypeUsage,
            settings::{ExecutionMode, KernelSettings},
        };
        use cubecl::prelude::{AddressType, BufferCompilationArg, CubeDim, TargetProperties};
        use cubecl::wgpu::WgslCompiler;
        use cubecl::{Compiler, WgpuCompilationOptions};

        let mut props = offline_properties();
        props.register_address_type(AddressType::U32);
        for ty in [
            ElemType::Index,
            ElemType::Int(IntKind::I32),
            ElemType::UInt(UIntKind::U32),
            ElemType::Float(FloatKind::F32),
            ElemType::Bool,
        ] {
            props.register_type_usage(ty, TypeUsage::all());
        }
        let settings = KernelSettings::new(
            *CubeDim::new_1d(128),
            ExecutionMode::Unchecked,
            AddressType::U32,
        );
        let buf = || BufferCompilationArg { inplace: None };
        let kernel =
            super::super::q4k::gemm_64x64_q4k_f32_nib_kernel::Gemm64x64Q4kF32NibKernel::new(
                settings,
                Arc::new(props),
                Arc::new(TargetProperties::default()),
                buf(),
                buf(),
                buf(),
                buf(),
                (),
                (),
                (),
                true,
            );
        let wgsl = WgslCompiler
            .compile(
                kernel.define(),
                &WgpuCompilationOptions {
                    supports_wgsl_dp4a: true,
                    ..Default::default()
                },
            )
            .expect("D2 kernel compiles")
            .to_string();
        // 2 KiB nibble qwords + 1 KiB f32 scales per 64-K chunk.
        assert!(wgsl.contains("array<u32, 512>"), "expected 512-u32 sh_wq");
        assert!(
            wgsl.contains("array<vec4<f32>, 64>"),
            "expected 64-vec4 sh_wdm"
        );
        assert!(
            !wgsl.contains("var<private>"),
            "all accumulators should scalarize"
        );
    }
}
