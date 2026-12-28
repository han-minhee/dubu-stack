//! Model/env policy and diagnostic layer/projection masks for Adreno Q4_K DP4A prefill.

use crate::kernels::backend::Device;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

/// Q4_K SoA prefill GEMM path selector (`DUBU_Q4K_PREFILL_DP4A`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillDp4aMode {
    /// Legacy f32 kernel (default on Gemma4, or explicit `=0`).
    Off,
    /// Q8_1 activation DP4A (`dot4I8Packed`) tile kernel (default on non-Gemma4, or `=1`).
    Dp4a,
    /// Exact-parity f32 nibble-staged fallback (`=2`).
    F32Exact,
}

/// Model class for `DUBU_Q4K_PREFILL_DP4A` policy resolution and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4kPrefillModel {
    /// Qwen3 and non-Gemma4 architectures: DP4A default-on (exact Q8_1 kernel, KLD 0.000116).
    Other,
    /// Gemma4: default-off (`b=128` chunk KLD 0.0512 `code` / 0.1562 `reasoning`); force with `=1`.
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
    pub(super) fn is_valid(&self) -> bool {
        self.invalid_reason.is_none()
    }

    /// Whether the DP4A prefill dispatch is allowed at `site` under this mask.
    /// Restrictive masks require matching layer/projection metadata; unscoped
    /// call sites (`Unspecified` projection or missing layer) are denied.
    pub(super) fn allows(&self, site: Q4kPrefillSite) -> bool {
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
    super::q4k_prefill_dp4a_dispatch_enabled(device_supported, mode, is_q4k_soa, shape_ok)
        && mask.allows(site)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q4kPrefillEnvSetting {
    Default,
    Off,
    Dp4a,
    F32Exact,
    Adaptive,
    Invalid,
}

fn parse_q4k_prefill_dp4a_env_setting(raw: Option<&str>) -> Q4kPrefillEnvSetting {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("") => Q4kPrefillEnvSetting::Default,
        Some("0") | Some("false") | Some("off") | Some("no") => Q4kPrefillEnvSetting::Off,
        Some("1") | Some("true") | Some("on") | Some("yes") => Q4kPrefillEnvSetting::Dp4a,
        Some("2") => Q4kPrefillEnvSetting::F32Exact,
        Some("3") | Some("adaptive") => Q4kPrefillEnvSetting::Adaptive,
        _ => Q4kPrefillEnvSetting::Invalid,
    }
}

/// Resolve the prefill GEMM path:
/// - `DUBU_Q4K_PREFILL_DP4A` unset/empty: `Dp4a` on `Other` (Qwen3 validated exact Q8_1
///   kernel with `b=128` mean KLD `0.00071` nats and 8/8 greedy parity), `Off` on `Gemma4`
///   (`b=128` chunk KLD `0.0512` `code` / `0.1562` `reasoning`).
/// - `0|false|off|no`: `Off` everywhere.
/// - `1|true|on|yes`: force `Dp4a`.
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
            Q4kPrefillModel::Other => Q4kPrefillDp4aMode::Dp4a,
            Q4kPrefillModel::Gemma4 => Q4kPrefillDp4aMode::Off,
        },
        Q4kPrefillEnvSetting::Off
        | Q4kPrefillEnvSetting::Adaptive
        | Q4kPrefillEnvSetting::Invalid => Q4kPrefillDp4aMode::Off,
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
            Q4kPrefillModel::Other => tracing::info!(
                "Q4_K prefill DP4A default-on (set DUBU_Q4K_PREFILL_DP4A=0 to disable, =2 for exact f32 fallback)"
            ),
            Q4kPrefillModel::Gemma4 => tracing::warn!(
                "Q4_K prefill DP4A default-off on Gemma4 (Q8_1 activation drift); set DUBU_Q4K_PREFILL_DP4A=1 to force, =2 for exact f32 fallback"
            ),
        },
        Q4kPrefillEnvSetting::Dp4a => tracing::warn!(
            "Q4_K prefill DP4A forced on via DUBU_Q4K_PREFILL_DP4A=1 (Q8_1 activations; use =2 for exact f32 fallback)"
        ),
        Q4kPrefillEnvSetting::F32Exact => tracing::warn!(
            "Q4_K prefill DP4A exact f32 fallback enabled via DUBU_Q4K_PREFILL_DP4A=2 (byte-exact, slower)"
        ),
        Q4kPrefillEnvSetting::Adaptive => tracing::info!(
            "Q4_K prefill DP4A adaptive 15-bit dual-level mode enabled via DUBU_Q4K_PREFILL_DP4A=adaptive"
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

/// Whether the opt-in adaptive dual-level (`Q8_hi + Q8_lo`, 15-bit) F32-input Q4_K DP4A
/// prefill kernel should run inside `gemm_q4k_soa` (`DUBU_Q4K_PREFILL_DP4A=adaptive` or `=3`).
/// Eliminates Gemma 4 outlier drift (33.9x error reduction, exact greedy parity), kept opt-in
/// because default exact FP16 (`gemm_64x64_q4k_f16_kernel`) is currently faster on Adreno X2-90.
pub(crate) fn resolve_q4k_prefill_dp4a_adaptive(
    device_supported: bool,
    _model: Q4kPrefillModel,
    raw: Option<&str>,
) -> bool {
    if !device_supported {
        return false;
    }
    matches!(
        parse_q4k_prefill_dp4a_env_setting(raw),
        Q4kPrefillEnvSetting::Adaptive
    )
}

/// Whether adaptive dual-level DP4A prefill is active for the current device and model.
pub fn q4k_prefill_dp4a_adaptive_enabled(dev: &Device) -> bool {
    resolve_q4k_prefill_dp4a_adaptive(
        dev.supports_q4k_soa_dp4a(),
        current_q4k_prefill_model(),
        q4k_prefill_dp4a_env_raw().as_deref(),
    )
}
