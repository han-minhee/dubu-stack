//! Architecture capability detection for RDNA3/3.5/4 and CDNA3/4 HIPRTC targets.

use crate::kernels::backend::Device;

/// Immutable capability descriptor derived from the detected AMD `gfx*` ISA string.
///
/// Keeps Wave32 RDNA (`gfx11*`/`gfx120*`) and Wave64 CDNA (`gfx942`/`gfx950`) strictly
/// separated and exposes orthogonal flags for RDNA4 native FP8 WMMA and CDNA4 MXFP4/MXFP6 MFMA.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipArchCapabilities {
    pub is_gfx11: bool,
    pub is_gfx12_any: bool,
    pub is_gfx12_wmma: bool,
    pub is_cdna3: bool,
    pub is_cdna4: bool,
    pub wave_size: u32,
    pub supports_wmma_f16: bool,
    pub supports_wmma_i8: bool,
    pub supports_native_fp8_wmma: bool,
    pub supports_async_ds_barrier: bool,
    pub supports_mfma_f16: bool,
    pub supports_mfma_i8: bool,
    pub supports_mxfp4_mfma: bool,
    pub supports_mxfp6_mfma: bool,
}

impl HipArchCapabilities {
    /// Parse an AMD target ISA string (e.g. `"gfx1151"`, `"gfx1201"`, `"gfx942"`, `"gfx950"`).
    /// Returns `None` for unsupported targets.
    pub fn from_gfx_arch(arch: &str) -> Option<Self> {
        let is_gfx11 = arch.starts_with("gfx11");
        let is_gfx12_wmma = arch.starts_with("gfx120");
        let is_gfx12_any = arch.starts_with("gfx12");
        let is_cdna4 = arch.starts_with("gfx95");
        let is_cdna3 = arch.starts_with("gfx94");
        let is_cdna = is_cdna3 || is_cdna4;
        if !(is_gfx11 || is_gfx12_any || is_cdna) {
            return None;
        }
        Some(Self {
            is_gfx11,
            is_gfx12_any,
            is_gfx12_wmma,
            is_cdna3,
            is_cdna4,
            wave_size: if is_cdna { 64 } else { 32 },
            supports_wmma_f16: is_gfx11 || is_gfx12_wmma,
            supports_wmma_i8: is_gfx11 || is_gfx12_wmma,
            // RDNA4 (gfx120x) adds native FP8/BF8 WMMA; gfx1151 must decode FP8 -> FP16.
            supports_native_fp8_wmma: is_gfx12_wmma,
            supports_async_ds_barrier: is_gfx12_any,
            supports_mfma_f16: is_cdna,
            supports_mfma_i8: is_cdna,
            // CDNA4 (gfx950) adds Wave64 block-32 E8M0 MXFP4 / MXFP6 MFMA.
            supports_mxfp4_mfma: is_cdna4,
            supports_mxfp6_mfma: is_cdna4,
        })
    }

    #[inline]
    pub const fn is_cdna(self) -> bool {
        self.is_cdna3 || self.is_cdna4
    }

    #[inline]
    pub const fn is_rdna_wmma(self) -> bool {
        self.is_gfx11 || self.is_gfx12_wmma
    }
}

/// True for AMD CDNA data-center GPUs (`gfx942`/`gfx950`/Instinct MI300–MI350), which
/// execute Wave64 MFMA and must never enter RDNA Wave32 HIPRTC kernel paths.
#[inline]
pub(super) fn is_amd_cdna_profile(profile: &dubu_core::core::DeviceProfile) -> bool {
    if let Some(arch) = profile.arch_gen {
        return arch.is_amd_cdna();
    }
    let contains_ci = |hay: &str, needle: &str| {
        hay.len() >= needle.len()
            && hay
                .as_bytes()
                .windows(needle.len())
                .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
    };
    contains_ci(&profile.name, "instinct")
        || contains_ci(&profile.name, "mi300")
        || contains_ci(&profile.name, "mi325")
        || contains_ci(&profile.name, "mi350")
        || contains_ci(&profile.name, "mi355")
        || contains_ci(&profile.name, "mi250")
        || contains_ci(&profile.name, "mi210")
        || contains_ci(&profile.name, "gfx90")
        || contains_ci(&profile.name, "gfx94")
        || contains_ci(&profile.name, "gfx95")
}

/// True when `profile` + runtime plane configuration supports RDNA3/3.5/4 Wave32 HIPRTC.
#[inline]
pub(super) fn profile_supports_rdna_hiprtc(
    profile: &dubu_core::core::DeviceProfile,
    fixed_plane_32: bool,
) -> bool {
    profile.backend_name == "rocm-hip"
        && matches!(
            profile.family,
            dubu_core::core::TargetFamily::AmdRdnaUma | dubu_core::core::TargetFamily::AmdDiscrete
        )
        && fixed_plane_32
        && !is_amd_cdna_profile(profile)
}

/// True when `profile` + runtime plane configuration supports CDNA 3/4 Wave64 MFMA HIPRTC.
#[inline]
pub(super) fn profile_supports_cdna_mfma(
    profile: &dubu_core::core::DeviceProfile,
    fixed_plane_64: bool,
) -> bool {
    profile.backend_name == "rocm-hip" && is_amd_cdna_profile(profile) && fixed_plane_64
}

#[inline]
pub fn can_use_cdna_mfma(dev: &Device) -> bool {
    profile_supports_cdna_mfma(&dev.profile, dev.has_fixed_plane_dim(64)) && !dev.is_capturing()
}

#[inline]
pub fn can_use_hiprtc_in_graph(dev: &Device) -> bool {
    profile_supports_rdna_hiprtc(&dev.profile, dev.has_fixed_plane_dim(32))
}

#[inline]
pub fn can_use_hiprtc(dev: &Device) -> bool {
    profile_supports_rdna_hiprtc(&dev.profile, dev.has_fixed_plane_dim(32)) && !dev.is_capturing()
}

// Zero-scratch external launch helper safe during HIP graph capture when `allow_capture == true`.

#[inline]
/// Returns `true` for RDNA HIPRTC kernel symbols whose device bodies are
/// guarded by `#if DUBU_HAS_WMMA` (`gfx11*` and `gfx1200`/`gfx1201`).
/// On forward `gfx1250+` targets (where `DUBU_HAS_WMMA == 0`), those kernels
/// compile to empty stubs and must never be loaded into `HiprtcRuntime::funcs`.
pub(super) fn is_rdna_wmma_kernel_name(name: &str) -> bool {
    name.starts_with("gemm_")
        || name.starts_with("bidirectional_flash_attn_")
        || name.starts_with("causal_flash_attn_")
        || name.starts_with("sol_attn2_wmma_")
        || name.starts_with("moe_supertile_stage")
}
