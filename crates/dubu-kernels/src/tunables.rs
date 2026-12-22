//! Internal developer/debug kernel tunables quarantined under `DUBU_DEV_*`.

use std::sync::OnceLock;

fn bool_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v != "0" && !v.is_empty())
}

fn opt_bool(name: &str) -> Option<bool> {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1") | Some("true") | Some("yes") => Some(true),
        Some("0") | Some("false") | Some("no") => Some(false),
        _ => None,
    }
}

pub fn cmma_128_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| opt_bool("DUBU_DEV_CMMA_128").unwrap_or(false))
}

pub fn gemm_mode_raw() -> Option<&'static str> {
    static V: OnceLock<Option<String>> = OnceLock::new();
    V.get_or_init(|| {
        std::env::var("DUBU_DEV_GEMM_MODE")
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    })
    .as_deref()
}

pub fn disable_rdna3_manual_wmma() -> bool {
    std::env::var_os("DUBU_DEV_DISABLE_RDNA3_MANUAL_WMMA").is_some()
}

pub fn f32_splitk_enabled() -> bool {
    std::env::var_os("DUBU_DEV_F32_SPLITK").is_some()
}

pub fn gemv_rpp_override() -> Option<u32> {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("DUBU_DEV_GEMV_RPP")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
    })
}

pub fn gemv_wpg_override() -> Option<u32> {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("DUBU_DEV_GEMV_WPG")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .filter(|&v| matches!(v, 1 | 2 | 4))
    })
}

pub fn hiprtc_disabled() -> bool {
    bool_flag("DUBU_DEV_NO_HIPRTC")
}

pub fn hiprtc_arch_override() -> Option<String> {
    std::env::var("DUBU_DEV_HIPRTC_ARCH")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

pub fn ggml_raw_dp4a_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| opt_bool("DUBU_DEV_GGML_RAW_DP4A").unwrap_or(true))
}

pub fn ggml_raw_wmma_override() -> Option<bool> {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    *V.get_or_init(|| opt_bool("DUBU_DEV_GGML_RAW_WMMA"))
}

pub fn moe_wmma_override() -> Option<bool> {
    static V: OnceLock<Option<bool>> = OnceLock::new();
    *V.get_or_init(|| opt_bool("DUBU_DEV_MOE_WMMA"))
}

pub fn hw_cache_disabled() -> bool {
    std::env::var_os("DUBU_DEV_NO_HW_CACHE").is_some()
}

pub fn prefer_igpu() -> bool {
    std::env::var_os("DUBU_DEV_PREFER_IGPU").is_some()
}

pub fn gpu_graph_disabled() -> bool {
    std::env::var_os("DUBU_DEV_NO_GPU_GRAPH").is_some()
}
