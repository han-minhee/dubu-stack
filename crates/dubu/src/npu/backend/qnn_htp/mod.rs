pub mod audit;
mod ort;
mod pack;
#[cfg(test)]
mod tests;

pub use audit::{
    DeterminismAuditReport, DeterminismDiff, DeterminismIterationRecord, Sha256, W8A16Fixture,
    audit_npu_mode_label, build_w8a16_fixture, deterministic_logit_projection,
    parse_npu_mode_for_audit, resolve_audit_npu_mode_from_env, run_determinism_audit,
    sha256_f32_hex, sha256_hex,
};
pub use ort::{
    QNN_VTCM_FALLBACK_MB, QNN_VTCM_TILE_MAX_DIM, QNN_VTCM_TILE_MIN_DIM, QnnVtcmBudget,
    QnnVtcmSource, arch_default_vtcm_mb, qnn_tile_dim_for_weight_budget,
    zero_spill_weight_budget_bytes_for_vtcm_mb,
};

#[cfg(target_os = "windows")]
pub use ort::windows_ort_qnn;
pub use pack::QNN_STATIC_BUCKETS;
pub use pack::QnnPackedW4;
pub use pack::QnnPackedW8;
pub use pack::QnnProviderInfo;
pub use pack::detect_htp_arch;
pub use pack::pack_q4_0_for_qnn;
pub use pack::pack_q8_0_for_qnn;
#[cfg(target_os = "windows")]
pub use pack::query_qnn_api_version;
#[cfg(target_os = "windows")]
pub use pack::query_qnn_provider_info;
pub use pack::select_static_bucket;
