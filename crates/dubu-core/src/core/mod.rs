//! Core types, quantization formats, configuration, memory budgets, `.dubu` shards, and SSD offload.

pub mod block_ldlq;
pub mod budget;
pub mod config;
pub mod dtype;
pub mod ext;
pub mod gsq;
pub mod host;
pub mod imatrix;
pub mod kv_dtype;
pub mod media_lock;
pub mod media_quant;
pub mod memory;
pub mod npu;
pub mod profile;
pub mod quant;
pub mod quant_tier;
pub mod repack;
pub mod rowquad;
pub mod shard;
pub mod ssd;

/// Pre-allocated GPU activation scratch buffers: zero heap/VRAM allocations per generated token.
pub const MAX_SPEC_VERIFY_K: usize = 16;

pub use kv_dtype::KvDType;
pub use quant_tier::{QuantTier, quant_tier_from_dtype_bytes};

pub use block_ldlq::{
    HESSIAN_ARCHIVE_MAGIC, HessianArchive, HessianMatrix, UpperLdlFactor,
    block_ldlq_quantize_fwht_codes, block32_diag_ldlq_quantize_fwht_codes,
    quantize_u2_i8_block_ldlq, quantize_u2_i8_block32_diag_ldlq, quantize_u3_sliced_block_ldlq,
    quantize_u3_sliced_block32_diag_ldlq, quantize_uprog24_block_ldlq,
    quantize_uprog24_block32_diag_ldlq, quantize_uprog45_block_ldlq,
    quantize_uprog45_block32_diag_ldlq, quantize_uprog46_block_ldlq,
    quantize_uprog46_block32_diag_ldlq, quantize_uspq3_ldlq_block_ldlq,
    quantize_uspq3_ldlq_block32_diag_ldlq, refine_row_ue5m3_scales_e2e_qp,
};
pub use budget::{
    BudgetAllocationSolver, BudgetPlanInput, BudgetQuantPlan, ExpertMixedPrecisionEntry,
    ExpertMixedPrecisionPlan, KvRecommendation, RcoConfig, RcoGroup, RcoSolveResult,
    TensorPlanSpec, TensorRole, WEIGHT_EVICTION_THRESHOLD_BYTES, WorkloadClass,
    classify_tensor_role, estimate_ptq_degradation, exact_matrix_bytes, solve_budget_quant_plan,
    solve_budget_quant_plan_with_solver, solve_expert_mixed_precision_plan, solve_rco_allocation,
};
pub use config::{
    AdmissionConfig, CONFIG_KEYS, ClusterStackConfig, ConfigKeyDoc, ConfigProvenance, ConfigSource,
    DEFAULT_HUB_ENDPOINT, DEFAULT_HUB_REPO, DEFAULT_HUB_REVISION, DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT, DraftStrategyKind, DubuConfig, EngineStackConfig, HubStackConfig,
    MediaStackConfig, ModelPresetConfig, PartialAdmissionConfig, PartialClusterConfig,
    PartialDubuConfig, PartialEngineConfig, PartialHubConfig, PartialMediaConfig,
    PartialMemoryTiersConfig, PartialNpuConfig, PartialRuntimeConfig, PartialServerConfig,
    PartialSpeculativeConfig, PartialSsdConfig, RuntimeConfig, ServerStackConfig,
    SpeculativeConfig,
};
pub use dtype::{CoreError, DType, QuantFormatTier, Result, align_up};
pub use ext::{QuantCodecRegistry, builtin_quant_codecs};
pub use gsq::{
    GsqConfig, gsq_optimize_block32, gsq_quantize_fwht_codes_hessian, quantize_u2_i8_64_gsq,
    quantize_u2_i8_gsq, quantize_u2_i8_gsq_hessian, quantize_u3_sliced_gsq,
    quantize_u3_sliced_gsq_hessian, quantize_uprog24_gsq, quantize_uprog24_gsq_hessian,
    quantize_uprog45_gsq, quantize_uprog45_gsq_hessian, quantize_uprog46_gsq,
    quantize_uprog46_gsq_hessian, quantize_uspq3_ldlq_gsq, quantize_uspq3_ldlq_gsq_hessian,
};
pub use host::{
    AdmissionDecision, AdmissionLimits, CoordinationState, EnergyMeasurement, EnergyMeter,
    MemorySnapshot, PowerTelemetrySnapshot, RestartTracker, evaluate_admission, now_epoch_ms,
    sample_power_telemetry, write_coordination_state,
};
pub use imatrix::{ImatrixEntry, ImatrixTable};
pub use memory::{
    ChannelInfo, DimmInfo, DirectBlockChannel, MemoryBudget, MemoryTierPolicy, MemoryTiersConfig,
    MemoryTopology, PromotionPolicy, RamLruChannel, SpillAccessPath, SpillTierConfig,
    SpillTierKind, TierBlockChannel, TierChannelBuilder, TierChannelInfo, TierChannelRegistry,
    TierChannelStats, TieredBlockCascade, WddmMemoryInfo, apply_memory_config_to_graph,
    apply_wddm_commit_limit_pct, parse_memory_channels_override, parse_smbios_type17,
    reset_wddm_commit_limit,
};
pub use npu::{
    NpuBackendKind, NpuCalibration, NpuCapability, NpuMode, NpuOffloadConfig, NpuPowerProfile,
    NpuRuntimeStats, NpuVendor, NpuZeroCopyKind,
};
pub use profile::{
    APPLE_LARGE_MODEL_PREFILL_MIN_BYTES, APPLE_SMALL_MODEL_PREFILL_BATCH,
    APPLE_SMALL_MODEL_PREFILL_MAX_BYTES, ArchGen, BUILTIN_EXECUTION_RECIPES,
    CANONICAL_SINGLE_NODE_SIZE_TIERS_GIB, ComputePlan, DecodeKernelPath, DeviceProfile,
    ExecutionRecipe, ExecutionRecipeOverride, ExecutionRecipeSource, HardwareCalibration,
    HardwareCapabilities, HiprtcGemvPolicy, MmaKind, PrefillGraphPath,
    RECIPE_FLAG_COALESCED_DQ3X_OUTLIER, RECIPE_FLAG_FUSED_GATE_UP_B1, RECIPE_FLAG_GPU_GRAPH,
    RECIPE_FLAG_KQUANT_DP4A, RECIPE_FLAG_MOE_SUPERTILE_WMMA, RECIPE_FLAG_Q4K_PREFILL_DP4A,
    RECIPE_FLAG_Q8_0_I8_WMMA, RECIPE_FLAG_Q8_0_T1_GATE_UP, RECIPE_FLAG_REUSABLE_HIPRTC_SCRATCH,
    RECIPE_FLAG_SSD_DENSE_GUARD, RECIPE_HIPRTC_GEMV_SHIFT, RECIPE_RQ_WMMA_SHIFT,
    RECIPE_SYNC_STRIDE_MASK, RECIPE_SYNC_STRIDE_SHIFT, RdmaLinkCalibration, RqWmmaPolicy,
    SyncGraphPolicy, TargetFamily, TileHints, parse_size_spec_gib, select_size_profile_name,
};
pub use quant::{
    BlockIq4Xs, BlockQ2K, BlockQ4_0, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K, BlockQ6K, BlockQ8_0,
    KVALUES_FP4, dequantize_f8_e4m3_byte, dequantize_f8_e4m3_row, dequantize_iq4_xs_row,
    dequantize_q2_k_row, dequantize_q4_0_row, dequantize_q4_k_row, dequantize_q5_0_row,
    dequantize_q5_1_row, dequantize_q5_k_row, dequantize_q6_k_row, dequantize_q8_0_row,
    dequantize_row, e8m0_to_f32_half, f16_bits_to_f32, f32_to_f16_bits, get_scale_min_k4,
    quantize_q4_0_row, quantize_q4_k_row, quantize_q5_0_row, quantize_q6_k_row, quantize_q8_0_row,
    ue4m3_to_f32,
};
pub use repack::set_q6k_compact_default;
pub use repack::{
    Q4K_COMPACT_BYTES_PER_BLOCK, Q4K_COMPACT_SCALE_WORDS_PER_BLOCK, Q4K_LEGACY_BYTES_PER_BLOCK,
    Q4K_LEGACY_SCALE_WORDS_PER_BLOCK, RepackedQ4_0, RepackedQ4K, RepackedQ5K, RepackedQ6K,
    RepackedQ8_0, RepackedQ8_0Bytes, dequantize_repacked_q4_k_row, dequantize_repacked_q5_k_row,
    dequantize_repacked_q6_k_row, q4k_compact_layout_enabled, q4k_compact_stats,
    q8_0_repack_byte_sizes, q8_0_row_strides, repack_q4_0, repack_q4_k, repack_q4_k_compact,
    repack_q4_k_legacy, repack_q5_k, repack_q6_k, repack_q8_0, repack_q8_0_bytes,
    repack_q8_0_multi_bytes, repack_q8_0_multi_into, set_q4k_adreno_family_default,
};
pub use rowquad::{
    GAUSS_2BIT_MAGS, GAUSS_2BIT_THRESH, GAUSS_3BIT_MAGS, KV_Q2_CENTROIDS, KV_Q3_CENTROIDS,
    QuantQualityMetrics, RepackedU2I8, RepackedU2I8_64, RepackedU3Sliced, RepackedU8H,
    RepackedUProg24, RepackedUProg45, RepackedUProg46, RepackedURes24, RepackedUSpq3Ldlq,
    SPQ3_LDLQ_OUTLIERS_PER_ROW, UE5M3_MAX_VAL, UE5M3_MIN_NORMAL, Ue5m3Clamp, Ue5m3RangeStats,
    audit_rowquad_ue5m3_scales, bf16_bits_to_f32, cpu_matvec_f32, dequantize_kv_q2_h_row,
    dequantize_kv_q3_h_row, dequantize_kv_q4_h_row, dequantize_u2_i8_64_row, dequantize_u2_i8_row,
    dequantize_u3_sliced_row, dequantize_u8_h_row, dequantize_uprog24_row, dequantize_uprog45_row,
    dequantize_uprog46_row, dequantize_ures24_row, dequantize_uspq3_ldlq_row,
    evaluate_quant_quality, f32_to_bf16_bits, f32_to_ue5m3, f32_to_ue5m3_checked,
    fwht_block32_inplace, fwht_blocks32, pack_bf16_pair, quantize_kv_q2_h_row,
    quantize_kv_q3_h_row, quantize_kv_q4_h_row, quantize_u2_i8, quantize_u2_i8_64,
    quantize_u2_i8_64_with_imatrix, quantize_u2_i8_with_imatrix, quantize_u3_sliced,
    quantize_u3_sliced_with_imatrix, quantize_u8_h, quantize_u8_h_with_imatrix, quantize_uprog24,
    quantize_uprog24_with_imatrix, quantize_uprog45, quantize_uprog45_with_imatrix,
    quantize_uprog46, quantize_uprog46_with_imatrix, quantize_ures24, quantize_ures24_with_imatrix,
    quantize_uspq3_ldlq, quantize_uspq3_ldlq_with_imatrix, ue5m3_to_f32,
};
pub use shard::{
    DUBU_FORMAT_VERSION, DUBU_MAGIC, FileRole, SHARD_ALIGN, SHARD_SSD_ALIGN,
    SHARD_SSD_EXTENT_ALIGN, ShardFile, ShardHeader, ShardPlane, ShardPlaneRegion, ShardPlaneView,
    ShardStreamingPlane, ShardTensorEntry, ShardWriter, StorageTier, classify_shard_filename,
    engram_filename, find_engram_path, is_shard_extension, resolve_shard_path, weight_filename,
};
pub use ssd::{
    AsyncBlockStore, AsyncBlockStoreBackend, BlockIoEngine, BlockReadBatch, BlockReadOp,
    BufferLease, CoalescedGroup, CoalescedSlice, ColdExpertSsdTier, CrossLayerRouterPredictor,
    DirectBlockFile, DirectFileReader, FixedBufferPool, KV_BLOCK_ALIGN_BYTES, PrefetchHandle,
    RowHotCache, SsdIoPool, SsdOffloadConfig, SsdOffloadCounters, SsdOffloadMode, SsdOffloadStats,
    TierStats, compute_ssd_refinement_crossover_batch, plan_coalesced_reads, pread_exact,
    pwrite_all, should_stream_ssd_refinement,
};

#[cfg(test)]
mod tests;
