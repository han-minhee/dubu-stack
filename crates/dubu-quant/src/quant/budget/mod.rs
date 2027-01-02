mod inventory;
mod plan;

use dubu_core::core::{DType, TensorRole, exact_matrix_bytes};

pub(super) use inventory::collect_model_tensor_inventory;
pub use plan::{
    build_model_budget_plan, build_model_budget_plan_for_recipe,
    build_model_budget_plan_with_calibration,
};

pub(super) fn est_matrix_bytes(rows: usize, cols: usize, dt: DType) -> usize {
    match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::DQ4 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols.div_ceil(32);
            (pr * bpr * 4 + rows.div_ceil(4) * bpr) * 4
        }
        DType::DQ2
        | DType::DQ2_64
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8 => exact_matrix_bytes(rows, cols, dt) as usize,
        _ => dt.matrix_bytes(rows, cols).unwrap_or(rows * cols),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TensorCategory {
    Embedding,
    Output,
    AttentionOrSsm,
    IndexerOrEngram,
    DenseOrSharedFfn,
    MoeExperts,
    F32Overhead,
}

#[derive(Debug, Clone)]
pub(super) struct TensorInventoryEntry {
    pub(super) name: String,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) count: usize,
    pub(super) layer_idx: Option<usize>,
    pub(super) category: TensorCategory,
    /// Optional explicit role override (e.g. pinning MLA `attn_k_b`/`attn_v_b` to `Q8_0`).
    pub(super) role_override: Option<TensorRole>,
}

impl TensorInventoryEntry {
    pub(super) fn bytes_for(&self, dt: DType) -> usize {
        self.count.max(1) * est_matrix_bytes(self.rows, self.cols, dt)
    }
}

#[derive(Debug, Clone)]
pub(super) struct HostTableEntry {
    pub(super) name: &'static str,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) dtype: DType,
    pub(super) fixed_bytes: Option<usize>,
}

impl HostTableEntry {
    pub(super) fn bytes_with_dtype(&self, dt: DType) -> usize {
        self.fixed_bytes
            .unwrap_or_else(|| est_matrix_bytes(self.rows, self.cols, dt))
    }
}

#[derive(Debug, Clone)]
pub(super) struct ModelTensorInventory {
    pub(super) tensors: Vec<TensorInventoryEntry>,
    pub(super) host_tables: Vec<HostTableEntry>,
    /// Non-tensor scalar F32 overhead bytes reserved for report display only (kept separate
    /// from `tensors` so `budget/plan.rs` and `budget_report.rs` agree exactly on weight bytes).
    pub(super) extra_f32_overhead_bytes: usize,
}

pub(super) fn categorize_tensor(name: &str) -> TensorCategory {
    if name == "token_embd.weight" {
        return TensorCategory::Embedding;
    }
    if name == "output.weight" {
        return TensorCategory::Output;
    }
    if name.contains(".ffn_") && name.contains("_exps.weight") {
        return TensorCategory::MoeExperts;
    }
    if name.contains(".indexer.")
        || name.contains(".indexer_")
        || name.contains(".attn_compressor_")
        || name.contains(".attn_comp_")
        || name.contains(".engram_kv")
    {
        if name.ends_with(".q_norm.weight")
            || name.ends_with(".q_norm.bias")
            || name.ends_with(".k_norm.weight")
            || name.ends_with(".k_norm.bias")
            || name.ends_with(".attn_compressor_ape.weight")
            || name.ends_with(".indexer_compressor_value.weight")
            || name.ends_with(".indexer_compressor_gate.weight")
        {
            return TensorCategory::F32Overhead;
        }
        return TensorCategory::IndexerOrEngram;
    }
    if name.ends_with("_norm.weight")
        || name.ends_with(".bias")
        || name.ends_with("ffn_gate_inp.weight")
        || name.ends_with("ssm_conv1d.weight")
        || name.ends_with("ssm_a.weight")
        || name.ends_with("attn_sinks.weight")
        || name.ends_with("attn_vha.weight")
        || name.ends_with("attn_k_conv.weight")
        || name.ends_with("attn_v_conv.weight")
        || name.ends_with("attn_post_conv.weight")
        || name.ends_with("ffn_post_conv.weight")
        || name.ends_with("attn_rel_bias.weight")
        || name.ends_with("ffn_res_query.weight")
        || name.ends_with("attn_q_conv1d.weight")
        || name.ends_with("attn_k_conv1d.weight")
        || name.ends_with("attn_v_conv1d.weight")
        || name.ends_with("attn_a_log.weight")
        || name.ends_with("attn_dt_bias.weight")
        || name == "hc_head_read.weight"
        || name.ends_with("_read.weight")
        || name.ends_with("_write.weight")
        || name.ends_with("_mix.weight")
    {
        return TensorCategory::F32Overhead;
    }
    if name.contains(".ffn_") {
        return TensorCategory::DenseOrSharedFfn;
    }
    TensorCategory::AttentionOrSsm
}

pub(super) fn parse_layer_idx(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")
        .and_then(|s| s.split('.').next())
        .and_then(|s| s.parse::<usize>().ok())
}
