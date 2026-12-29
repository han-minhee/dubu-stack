use crate::core::dtype::{CoreError, DType, Result};
use classify::dtype_distortion;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

/// Per-tensor empirical KL-divergence and tail-flip metrics for a candidate quantization format.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TensorKldMetrics {
    pub kld_mean: f64,
    pub kld_p99: f64,
    pub kld_max: f64,
    #[serde(default)]
    pub top1_flip_rate: f64,
}

impl TensorKldMetrics {
    /// Composite tail-aware KLD objective: `kld_mean + 0.25 * kld_p99 + 0.10 * kld_max`.
    #[inline]
    pub fn composite_loss(self) -> f64 {
        (self.kld_mean + 0.25 * self.kld_p99 + 0.10 * self.kld_max).max(0.0)
    }
}

/// Empirical ~4.2 GiB (8-bit 4B model) threshold from ICLR 2026 memory-constrained scaling laws.
/// Below this static weight footprint, KV token eviction outperforms low-bit KV quantization;
/// above it, KV compression (Q8_0 / Q4_H) unlocks larger model capacities and longer contexts.
pub const WEIGHT_EVICTION_THRESHOLD_BYTES: u64 = 4_509_715_660;
/// Target inference workload class guiding precision-vs-capacity trade-offs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WorkloadClass {
    Reasoning,
    Code,
    JsonTools,
    General,
    Knowledge,
}
impl WorkloadClass {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "reasoning" | "math" => Ok(Self::Reasoning),
            "code" | "coding" => Ok(Self::Code),
            "json" | "json-tools" | "tools" | "agent" => Ok(Self::JsonTools),
            "general" | "chat" => Ok(Self::General),
            "knowledge" | "qa" | "recall" => Ok(Self::Knowledge),
            other => Err(CoreError::QuantError(format!(
                "unknown workload '{other}' (expected reasoning, code, json-tools, general, knowledge)"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reasoning => "reasoning",
            Self::Code => "code",
            Self::JsonTools => "json-tools",
            Self::General => "general",
            Self::Knowledge => "knowledge",
        }
    }

    /// Whether the workload is disproportionately sensitive to rounding noise in multi-step chains
    /// or strict output grammar (ICLR 2026 & arXiv:2505.19433).
    pub const fn is_precision_sensitive(self) -> bool {
        matches!(self, Self::Reasoning | Self::Code | Self::JsonTools)
    }

    /// Preferred effective weight bpw floor before recommending a smaller 8-bit model instead.
    pub const fn preferred_min_bulk_bpw(self) -> f64 {
        match self {
            Self::Reasoning | Self::Code | Self::JsonTools => 6.5,
            Self::General => 4.25,
            Self::Knowledge => 4.0,
        }
    }
}
/// Architectural sensitivity tier for mixed-precision protection under strict memory ceilings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorRole {
    LockedF32,
    LmHead,
    TokenEmbedding,
    Indexer,
    AttnValueOrOutput,
    SharedExpertOrDenseLead,
    SuperWeightDownProj,
    DownProj,
    AttnQuery,
    EdgeLayerFfn,
    BulkFfnOrExpert,
}
fn default_kld_sensitivity() -> f64 {
    1.0
}
/// Specification of one logical tensor (or stacked MoE expert tensor) per TP node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorPlanSpec {
    pub name: String,
    pub role: TensorRole,
    pub rows: usize,
    pub cols: usize,
    /// `1` for 2D tensors, `n_experts` for 3D stacked routed expert tensors.
    pub count: usize,
    /// Optional imatrix peak-to-mean sensitivity multiplier (`>= 1.0`).
    pub sensitivity_boost: f64,
    /// Measured per-layer KLD sensitivity multiplier (`kappa_l >= 0.5`, default `1.0`).
    #[serde(default = "default_kld_sensitivity")]
    pub layer_kld_sensitivity: f64,
    /// Optional per-format normalized Hessian trace distortion `tr((W - W_hat) H (W - W_hat)^T) / tr(W H W^T)`.
    #[serde(default)]
    pub empirical_distortions: Option<HashMap<DType, f64>>,
    /// Optional per-format worst-row outlier distortion measured during empirical profiling.
    #[serde(default)]
    pub worst_row_distortions: Option<HashMap<DType, f64>>,
    /// Optional per-format empirical KLD/Max-KLD metrics from native calibration.
    #[serde(default)]
    pub empirical_kld: Option<HashMap<DType, TensorKldMetrics>>,
    /// True when auto-detected or marked as a super-weight tensor (kurtosis/peak-to-RMS outlier).
    #[serde(default)]
    pub is_super_weight: bool,
    /// Optional per-expert calibration router probability `p_{l,e}` (`len == count` for MoE).
    #[serde(default)]
    pub expert_router_probs: Option<Vec<f64>>,
}
impl TensorPlanSpec {
    pub fn new(
        name: impl Into<String>,
        role: TensorRole,
        rows: usize,
        cols: usize,
        count: usize,
        sensitivity_boost: f64,
    ) -> Self {
        Self {
            name: name.into(),
            role,
            rows,
            cols,
            count,
            sensitivity_boost,
            layer_kld_sensitivity: 1.0,
            empirical_distortions: None,
            worst_row_distortions: None,
            empirical_kld: None,
            is_super_weight: false,
            expert_router_probs: None,
        }
    }

    pub fn total_params(&self) -> u64 {
        (self.rows as u64) * (self.cols as u64) * (self.count.max(1) as u64)
    }

    pub fn bytes_for(&self, dt: DType) -> u64 {
        (self.count.max(1) as u64) * exact_matrix_bytes(self.rows, self.cols, dt)
    }

    pub fn distortion_for(&self, dt: DType) -> f64 {
        self.empirical_distortions
            .as_ref()
            .and_then(|m| m.get(&dt).copied())
            .unwrap_or_else(|| dtype_distortion(dt))
    }

    /// Distortion blended with worst-row outlier error when empirical row-tail telemetry exists.
    pub fn blended_distortion_for(&self, dt: DType) -> f64 {
        let base = self.distortion_for(dt);
        if let Some(worst) = self
            .worst_row_distortions
            .as_ref()
            .and_then(|m| m.get(&dt).copied())
            && worst.is_finite()
            && worst > base
        {
            0.70 * base + 0.30 * worst
        } else {
            base
        }
    }
}
/// Inputs to the budget-constrained mixed-precision weight & KV cache planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetPlanInput {
    pub budget_bytes_per_node: u64,
    pub reserve_bytes_per_node: Option<u64>,
    pub scratch_bytes_per_node: Option<u64>,
    pub kv_bytes_q8_per_node: u64,
    pub kv_bytes_q4h_per_node: u64,
    pub workload: WorkloadClass,
    pub context_len: usize,
    pub concurrency: usize,
    pub overtraining_d_over_n: Option<f64>,
    /// Optional fast interleaved memory ceiling (e.g. Intel Flex Mode dual-channel capacity).
    #[serde(default)]
    pub fast_interleaved_bytes: Option<u64>,
    /// Enable DynamicHq precision-sensitive floor guards for super-weights and output projections.
    #[serde(default)]
    pub dynamic_hq: bool,
    pub tensors: Vec<TensorPlanSpec>,
}
impl BudgetPlanInput {
    /// Populate fast-zone ceiling metadata from a detected [`crate::core::memory::MemoryTopology`].
    pub fn with_topology(&mut self, topo: &crate::core::memory::MemoryTopology) -> &mut Self {
        self.fast_interleaved_bytes = (topo.is_asymmetrical && topo.fast_interleaved_bytes > 0)
            .then_some(topo.fast_interleaved_bytes);
        self
    }
}
/// Recommended KV cache precision and eviction policy for the target memory budget.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KvRecommendation {
    pub dtype_name: String,
    pub bytes_per_node: u64,
    pub eviction_preferred: bool,
    pub rationale: String,
}
/// Output of the budget-constrained mixed-precision knapsack planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetQuantPlan {
    pub fits: bool,
    pub workload: WorkloadClass,
    pub budget_bytes: u64,
    pub reserve_bytes: u64,
    pub scratch_bytes: u64,
    pub kv: KvRecommendation,
    pub weights_bytes: u64,
    pub total_bytes: u64,
    pub total_params: u64,
    pub effective_bpw: f64,
    pub protected_param_fraction: f64,
    pub below_4_2_gib_threshold: bool,
    /// True when total planned resident bytes exceed `fast_interleaved_bytes` on an asymmetrical host.
    #[serde(default)]
    pub exceeds_fast_interleaved: bool,
    /// True when solved with DynamicHq floor guards active.
    #[serde(default)]
    pub dynamic_hq: bool,
    /// Count of tensors flagged as super-weights during planning.
    #[serde(default)]
    pub super_weight_count: usize,
    /// Sample/list of super-weight tensor names protected by the planner.
    #[serde(default)]
    pub super_weight_tensors: Vec<String>,
    /// Number of tensors guided by empirical KLD/Max-KLD telemetry.
    #[serde(default)]
    pub empirical_kld_tensors: usize,
    pub tensor_dtypes: HashMap<String, DType>,
    pub dtype_param_counts: BTreeMap<String, u64>,
    pub advisories: Vec<String>,
}
/// Per-expert mixed-precision & storage-tier entry produced by [`solve_expert_mixed_precision_plan`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertMixedPrecisionEntry {
    pub expert_idx: usize,
    pub router_prob: f64,
    pub dtype: DType,
    pub storage_tier: crate::core::shard::StorageTier,
    pub bytes: u64,
}
/// Output of decoupled MoE expert-level mixed-precision + 3-tier UMA/SSD placement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertMixedPrecisionPlan {
    pub entries: Vec<ExpertMixedPrecisionEntry>,
    pub uma_pinned_bytes: u64,
    pub uma_cache_bytes: u64,
    pub ssd_cold_bytes: u64,
    pub average_bpw: f64,
    pub router_mass_in_uma: f64,
}

pub(super) mod classify;
pub mod rco;
mod solver;
#[cfg(test)]
mod tests;

pub use classify::classify_tensor_role;
pub use classify::estimate_ptq_degradation;
pub use classify::exact_matrix_bytes;
pub use rco::{BudgetAllocationSolver, RcoConfig, RcoGroup, RcoSolveResult, solve_rco_allocation};
pub use solver::solve_budget_quant_plan;
pub use solver::solve_budget_quant_plan_with_solver;
pub use solver::solve_expert_mixed_precision_plan;
