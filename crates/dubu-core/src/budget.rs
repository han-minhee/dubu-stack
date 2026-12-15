use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

use crate::dtype::{CoreError, DType, Result};
use crate::repack::q8_0_row_strides;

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
    AttnQuery,
    EdgeLayerFfn,
    BulkFfnOrExpert,
}

/// Classify a GGUF/shard tensor name into its architectural sensitivity tier.
pub fn classify_tensor_role(
    name: &str,
    layer_idx: Option<usize>,
    n_layers: usize,
    n_layer_dense_lead: usize,
) -> TensorRole {
    if name.ends_with("_norm.weight")
        || name.ends_with(".bias")
        || name.ends_with("ffn_gate_inp.weight")
        || name.ends_with("ffn_gate_inp_shexp.weight")
        || name.ends_with("norm.weight")
        || name.ends_with("conv1d.weight")
        || name.ends_with("_res_query.weight")
        || name.ends_with(".attn_k_conv.weight")
        || name.ends_with(".attn_v_conv.weight")
        || name.ends_with(".attn_post_conv.weight")
        || name.ends_with(".ffn_post_conv.weight")
        || name.ends_with(".attn_rel_bias.weight")
        || name.ends_with(".attn_q_clip.weight")
        || name.ends_with(".attn_rel_clip.weight")
        || name.ends_with(".loop_msg_query.weight")
        || name.ends_with(".ssm_a")
        || name.ends_with(".scale")
        || name.ends_with(".attn_sinks.weight")
        || name.ends_with(".attn_vha.weight")
        || name.ends_with(".attn_compressor_ape.weight")
        || name.ends_with(".exp_scale.weight")
        || name.ends_with("_base.weight")
        || name.ends_with("_scale.weight")
    {
        return TensorRole::LockedF32;
    }
    if name == "output.weight" {
        return TensorRole::LmHead;
    }
    if name == "token_embd.weight"
        || name == "per_layer_token_embd.weight"
        || name == "per_layer_tok_embd.weight"
    {
        return TensorRole::TokenEmbedding;
    }
    if name.contains(".indexer.q_proj")
        || name.contains(".indexer.k_proj")
        || name.contains(".attn_indexer_q")
        || name.contains(".attn_indexer_k")
        || name.contains(".index_q_proj")
        || name.contains(".index_k_proj")
        || name.contains(".indexer.attn_k")
        || name.contains(".indexer.attn_q_b")
        || name.contains(".indexer.proj")
        || name.contains(".attn_compressor_kv")
        || name.contains(".attn_compressor_gate")
    {
        return TensorRole::Indexer;
    }
    if name.contains(".attn_v.")
        || name.contains(".attn_output.")
        || name.contains(".attn_output_a")
        || name.contains(".attn_output_b")
        || name.contains(".attn_k.")
        || name.contains(".attn_k_b")
        || name.contains(".attn_v_b")
        || name.contains(".attn_kv.")
        || name.contains(".attn_kv_a_mqa")
        || name.contains(".attn_gate.")
        || name.contains(".attn_rel.")
        || name.contains(".attn_sink_proj.")
        || name.contains(".attn_k_conv_proj.")
        || name.contains(".attn_v_conv_proj.")
    {
        return TensorRole::AttnValueOrOutput;
    }
    if name.contains("_shexp.")
        || name.contains(".ffn_routed_down.")
        || name.contains(".ffn_routed_up.")
        || ((name.contains(".ffn_") && !name.contains("_exps."))
            && layer_idx.is_some_and(|l| l < n_layer_dense_lead))
    {
        return TensorRole::SharedExpertOrDenseLead;
    }
    let edge_head = (n_layers / 8).max(1);
    let edge_tail = (n_layers / 6).max(1);
    let is_edge =
        layer_idx.is_some_and(|l| l < edge_head || l >= n_layers.saturating_sub(edge_tail));
    if (name.contains("ffn_down") || name.contains("ffn_down_exps"))
        && (is_edge || layer_idx.is_some_and(|l| l.is_multiple_of(3)))
    {
        return TensorRole::SuperWeightDownProj;
    }
    if name.contains(".attn_q.")
        || name.contains(".attn_q_a.")
        || name.contains(".attn_q_b.")
        || name.contains(".ssm_")
        || name.contains(".hc_")
        || name.starts_with("output_hc_")
        || name.starts_with("hc_head_")
        || name.contains(".ple_key")
        || name.contains(".ple_value")
        || name.contains(".nextn.eh_proj")
    {
        return TensorRole::AttnQuery;
    }
    if is_edge {
        return TensorRole::EdgeLayerFfn;
    }
    TensorRole::BulkFfnOrExpert
}

/// Exact packed `.dubu-shard` byte footprint for a 2D matrix of shape `[rows, cols]`.
pub fn exact_matrix_bytes(rows: usize, cols: usize, dt: DType) -> u64 {
    let bytes = match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::UQ4_BF => {
            let pr = rows.div_ceil(4) * 4;
            (pr * (cols / 64) * 9) * 4
        }
        DType::U_PROG24 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 32;
            (pr * bpr * 4 + rows.div_ceil(4) * bpr) * 4
        }
        DType::U3_TMAC => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 32;
            (pr * bpr * 3 + rows.div_ceil(4) * bpr) * 4
        }
        DType::U3_TMAC_64 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 64;
            (pr * bpr * 6 + rows.div_ceil(4) * bpr) * 4
        }
        DType::U2_TMAC => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 32;
            (pr * bpr * 2 + rows.div_ceil(4) * bpr) * 4
        }
        _ => dt.matrix_bytes(rows, cols).unwrap_or(rows * cols),
    };
    bytes as u64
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
}

impl TensorPlanSpec {
    pub fn total_params(&self) -> u64 {
        (self.rows as u64) * (self.cols as u64) * (self.count.max(1) as u64)
    }

    pub fn bytes_for(&self, dt: DType) -> u64 {
        (self.count.max(1) as u64) * exact_matrix_bytes(self.rows, self.cols, dt)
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
    pub tensors: Vec<TensorPlanSpec>,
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
    pub tensor_dtypes: HashMap<String, DType>,
    pub dtype_param_counts: BTreeMap<String, u64>,
    pub advisories: Vec<String>,
}

fn dtype_distortion(dt: DType) -> f64 {
    match dt {
        DType::F32 | DType::F16 | DType::BF16 => 0.0,
        DType::Q8_0 => 0.010,
        DType::U_PROG24 => 0.065,
        DType::UQ4_BF => 0.095,
        DType::U3_TMAC => 0.147,
        DType::U3_TMAC_64 => 0.165,
        DType::U2_TMAC => 0.290,
        _ => 0.200,
    }
}

fn role_sensitivity(role: TensorRole, workload: WorkloadClass) -> f64 {
    match role {
        TensorRole::LockedF32 => 1e6,
        TensorRole::LmHead => 12.0,
        TensorRole::Indexer => 9.0,
        TensorRole::AttnValueOrOutput => {
            if workload.is_precision_sensitive() {
                10.0
            } else {
                8.0
            }
        }
        TensorRole::SharedExpertOrDenseLead => 7.0,
        TensorRole::SuperWeightDownProj => 5.0,
        TensorRole::TokenEmbedding => 4.5,
        TensorRole::AttnQuery => 3.5,
        TensorRole::EdgeLayerFfn => 2.5,
        TensorRole::BulkFfnOrExpert => 1.0,
    }
}

fn is_dtype_valid_for_shape(dt: DType, rows: usize, cols: usize) -> bool {
    match dt {
        DType::F32 | DType::BF16 | DType::F16 => true,
        DType::Q8_0 => cols.is_multiple_of(32),
        DType::U_PROG24 | DType::U3_TMAC | DType::U2_TMAC => rows >= 4 && cols.is_multiple_of(32),
        DType::UQ4_BF | DType::U3_TMAC_64 => rows >= 4 && cols.is_multiple_of(64),
        _ => false,
    }
}

fn allowed_ladder(spec: &TensorPlanSpec, workload: WorkloadClass) -> Vec<DType> {
    let is_moe = spec.count > 1 || spec.name.contains("_exps.");
    let raw: &[DType] = if is_moe {
        match spec.role {
            TensorRole::LockedF32 => &[DType::F32],
            TensorRole::SharedExpertOrDenseLead => {
                if workload.is_precision_sensitive() {
                    &[DType::Q8_0, DType::U_PROG24]
                } else {
                    &[DType::Q8_0, DType::U_PROG24, DType::U3_TMAC_64]
                }
            }
            TensorRole::SuperWeightDownProj
            | TensorRole::EdgeLayerFfn
            | TensorRole::BulkFfnOrExpert => &[DType::Q8_0, DType::U_PROG24, DType::U3_TMAC_64],
            _ => &[DType::Q8_0, DType::U_PROG24],
        }
    } else {
        match spec.role {
            TensorRole::LockedF32 => &[DType::F32],
            TensorRole::LmHead => &[DType::Q8_0, DType::U_PROG24],
            TensorRole::TokenEmbedding => &[DType::Q8_0],
            TensorRole::Indexer | TensorRole::AttnValueOrOutput => &[DType::Q8_0, DType::U_PROG24],
            TensorRole::SharedExpertOrDenseLead => {
                if workload.is_precision_sensitive() {
                    &[DType::Q8_0, DType::U_PROG24]
                } else {
                    &[DType::Q8_0, DType::U_PROG24, DType::U3_TMAC]
                }
            }
            TensorRole::SuperWeightDownProj | TensorRole::AttnQuery | TensorRole::EdgeLayerFfn => {
                &[DType::Q8_0, DType::U_PROG24, DType::U3_TMAC]
            }
            TensorRole::BulkFfnOrExpert => &[
                DType::Q8_0,
                DType::U_PROG24,
                DType::U3_TMAC,
                DType::U3_TMAC_64,
            ],
        }
    };

    let mut out: Vec<DType> = raw
        .iter()
        .copied()
        .filter(|&dt| is_dtype_valid_for_shape(dt, spec.rows, spec.cols))
        .collect();
    if out.is_empty() {
        out.push(if spec.role == TensorRole::LockedF32 {
            DType::F32
        } else {
            DType::BF16
        });
    }
    out
}

struct PackedWeights {
    dtypes: Vec<DType>,
    weights_bytes: u64,
    fits_weight_budget: bool,
}

fn pack_weights_knapsack(
    specs: &[TensorPlanSpec],
    ladders: &[Vec<DType>],
    workload: WorkloadClass,
    weight_budget: u64,
) -> PackedWeights {
    let name_to_idx: HashMap<&str, usize> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| (s.name.as_str(), i))
        .collect();
    // Fused MoE Stage-1 kernels require ffn_gate_exps and ffn_up_exps on the same layer
    // to share an identical packed DType.
    let mut moe_sibling: HashMap<usize, usize> = HashMap::new();
    for (i, s) in specs.iter().enumerate() {
        if let Some(mate_name) = s
            .name
            .strip_suffix("ffn_gate_exps.weight")
            .map(|p| format!("{p}ffn_up_exps.weight"))
            .or_else(|| {
                s.name
                    .strip_suffix("ffn_up_exps.weight")
                    .map(|p| format!("{p}ffn_gate_exps.weight"))
            })
            && let Some(&sib) = name_to_idx.get(mate_name.as_str())
            && ladders[i] == ladders[sib]
        {
            moe_sibling.insert(i, sib);
        }
    }

    let mut ladder_pos = vec![0usize; specs.len()];
    let mut current_bytes: Vec<u64> = specs
        .iter()
        .enumerate()
        .map(|(i, s)| s.bytes_for(ladders[i][0]))
        .collect();
    let mut total_bytes: u64 = current_bytes.iter().sum();

    while total_bytes > weight_budget {
        let mut best_idx: Option<usize> = None;
        let mut best_cost_per_byte = f64::INFINITY;

        for (i, spec) in specs.iter().enumerate() {
            let pos = ladder_pos[i];
            if pos + 1 >= ladders[i].len() {
                continue;
            }
            let cur_dt = ladders[i][pos];
            let next_dt = ladders[i][pos + 1];
            let cur_b = current_bytes[i];
            let next_b = spec.bytes_for(next_dt);
            if next_b >= cur_b {
                continue;
            }
            let saved = (cur_b - next_b) as f64;
            let delta_dist = (dtype_distortion(next_dt) - dtype_distortion(cur_dt)).max(1e-6);
            let sens =
                role_sensitivity(spec.role, workload) * spec.sensitivity_boost.clamp(0.5, 4.0);
            let params = spec.total_params().max(1) as f64;
            let cost_per_byte = (sens * delta_dist * params) / saved;
            if cost_per_byte < best_cost_per_byte {
                best_cost_per_byte = cost_per_byte;
                best_idx = Some(i);
            }
        }

        let Some(idx) = best_idx else {
            break;
        };
        ladder_pos[idx] += 1;
        let new_b = specs[idx].bytes_for(ladders[idx][ladder_pos[idx]]);
        total_bytes = total_bytes - current_bytes[idx] + new_b;
        current_bytes[idx] = new_b;

        if let Some(&sib) = moe_sibling.get(&idx)
            && ladder_pos[sib] < ladder_pos[idx]
        {
            ladder_pos[sib] = ladder_pos[idx];
            let new_sib_b = specs[sib].bytes_for(ladders[sib][ladder_pos[sib]]);
            total_bytes = total_bytes - current_bytes[sib] + new_sib_b;
            current_bytes[sib] = new_sib_b;
        }
    }

    let dtypes = ladders
        .iter()
        .enumerate()
        .map(|(i, lad)| lad[ladder_pos[i]])
        .collect();
    PackedWeights {
        dtypes,
        weights_bytes: total_bytes,
        fits_weight_budget: total_bytes <= weight_budget,
    }
}

/// Solve a joint weight-precision + KV-cache memory plan under a hard per-node LLM memory ceiling.
pub fn solve_budget_quant_plan(input: &BudgetPlanInput) -> BudgetQuantPlan {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    let budget_bytes = input.budget_bytes_per_node;
    let reserve_bytes = input.reserve_bytes_per_node.unwrap_or(0);
    let usable = budget_bytes.saturating_sub(reserve_bytes);
    let scratch_bytes = input
        .scratch_bytes_per_node
        .unwrap_or(((usable as f64) * 0.10) as u64)
        .clamp(256 * MIB, 2 * GIB)
        .min(usable / 2);

    let total_params: u64 = input.tensors.iter().map(TensorPlanSpec::total_params).sum();
    let ladders: Vec<Vec<DType>> = input
        .tensors
        .iter()
        .map(|s| allowed_ladder(s, input.workload))
        .collect();

    let available_after_scratch = usable.saturating_sub(scratch_bytes);

    // Phase 1: Try high-fidelity Q8_0 KV cache first.
    let q8_weight_budget = available_after_scratch.saturating_sub(input.kv_bytes_q8_per_node);
    let q8_pack = pack_weights_knapsack(&input.tensors, &ladders, input.workload, q8_weight_budget);
    let q8_bpw = if total_params > 0 {
        (q8_pack.weights_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    let q8_fits = q8_pack.fits_weight_budget
        && (q8_pack.weights_bytes + input.kv_bytes_q8_per_node <= available_after_scratch);

    // Phase 2: Consider stepping KV down to Hadamard Q4_H if Q8_0 KV doesn't fit or forces weights < 4.25 bpw
    // AND static weights are at/above the ~4.2 GiB eviction boundary.
    let q4h_available = input.kv_bytes_q4h_per_node < input.kv_bytes_q8_per_node;
    let should_try_q4h = q4h_available
        && (!q8_fits
            || (q8_bpw < 4.25 && q8_pack.weights_bytes >= WEIGHT_EVICTION_THRESHOLD_BYTES));

    let (chosen_pack, kv_rec) = if should_try_q4h {
        let q4h_weight_budget = available_after_scratch.saturating_sub(input.kv_bytes_q4h_per_node);
        let q4h_pack =
            pack_weights_knapsack(&input.tensors, &ladders, input.workload, q4h_weight_budget);
        let q4h_bpw = if total_params > 0 {
            (q4h_pack.weights_bytes as f64 * 8.0) / (total_params as f64)
        } else {
            0.0
        };
        let q4h_fits = q4h_pack.fits_weight_budget
            && (q4h_pack.weights_bytes + input.kv_bytes_q4h_per_node <= available_after_scratch);

        if q4h_pack.weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES && q8_fits {
            (
                q8_pack,
                KvRecommendation {
                    dtype_name: "q8_0".to_owned(),
                    bytes_per_node: input.kv_bytes_q8_per_node,
                    eviction_preferred: true,
                    rationale: "Static weights are below the ~4.2 GiB threshold; keep Q8_0 KV and prefer token eviction (StreamingLLM/R-KV) over aggressive KV quantization.".to_owned(),
                },
            )
        } else if q4h_fits && (!q8_fits || q4h_bpw > q8_bpw + 0.15) {
            (
                q4h_pack,
                KvRecommendation {
                    dtype_name: "q4_h".to_owned(),
                    bytes_per_node: input.kv_bytes_q4h_per_node,
                    eviction_preferred: false,
                    rationale: format!(
                        "Hadamard Q4_H KV frees {:.2} GiB at ctx={} (conc={}) to keep weights at {:.2} bpw.",
                        (input.kv_bytes_q8_per_node - input.kv_bytes_q4h_per_node) as f64
                            / (GIB as f64),
                        input.context_len,
                        input.concurrency,
                        q4h_bpw,
                    ),
                },
            )
        } else {
            (
                q4h_pack,
                KvRecommendation {
                    dtype_name: "q4_h".to_owned(),
                    bytes_per_node: input.kv_bytes_q4h_per_node,
                    eviction_preferred: false,
                    rationale: "Using minimum-footprint Q4_H KV cache to maximize budget headroom."
                        .to_owned(),
                },
            )
        }
    } else {
        let eviction_preferred = q8_pack.weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES;
        let rationale = if eviction_preferred {
            "Weights < ~4.2 GiB threshold: keep Q8_0 KV and apply token eviction before lower-bit KV quant.".to_owned()
        } else {
            format!(
                "Q8_0 KV fits cleanly within budget at ctx={} (conc={}) for near-lossless attention.",
                input.context_len, input.concurrency
            )
        };
        (
            q8_pack,
            KvRecommendation {
                dtype_name: "q8_0".to_owned(),
                bytes_per_node: input.kv_bytes_q8_per_node,
                eviction_preferred,
                rationale,
            },
        )
    };

    let mut tensor_dtypes = HashMap::with_capacity(input.tensors.len());
    let mut dtype_param_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut protected_params = 0u64;

    for (spec, &dt) in input.tensors.iter().zip(chosen_pack.dtypes.iter()) {
        tensor_dtypes.insert(spec.name.clone(), dt);
        let p = spec.total_params();
        *dtype_param_counts.entry(dt.name().to_owned()).or_insert(0) += p;

        let is_protected_role = matches!(
            spec.role,
            TensorRole::LmHead
                | TensorRole::TokenEmbedding
                | TensorRole::Indexer
                | TensorRole::AttnValueOrOutput
                | TensorRole::SharedExpertOrDenseLead
                | TensorRole::SuperWeightDownProj
        );
        let is_high_prec = matches!(
            dt,
            DType::F32 | DType::F16 | DType::BF16 | DType::Q8_0 | DType::U_PROG24 | DType::UQ4_BF
        );
        if is_protected_role && is_high_prec {
            protected_params += p;
        }
    }

    let weights_bytes = chosen_pack.weights_bytes;
    let total_bytes = reserve_bytes + scratch_bytes + kv_rec.bytes_per_node + weights_bytes;
    let fits = total_bytes <= budget_bytes;
    let effective_bpw = if total_params > 0 {
        (weights_bytes as f64 * 8.0) / (total_params as f64)
    } else {
        0.0
    };
    let protected_param_fraction = if total_params > 0 {
        (protected_params as f64) / (total_params as f64)
    } else {
        0.0
    };
    let below_4_2_gib_threshold = weights_bytes < WEIGHT_EVICTION_THRESHOLD_BYTES;

    let mut advisories = Vec::new();
    if !fits {
        let deficit_gib = (total_bytes - budget_bytes) as f64 / (GIB as f64);
        advisories.push(format!(
            "OVER BUDGET by {deficit_gib:.2} GiB/node: increase --tp, shorten --ctx, or select a smaller model tier."
        ));
    }
    if input.workload.is_precision_sensitive()
        && effective_bpw < input.workload.preferred_min_bulk_bpw()
    {
        if effective_bpw < 4.25 {
            advisories.push(format!(
                "Workload '{}' at {:.2} bpw crosses below the 4-bit reasoning floor: ICLR 2026 Pareto results show a smaller 8-bit model outperforms a compressed sub-4-bit model on math, code, and JSON.",
                input.workload.as_str(),
                effective_bpw
            ));
        } else {
            advisories.push(format!(
                "Workload '{}' is packed to {:.2} bpw (< 6.5 bpw); verify MATH/code/JSON retention against a smaller Q8_0 model under the same memory ceiling.",
                input.workload.as_str(),
                effective_bpw
            ));
        }
    }
    if effective_bpw < 4.0 && total_params > 0 {
        advisories.push(format!(
            "Sub-4-bit regime ({effective_bpw:.2} bpw): PTQ quality drops steeply across the 4->3-bit knee; calibrate with multi-domain 2048-4096 token --imatrix sequences and gate with KLD_99."
        ));
    }
    if let Some(d_n) = input.overtraining_d_over_n
        && d_n > 1000.0
        && effective_bpw < 6.0
    {
        advisories.push(format!(
            "High overtraining ratio D/N={d_n:.0} (>1000): precision scaling laws predict steeper PTQ degradation below 6 bpw; protect attention/down_proj and validate tail KLD_99."
        ));
    }
    if kv_rec.eviction_preferred {
        advisories.push(
            "Static weights < ~4.2 GiB threshold: allocate extra memory to higher-precision weights and use KV token eviction rather than sub-8-bit KV quantization.".to_owned(),
        );
    }
    let exceeds_fast_interleaved = input
        .fast_interleaved_bytes
        .is_some_and(|fast| fast > 0 && total_bytes > fast);
    if let Some(fast) = input.fast_interleaved_bytes
        && exceeds_fast_interleaved
    {
        advisories.push(format!(
            "Asymmetrical / Flex Mode notice: planned resident footprint ({:.2} GiB) exceeds fast interleaved zone ({:.2} GiB); cold expert tail will spill into lower-bandwidth single-channel RAM.",
            total_bytes as f64 / (GIB as f64),
            fast as f64 / (GIB as f64),
        ));
    }

    BudgetQuantPlan {
        fits,
        workload: input.workload,
        budget_bytes,
        reserve_bytes,
        scratch_bytes,
        kv: kv_rec,
        weights_bytes,
        total_bytes,
        total_params,
        effective_bpw,
        protected_param_fraction,
        below_4_2_gib_threshold,
        exceeds_fast_interleaved,
        tensor_dtypes,
        dtype_param_counts,
        advisories,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn synthetic_dense_8b_specs(
        n_layers: usize,
        hidden: usize,
        inter: usize,
    ) -> Vec<TensorPlanSpec> {
        let mut specs = Vec::new();
        specs.push(TensorPlanSpec {
            name: "token_embd.weight".to_owned(),
            role: classify_tensor_role("token_embd.weight", None, n_layers, n_layers),
            rows: 128_256,
            cols: hidden,
            count: 1,
            sensitivity_boost: 1.0,
        });
        specs.push(TensorPlanSpec {
            name: "output.weight".to_owned(),
            role: classify_tensor_role("output.weight", None, n_layers, n_layers),
            rows: 128_256,
            cols: hidden,
            count: 1,
            sensitivity_boost: 1.0,
        });
        for l in 0..n_layers {
            for (suffix, rows, cols) in [
                ("attn_q.weight", hidden, hidden),
                ("attn_k.weight", hidden / 4, hidden),
                ("attn_v.weight", hidden / 4, hidden),
                ("attn_output.weight", hidden, hidden),
                ("ffn_gate.weight", inter, hidden),
                ("ffn_up.weight", inter, hidden),
                ("ffn_down.weight", hidden, inter),
            ] {
                let name = format!("blk.{l}.{suffix}");
                specs.push(TensorPlanSpec {
                    role: classify_tensor_role(&name, Some(l), n_layers, n_layers),
                    name,
                    rows,
                    cols,
                    count: 1,
                    sensitivity_boost: 1.0,
                });
            }
        }
        specs
    }

    #[test]
    fn classify_protects_edge_and_super_weight_layers() {
        assert_eq!(
            classify_tensor_role("blk.0.ffn_gate_inp.weight", Some(0), 32, 0),
            TensorRole::LockedF32
        );
        assert_eq!(
            classify_tensor_role("output.weight", None, 32, 0),
            TensorRole::LmHead
        );
        assert_eq!(
            classify_tensor_role("blk.4.attn_v.weight", Some(4), 32, 0),
            TensorRole::AttnValueOrOutput
        );
        // Layer 0 (edge), layer 6 (multiple of 3), layer 31 (edge) down_proj are SuperWeightDownProj
        assert_eq!(
            classify_tensor_role("blk.0.ffn_down_exps.weight", Some(0), 32, 0),
            TensorRole::SuperWeightDownProj
        );
        assert_eq!(
            classify_tensor_role("blk.6.ffn_down_exps.weight", Some(6), 32, 0),
            TensorRole::SuperWeightDownProj
        );
        // Middle non-multiple-of-3 bulk gate is BulkFfnOrExpert
        assert_eq!(
            classify_tensor_role("blk.10.ffn_gate_exps.weight", Some(10), 32, 0),
            TensorRole::BulkFfnOrExpert
        );
    }

    #[test]
    fn tight_8gb_vs_16gb_vs_32gb_budget_planner() {
        let specs = synthetic_dense_8b_specs(32, 4096, 14336);

        // 16 GiB Reasoning budget -> fits at ~8-bit (or mixed Q8_0/U_PROG24) with Q8_0 KV
        let plan_16 = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 16 * GIB,
            reserve_bytes_per_node: Some(2 * GIB),
            scratch_bytes_per_node: Some(GIB),
            kv_bytes_q8_per_node: 2 * GIB,
            kv_bytes_q4h_per_node: GIB,
            workload: WorkloadClass::Reasoning,
            context_len: 32768,
            concurrency: 1,
            overtraining_d_over_n: Some(1800.0),
            fast_interleaved_bytes: None,
            tensors: specs.clone(),
        });
        assert!(plan_16.fits, "16 GiB plan should fit 8B model");
        assert!(plan_16.effective_bpw >= 6.0);
        assert_eq!(plan_16.tensor_dtypes["output.weight"], DType::Q8_0);

        // 8 GiB Knowledge budget at 64K ctx -> Q8_0 KV (4 GiB) doesn't fit 8B, so planner switches KV to Q4_H (~2.125 GiB)
        // while keeping lm_head and attn_v protected.
        let plan_8 = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 8 * GIB,
            reserve_bytes_per_node: Some(GIB),
            scratch_bytes_per_node: Some(512 * 1024 * 1024),
            kv_bytes_q8_per_node: 4 * GIB,
            kv_bytes_q4h_per_node: 2 * GIB + 128 * 1024 * 1024,
            workload: WorkloadClass::Knowledge,
            context_len: 65536,
            concurrency: 1,
            overtraining_d_over_n: Some(1800.0),
            fast_interleaved_bytes: None,
            tensors: specs.clone(),
        });
        assert!(plan_8.fits, "8 GiB plan should fit 8B model with Q4_H KV");
        assert_eq!(plan_8.kv.dtype_name, "q4_h");
        assert!(plan_8.effective_bpw < 5.0);
        assert!(matches!(
            plan_8.tensor_dtypes["output.weight"],
            DType::Q8_0 | DType::U_PROG24
        ));
        assert!(matches!(
            plan_8.tensor_dtypes["blk.5.attn_v.weight"],
            DType::Q8_0 | DType::U_PROG24
        ));
    }

    #[test]
    fn small_model_triggers_4_2_gib_eviction_advisory() {
        let specs = synthetic_dense_8b_specs(16, 2048, 5632);
        let plan = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 8 * GIB,
            reserve_bytes_per_node: Some(GIB),
            scratch_bytes_per_node: Some(512 * 1024 * 1024),
            kv_bytes_q8_per_node: GIB,
            kv_bytes_q4h_per_node: 512 * 1024 * 1024,
            workload: WorkloadClass::Code,
            context_len: 16384,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: None,
            tensors: specs,
        });
        assert!(plan.fits);
        assert!(plan.below_4_2_gib_threshold);
        assert!(plan.kv.eviction_preferred);
        assert_eq!(plan.kv.dtype_name, "q8_0");
    }

    #[test]
    fn flex_mode_budget_flags_fast_zone_spill() {
        let specs = synthetic_dense_8b_specs(32, 4096, 14336);
        let plan = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 56 * GIB,
            reserve_bytes_per_node: Some(6 * GIB),
            scratch_bytes_per_node: Some(GIB),
            kv_bytes_q8_per_node: 2 * GIB,
            kv_bytes_q4h_per_node: GIB,
            workload: WorkloadClass::Reasoning,
            context_len: 8192,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: Some(16 * GIB),
            tensors: specs,
        });
        assert!(plan.fits);
        assert!(plan.exceeds_fast_interleaved);
        assert!(plan.advisories.iter().any(|a| a.contains("Flex Mode")));
    }

    #[test]
    fn hard_roof_budget_does_not_subtract_hidden_reserve() {
        let specs = synthetic_dense_8b_specs(32, 4096, 14336);
        let plan = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 14 * GIB,
            reserve_bytes_per_node: None,
            scratch_bytes_per_node: Some(GIB),
            kv_bytes_q8_per_node: 2 * GIB,
            kv_bytes_q4h_per_node: GIB,
            workload: WorkloadClass::Reasoning,
            context_len: 32768,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: None,
            tensors: specs,
        });
        assert_eq!(plan.reserve_bytes, 0);
        assert!(plan.fits);
        assert!(plan.total_bytes <= 14 * GIB);
    }

    #[test]
    fn moe_3d_tensors_never_select_2d_only_u3_tmac() {
        let specs = vec![
            TensorPlanSpec {
                name: "token_embd.weight".to_owned(),
                role: TensorRole::TokenEmbedding,
                rows: 151_936,
                cols: 2304,
                count: 1,
                sensitivity_boost: 1.0,
            },
            TensorPlanSpec {
                name: "blk.10.ffn_gate_exps.weight".to_owned(),
                role: TensorRole::BulkFfnOrExpert,
                rows: 1152,
                cols: 2304,
                count: 128,
                sensitivity_boost: 1.0,
            },
            TensorPlanSpec {
                name: "blk.10.ffn_up_exps.weight".to_owned(),
                role: TensorRole::BulkFfnOrExpert,
                rows: 1152,
                cols: 2304,
                count: 128,
                sensitivity_boost: 1.2,
            },
            TensorPlanSpec {
                name: "blk.10.ffn_down_exps.weight".to_owned(),
                role: TensorRole::EdgeLayerFfn,
                rows: 2304,
                cols: 1152,
                count: 128,
                sensitivity_boost: 1.0,
            },
        ];
        // Tight budget that forces compression of one member of the gate/up pair first
        let plan = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 2 * GIB,
            reserve_bytes_per_node: Some(0),
            scratch_bytes_per_node: Some(256 * 1024 * 1024),
            kv_bytes_q8_per_node: 256 * 1024 * 1024,
            kv_bytes_q4h_per_node: 256 * 1024 * 1024,
            workload: WorkloadClass::General,
            context_len: 32768,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: None,
            tensors: specs,
        });
        assert_eq!(plan.tensor_dtypes["token_embd.weight"], DType::Q8_0);
        assert_eq!(
            plan.tensor_dtypes["blk.10.ffn_gate_exps.weight"],
            plan.tensor_dtypes["blk.10.ffn_up_exps.weight"]
        );
        for name in [
            "blk.10.ffn_gate_exps.weight",
            "blk.10.ffn_up_exps.weight",
            "blk.10.ffn_down_exps.weight",
        ] {
            assert!(
                matches!(
                    plan.tensor_dtypes[name],
                    DType::Q8_0 | DType::U_PROG24 | DType::U3_TMAC_64
                ),
                "3D MoE tensor {name} assigned unsupported dtype: {:?}",
                plan.tensor_dtypes[name]
            );
        }
    }

    #[test]
    fn budget_planner_never_assigns_two_bit_u2_tmac() {
        let specs = synthetic_dense_8b_specs(32, 4096, 14336);
        let plan = solve_budget_quant_plan(&BudgetPlanInput {
            budget_bytes_per_node: 2 * GIB,
            reserve_bytes_per_node: Some(256 * 1024 * 1024),
            scratch_bytes_per_node: Some(256 * 1024 * 1024),
            kv_bytes_q8_per_node: 512 * 1024 * 1024,
            kv_bytes_q4h_per_node: 256 * 1024 * 1024,
            workload: WorkloadClass::Knowledge,
            context_len: 8192,
            concurrency: 1,
            overtraining_d_over_n: None,
            fast_interleaved_bytes: None,
            tensors: specs,
        });
        assert!(
            !plan.fits,
            "2 GiB must not falsely claim to fit an 8B model"
        );
        assert!(
            plan.tensor_dtypes.values().all(|&dt| dt != DType::U2_TMAC),
            "budget planner must never fall back to 2-bit U2_TMAC"
        );
    }
}
