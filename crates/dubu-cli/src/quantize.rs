use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context, Result, bail};
use dubu_core::{
    BudgetPlanInput, BudgetQuantPlan, DType, DeviceProfile, DubuShardStreamingPlane,
    DubuShardWriter, ImatrixTable, KVALUES_FP4, SHARD_SSD_ALIGN, StorageTier, TensorPlanSpec,
    UmaMemoryBudget, WorkloadClass, classify_tensor_role, dequantize_row, exact_matrix_bytes,
    f32_to_f16_bits, quantize_q8_0_row, quantize_u2_i8_64_with_imatrix,
    quantize_u2_i8_block32_diag_ldlq, quantize_u2_i8_with_imatrix,
    quantize_u3_sliced_block32_diag_ldlq, quantize_u3_sliced_with_imatrix,
    quantize_u8_h_with_imatrix, quantize_uprog24_block32_diag_ldlq, quantize_uprog24_with_imatrix,
    quantize_uprog45_block32_diag_ldlq, quantize_uprog45_with_imatrix,
    quantize_uprog46_block32_diag_ldlq, quantize_uprog46_with_imatrix,
    quantize_ures24_with_imatrix, quantize_uspq3_ldlq_block32_diag_ldlq,
    quantize_uspq3_ldlq_with_imatrix, repack_q8_0_multi_bytes, solve_budget_quant_plan,
    ue4m3_to_f32,
};
use dubu_gguf::{GgmlType, GgufFile, ImatrixFile};
use dubu_kv::KvDType;
use dubu_models::{ModelArch, ModelConfig};
use dubu_tokenizer::Tokenizer;
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantRecipe {
    M31MaxQual,
    M31_1mHq,
    Qwen4_24Gb,
    Qwen4Dq4,
    Inkling2Small4NodeHq,
    Ernie55Flash2NodeHq,
    DeepSeek41_2NodeHq,
    Budget,
    Ladder,
}

static BLOCK_LDLQ_ACTIVE: AtomicBool = AtomicBool::new(false);
static E2E_QP_ACTIVE: AtomicBool = AtomicBool::new(false);

struct BlockLdlqGuard(bool);
impl BlockLdlqGuard {
    fn enter(enabled: bool) -> Self {
        let prev = BLOCK_LDLQ_ACTIVE.swap(enabled, Ordering::SeqCst);
        Self(prev)
    }
}
impl Drop for BlockLdlqGuard {
    fn drop(&mut self) {
        BLOCK_LDLQ_ACTIVE.store(self.0, Ordering::SeqCst);
    }
}

struct E2eQpGuard(bool);
impl E2eQpGuard {
    fn enter(enabled: bool) -> Self {
        let prev = E2E_QP_ACTIVE.swap(enabled, Ordering::SeqCst);
        Self(prev)
    }
}
impl Drop for E2eQpGuard {
    fn drop(&mut self) {
        E2E_QP_ACTIVE.store(self.0, Ordering::SeqCst);
    }
}

#[inline]
fn use_block_ldlq_or_e2e_qp(cols: usize) -> bool {
    (BLOCK_LDLQ_ACTIVE.load(Ordering::Relaxed) || E2E_QP_ACTIVE.load(Ordering::Relaxed))
        && cols.is_multiple_of(32)
}

impl QuantRecipe {
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "m31-maxqual" => Ok(Self::M31MaxQual),
            "m31-1m-hq" => Ok(Self::M31_1mHq),
            "qwen4-24gb" => Ok(Self::Qwen4_24Gb),
            "qwen4-dq4" => Ok(Self::Qwen4Dq4),
            "inkling2-small-4node-hq" => Ok(Self::Inkling2Small4NodeHq),
            "ernie55-flash-2node-hq" => Ok(Self::Ernie55Flash2NodeHq),
            "deepseek41-2node-hq" => Ok(Self::DeepSeek41_2NodeHq),
            "budget" => Ok(Self::Budget),
            "ladder" => Ok(Self::Ladder),
            other => {
                bail!(
                    "unknown recipe '{other}' (expected budget, ladder, m31-maxqual, m31-1m-hq, qwen4-24gb, qwen4-dq4, inkling2-small-4node-hq, ernie55-flash-2node-hq, deepseek41-2node-hq)"
                )
            }
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::M31MaxQual => "m31-maxqual",
            Self::M31_1mHq => "m31-1m-hq",
            Self::Qwen4_24Gb => "qwen4-24gb",
            Self::Qwen4Dq4 => "qwen4-dq4",
            Self::Inkling2Small4NodeHq => "inkling2-small-4node-hq",
            Self::Ernie55Flash2NodeHq => "ernie55-flash-2node-hq",
            Self::DeepSeek41_2NodeHq => "deepseek41-2node-hq",
            Self::Budget => "budget",
            Self::Ladder => "ladder",
        }
    }

    fn tensor_dtype(self, name: &str, layer_idx: Option<usize>) -> DType {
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
            || name.ends_with(".ssm_a.weight")
            || name.contains(".hc_")
            || name == "hc_head_read.weight"
            || name.ends_with(".scale")
            || name.ends_with(".attn_sinks.weight")
            || name.ends_with(".attn_vha.weight")
            || name.ends_with(".attn_compressor_ape.weight")
            || name.ends_with(".exp_scale.weight")
            || name.ends_with("_base.weight")
            || name.ends_with("_scale.weight")
            || name.ends_with(".engram_gate.weight")
        {
            return DType::F32;
        }
        if name == "per_layer_token_embd.weight" || name == "per_layer_tok_embd.weight" {
            return DType::Q8_0;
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
            || name.contains(".indexer_attn_k")
            || name.contains(".indexer_attn_q_b")
            || name.contains(".indexer_proj")
            || name.contains(".attn_compressor_kv")
            || name.contains(".attn_compressor_gate")
            || name.contains(".attn_comp_wkv")
            || name.contains(".attn_comp_wgate")
            || name.contains(".engram_kv")
        {
            return DType::Q8_0;
        }
        if name == "token_embd.weight" || name == "output.weight" {
            return DType::Q8_0;
        }
        if name.contains(".ffn_") && name.contains("_exps.weight") {
            return match self {
                Self::M31_1mHq => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::M31MaxQual => {
                    if name.contains("ffn_down_exps")
                        || layer_idx.is_some_and(|l| !(16..40).contains(&l))
                    {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::Qwen4_24Gb => {
                    if layer_idx.is_some_and(|l| !(2..38).contains(&l))
                        || (name.contains("ffn_down_exps") && layer_idx.is_some_and(|l| l % 3 == 0))
                    {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
                Self::Qwen4Dq4 | Self::Inkling2Small4NodeHq => DType::DQ4,
                Self::Ernie55Flash2NodeHq => {
                    if name.contains("ffn_down_exps")
                        && layer_idx.is_some_and(|l| !(5..38).contains(&l))
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::DeepSeek41_2NodeHq => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ3
                    } else {
                        DType::DQ2
                    }
                }
                Self::Budget | Self::Ladder => {
                    if name.contains("ffn_down_exps") {
                        DType::DQ4
                    } else {
                        DType::DQ3
                    }
                }
            };
        }
        if name.contains(".attn_")
            || name.contains(".ffn_")
            || name.contains(".ssm_")
            || name.contains(".hc_")
            || name.starts_with("output_hc_")
            || name.starts_with("hc_head_")
            || name.contains(".ple_key")
            || name.contains(".ple_value")
            || name.contains(".nextn.eh_proj")
            || name.contains(".engram_kv")
        {
            return match self {
                Self::M31_1mHq | Self::M31MaxQual => {
                    if name.contains(".attn_k.")
                        || name.contains(".attn_v.")
                        || name.contains(".ffn_")
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::Qwen4_24Gb => {
                    if name.contains(".attn_v.")
                        || name.contains(".attn_output.")
                        || name.contains(".ssm_out.")
                        || name.contains(".ffn_gate_shexp.")
                        || name.contains(".ffn_up_shexp.")
                        || name.contains(".ffn_down_shexp.")
                    {
                        DType::Q8_0
                    } else {
                        DType::DQ4
                    }
                }
                Self::Qwen4Dq4
                | Self::Inkling2Small4NodeHq
                | Self::Ernie55Flash2NodeHq
                | Self::DeepSeek41_2NodeHq => DType::Q8_0,
                Self::Budget | Self::Ladder => {
                    if name.contains(".attn_v.")
                        || name.contains(".attn_output.")
                        || name.contains(".ssm_out.")
                        || name.contains(".ffn_gate_shexp.")
                        || name.contains(".ffn_up_shexp.")
                        || name.contains(".ffn_down_shexp.")
                    {
                        DType::DQ8
                    } else if name.contains(".attn_q")
                        || name.contains(".attn_k")
                        || name.contains(".ffn_")
                    {
                        DType::DQ5
                    } else {
                        DType::DQ6
                    }
                }
            };
        }
        DType::BF16
    }
}

pub enum ResolvedRecipe {
    Static(QuantRecipe),
    Planned { plan: Box<BudgetQuantPlan> },
}

impl ResolvedRecipe {
    pub fn name(&self) -> &str {
        match self {
            Self::Static(r) => r.name(),
            Self::Planned { .. } => "budget",
        }
    }

    pub fn tensor_dtype(
        &self,
        name: &str,
        layer_idx: Option<usize>,
        n_layers: usize,
        n_dense_lead: usize,
    ) -> DType {
        match self {
            Self::Static(r) => r.tensor_dtype(name, layer_idx),
            Self::Planned { plan } => {
                if let Some(&dt) = plan.tensor_dtypes.get(name) {
                    return dt;
                }
                if let Some(stem) = name.strip_suffix(".attn_qkv_gate.weight")
                    && let Some(&dt) = plan.tensor_dtypes.get(&format!("{stem}.attn_qkv.weight"))
                {
                    return dt;
                }
                if let Some((stem, kind)) = name
                    .rsplit_once(".hc_")
                    .and_then(|(s, r)| Some((s, r.strip_suffix(".weight")?)))
                    && matches!(
                        kind,
                        "attn_down" | "attn_inject" | "ffn_down" | "ffn_inject"
                    )
                {
                    let which = if kind.starts_with("attn") {
                        "attn"
                    } else {
                        "ffn"
                    };
                    if let Some(&dt) = plan
                        .tensor_dtypes
                        .get(&format!("{stem}.hc_{which}_down_inject.weight"))
                    {
                        return dt;
                    }
                }
                if let Some(&dt) = name
                    .strip_prefix("hc_head_")
                    .and_then(|s| plan.tensor_dtypes.get(&format!("output_hc_{s}")))
                {
                    return dt;
                }
                match classify_tensor_role(name, layer_idx, n_layers, n_dense_lead) {
                    dubu_core::TensorRole::LockedF32 => DType::F32,
                    dubu_core::TensorRole::LmHead
                    | dubu_core::TensorRole::TokenEmbedding
                    | dubu_core::TensorRole::Indexer
                    | dubu_core::TensorRole::AttnValueOrOutput
                    | dubu_core::TensorRole::SharedExpertOrDenseLead => DType::Q8_0,
                    _ => DType::DQ4,
                }
            }
        }
    }
}

pub struct QuantizeArgs {
    pub input: PathBuf,
    pub imatrix: Option<PathBuf>,
    pub tp: usize,
    pub recipe: String,
    pub output_dir: PathBuf,
    pub threads: usize,
    pub analyze: bool,
    pub budget_gb: Option<f64>,
    pub workload: String,
    pub ctx: Option<usize>,
    pub batch: usize,
    pub d_over_n: Option<f64>,
    pub block_ldlq: bool,
    pub e2e_qp: bool,
}

pub fn run_quantize(args: QuantizeArgs) -> Result<()> {
    let _ldlq_guard = BlockLdlqGuard::enter(args.block_ldlq);
    let _e2e_qp_guard = E2eQpGuard::enter(args.e2e_qp || args.block_ldlq);
    if args.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(args.threads)
            .build_global();
    }
    if args.tp == 0 {
        bail!("--tp must be >= 1");
    }
    let recipe = QuantRecipe::parse(&args.recipe)?;
    let is_hf_dir =
        args.input.is_dir() && args.input.join("model.safetensors.index.json").is_file();

    let (config, tokenizer_opt) = if is_hf_dir {
        let cfg = ModelConfig::from_hf_dir(&args.input)
            .context("failed to parse HF config.json from --input")?;
        let tok = Tokenizer::from_hf_dir(&args.input).ok();
        (cfg, tok)
    } else {
        let gguf = GgufFile::open(&args.input)
            .with_context(|| format!("failed to open GGUF input {}", args.input.display()))?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf.metadata).ok();
        (cfg, tok)
    };

    let imatrix = if let Some(im_path) = &args.imatrix {
        tracing::info!("loading imatrix from {}", im_path.display());
        Some(ImatrixFile::load(im_path).context("failed to load imatrix GGUF")?)
    } else {
        None
    };

    let use_budget_planner = recipe == QuantRecipe::Budget
        || (recipe == QuantRecipe::Ladder && args.budget_gb.is_some());
    let resolved = if use_budget_planner {
        let workload = WorkloadClass::parse(&args.workload)?;
        let budget_gb = args.budget_gb.unwrap_or_else(|| {
            UmaMemoryBudget::for_system_uma(UmaMemoryBudget::detect_system_ram())
                .allocatable_bytes() as f64
                / (1024.0 * 1024.0 * 1024.0)
        });
        let ctx = args
            .ctx
            .unwrap_or_else(|| config.max_context_len.clamp(4096, 32_768));
        let plan = build_model_budget_plan(
            &config,
            args.tp,
            budget_gb,
            workload,
            ctx,
            args.batch.max(1),
            args.d_over_n,
            imatrix.as_ref(),
        )?;
        print_budget_analysis(&plan, args.tp);
        ResolvedRecipe::Planned {
            plan: Box::new(plan),
        }
    } else {
        print_analysis(&config, args.tp, recipe);
        ResolvedRecipe::Static(recipe)
    };

    if args.analyze {
        return Ok(());
    }

    std::fs::create_dir_all(&args.output_dir).with_context(|| {
        format!(
            "failed to create output directory {}",
            args.output_dir.display()
        )
    })?;

    let metadata_json = serde_json::json!({
        "config": config,
        "tokenizer": tokenizer_opt.as_ref().map(|t| t.to_serializable()),
    });

    let mut writers = Vec::with_capacity(args.tp);
    for rank in 0..args.tp {
        let out_path = args
            .output_dir
            .join(dubu_core::dubu_weight_filename(rank, args.tp));
        let w = DubuShardWriter::create(
            &out_path,
            config.arch.prefix(),
            rank,
            args.tp,
            "tp",
            resolved.name(),
            metadata_json.clone(),
        )
        .with_context(|| format!("failed to create {}", out_path.display()))?;
        writers.push(w);
    }

    if is_hf_dir {
        let mut st = SafeTensorsSource::open(&args.input)?;
        if config.arch == ModelArch::DeepSeekV41 {
            quantize_hf_deepseek41(
                &mut st,
                &config,
                &resolved,
                imatrix.as_ref(),
                &mut writers,
                &args.output_dir,
                &metadata_json,
            )?;
        } else {
            quantize_hf_model(&mut st, &config, &resolved, imatrix.as_ref(), &mut writers)?;
        }
    } else {
        let gguf = GgufFile::open(&args.input)?;
        quantize_gguf_model(&gguf, &config, &resolved, imatrix.as_ref(), &mut writers)?;
    }

    for (rank, w) in writers.into_iter().enumerate() {
        let header = w.finish()?;
        let payload_bytes: u64 = header.tensors.iter().map(|t| t.total_bytes()).sum();
        let out_path = args
            .output_dir
            .join(dubu_core::dubu_weight_filename(rank, args.tp));
        let disk_bytes = std::fs::metadata(&out_path)?.len();
        println!(
            "wrote {} ({} tensors, {:.2} GiB payload, {:.2} GiB on disk)",
            out_path.display(),
            header.tensors.len(),
            payload_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn est_matrix_bytes(rows: usize, cols: usize, dt: DType) -> usize {
    match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::DQ4 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 32;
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

fn print_analysis(config: &ModelConfig, tp: usize, recipe: QuantRecipe) {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let vocab_tp = config.vocab_size / tp;

    let emb_dt = recipe.tensor_dtype("token_embd.weight", None);
    let out_dt = recipe.tensor_dtype("output.weight", None);
    let attn_dt = recipe.tensor_dtype("blk.0.attn_q.weight", Some(0));
    let dense_dt = recipe.tensor_dtype("blk.0.ffn_gate.weight", Some(0));
    let ik_dt = recipe.tensor_dtype("blk.0.indexer.q_proj.weight", Some(0));

    let emb_bytes = est_matrix_bytes(vocab_tp, h, emb_dt);
    let out_bytes = est_matrix_bytes(vocab_tp, h, out_dt);
    if config.arch == ModelArch::Qwen4 {
        let q4 = &config.frontier.qwen4;
        let ple_rows: usize = q4.ple_vocab_sizes.iter().map(|&v| v as usize).sum();
        let ple_dt = recipe.tensor_dtype("per_layer_token_embd.weight", None);
        let host_ple_bytes = if ple_rows > 0 {
            est_matrix_bytes(ple_rows, 128, ple_dt)
        } else {
            // Standard Qwen4-35B-A3B PLE (~20.5B parameters)
            est_matrix_bytes(20_500_000_000 / 128, 128, ple_dt)
        };
        let mut q4_attn = 0usize;
        let mut q4_moe = 0usize;
        let mut q4_shared = 0usize;
        let ssm_k_dim = q4.ssm_k_heads * q4.ssm_d_k;
        let ssm_v_dim = q4.ssm_v_heads * q4.ssm_d_v;
        for l in 0..config.n_layers {
            if q4.is_recurrent_layer(l) {
                q4_attn += est_matrix_bytes((ssm_k_dim * 2 + ssm_v_dim * 2) / tp, h, attn_dt)
                    + est_matrix_bytes(h, ssm_v_dim / tp, attn_dt);
            } else {
                q4_attn += est_matrix_bytes(q_dim * 2 / tp, h, attn_dt)
                    + est_matrix_bytes(kv_dim / tp, h, attn_dt) * 2
                    + est_matrix_bytes(h, q_dim / tp, attn_dt);
            }
            let gate_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_exps.weight"), Some(l));
            let up_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_up_exps.weight"), Some(l));
            let down_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_down_exps.weight"), Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            q4_moe += config.n_experts
                * (est_matrix_bytes(ex_inter, h, gate_dt)
                    + est_matrix_bytes(ex_inter, h, up_dt)
                    + est_matrix_bytes(h, ex_inter, down_dt));
            let sh = config.frontier.shared_intermediate_size / tp;
            q4_shared += est_matrix_bytes(sh, h, dense_dt) * 2 + est_matrix_bytes(h, sh, dense_dt);
        }
        let weights_total = emb_bytes + out_bytes + q4_attn + q4_moe + q4_shared;
        println!(
            "=== UMA Qwen4 Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (attn={:.2}, shared={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            q4_attn as f64 / gib,
            q4_shared as f64 / gib,
            q4_moe as f64 / gib
        );
        println!(
            "  Host/SSD PLE ({:<6})  : ~{:.2} GiB (SSD-offloaded via HostEmbeddingTable)",
            ple_dt.name(),
            host_ple_bytes as f64 / gib
        );
        println!(
            "  Est total system+VRAM  : ~{:.2} GiB",
            (weights_total + host_ple_bytes) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::NemoChonk {
        let nc = &config.frontier.nemochonk;
        let mut attn_b = 0usize;
        let mut ffn_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = (h + nc.hc_mult) * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let nh_ssm_tp = (nc.ssm_n_heads / tp).max(1);
        for l in 0..config.n_layers {
            let pfx = format!("blk.{l}");
            f32_b += (h + nc.hc_mult * 2 + nc.hc_mult * nc.hc_mult) * 4;
            let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
            if is_gdp {
                let d_l = nh_ssm_tp * nc.ssm_d_k;
                let v_l = nh_ssm_tp * nc.ssm_d_v;
                let r = nc.ssm_r_steps;
                let ch_l = d_l + r * (d_l + v_l);
                let q_dt = recipe.tensor_dtype(&format!("{pfx}.attn_q.weight"), Some(l));
                let k_dt = recipe.tensor_dtype(&format!("{pfx}.attn_k.weight"), Some(l));
                let v_dt = recipe.tensor_dtype(&format!("{pfx}.attn_v.weight"), Some(l));
                let g_dt = recipe.tensor_dtype(&format!("{pfx}.attn_gate.weight"), Some(l));
                let o_dt = recipe.tensor_dtype(&format!("{pfx}.attn_output.weight"), Some(l));
                let a_dt = recipe.tensor_dtype(&format!("{pfx}.ssm_alpha.weight"), Some(l));
                let b_dt = recipe.tensor_dtype(&format!("{pfx}.ssm_beta.weight"), Some(l));
                attn_b += est_matrix_bytes(d_l, h, q_dt)
                    + est_matrix_bytes(r * d_l, h, k_dt)
                    + est_matrix_bytes(r * v_l, h, v_dt)
                    + est_matrix_bytes(v_l, h, g_dt)
                    + est_matrix_bytes(h, v_l, o_dt)
                    + est_matrix_bytes(nh_ssm_tp, h, a_dt)
                    + est_matrix_bytes(r * nh_ssm_tp, h, b_dt);
                f32_b += (ch_l * nc.ssm_conv_kernel + nh_ssm_tp * 2 + v_l) * 4;
            } else {
                let q_dt = recipe.tensor_dtype(&format!("{pfx}.attn_q.weight"), Some(l));
                let k_dt = recipe.tensor_dtype(&format!("{pfx}.attn_k.weight"), Some(l));
                let v_dt = recipe.tensor_dtype(&format!("{pfx}.attn_v.weight"), Some(l));
                let o_dt = recipe.tensor_dtype(&format!("{pfx}.attn_output.weight"), Some(l));
                let iq_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.attn_q_b.weight"), Some(l));
                let ik_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.attn_k.weight"), Some(l));
                let ip_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.proj.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * config.head_dim, h, q_dt)
                    + est_matrix_bytes(config.head_dim, h, k_dt)
                    + est_matrix_bytes(config.head_dim, h, v_dt)
                    + est_matrix_bytes(h, nh_tp * config.head_dim, o_dt)
                    + est_matrix_bytes(nc.indexer_n_heads * nc.indexer_head_dim, h, iq_dt)
                    + est_matrix_bytes(nc.indexer_head_dim, h, ik_dt)
                    + est_matrix_bytes(nc.indexer_n_heads, h, ip_dt);
                f32_b += (h * 2 + nc.indexer_head_dim * 2) * 4;
            }
            let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
            let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
            if n_ff > 0 || n_ff_exp > 0 {
                f32_b += (h + nc.hc_mult * 2 + nc.hc_mult * nc.hc_mult) * 4;
                if n_ff_exp == 0 {
                    let inter = (n_ff / tp).max(1);
                    let u_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up.weight"), Some(l));
                    let d_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down.weight"), Some(l));
                    ffn_b += est_matrix_bytes(inter, h, u_dt) + est_matrix_bytes(h, inter, d_dt);
                } else {
                    let lat = nc.moe_latent_size;
                    let ex_inter = (n_ff_exp / tp).max(1);
                    let sh_u_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_up_shexp.weight"), Some(l));
                    let sh_d_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_down_shexp.weight"), Some(l));
                    let ld_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_latent_down.weight"), Some(l));
                    let lu_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_latent_up.weight"), Some(l));
                    let u_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up_exps.weight"), Some(l));
                    let d_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down_exps.weight"), Some(l));
                    ffn_b += est_matrix_bytes(ex_inter, h, sh_u_dt)
                        + est_matrix_bytes(h, ex_inter, sh_d_dt)
                        + est_matrix_bytes(lat, h, ld_dt)
                        + est_matrix_bytes(h, lat, lu_dt);
                    moe_b += config.n_experts
                        * (est_matrix_bytes(ex_inter, lat, u_dt)
                            + est_matrix_bytes(lat, ex_inter, d_dt));
                    f32_b += (nc.hc_mult + h + config.n_experts * h + config.n_experts + lat) * 4;
                }
            }
        }
        let weights_total = emb_bytes + out_bytes + attn_b + ffn_b + moe_b + f32_b;
        println!(
            "=== UMA NemoChonk Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            emb_bytes as f64 / gib,
            out_bytes as f64 / gib,
            attn_b as f64 / gib,
            ffn_b as f64 / gib,
            moe_b as f64 / gib,
            f32_b as f64 / gib,
        );
        return;
    }
    if config.arch == ModelArch::Ernie55 {
        let e55 = &config.frontier.ernie55;
        let mut attn_b = 0usize;
        let mut idx_b = 0usize;
        let mut dense_sh_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = h * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (e55.o_groups / tp).max(1);
        let hpg = (config.n_heads / e55.o_groups.max(1)).max(1);
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = e55.mla_qk_head_dim.saturating_sub(rot_dim);
        let hc = e55.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        let hc_fn_dt = recipe.tensor_dtype("output_hc_fn.weight", None);
        attn_b += est_matrix_bytes(hc, hc * h, hc_fn_dt);
        f32_b += (hc + 1) * 4;
        for l in 0..config.n_layers {
            let qa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_q_a.weight"), Some(l));
            let qb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_q_b.weight"), Some(l));
            let gate_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_gate.weight"), Some(l));
            let hc_dt = recipe.tensor_dtype(&format!("blk.{l}.hc_attn_fn.weight"), Some(l));
            attn_b += est_matrix_bytes(hc_mix, hc * h, hc_dt) * 2
                + est_matrix_bytes(e55.q_lora_rank, h, qa_dt);
            f32_b +=
                (h * 2 + e55.q_lora_rank + nh_tp + config.n_heads * nh_tp + (hc_mix + 3) * 2) * 4;
            let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
            if ratio != 0 {
                let kv_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_kv.weight"), Some(l));
                let oa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output_a.weight"), Some(l));
                let ob_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output_b.weight"), Some(l));
                let ckv_dt =
                    recipe.tensor_dtype(&format!("blk.{l}.attn_compressor_kv.weight"), Some(l));
                let cg_dt =
                    recipe.tensor_dtype(&format!("blk.{l}.attn_compressor_gate.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * e55.hca_head_dim, e55.q_lora_rank, qb_dt)
                    + est_matrix_bytes(o_grp_tp * e55.o_lora_rank, e55.q_lora_rank, gate_dt)
                    + est_matrix_bytes(e55.hca_head_dim, h, kv_dt)
                    + o_grp_tp * est_matrix_bytes(e55.o_lora_rank, hpg * e55.hca_head_dim, oa_dt)
                    + est_matrix_bytes(h, o_grp_tp * e55.o_lora_rank, ob_dt);
                idx_b += est_matrix_bytes(e55.hca_head_dim, h, ckv_dt)
                    + est_matrix_bytes(e55.hca_head_dim, h, cg_dt);
                f32_b += (e55.hca_head_dim * 2 + ratio * e55.hca_head_dim) * 4;
            } else {
                let mqa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_kv_a_mqa.weight"), Some(l));
                let kb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_k_b.weight"), Some(l));
                let vb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_v_b.weight"), Some(l));
                let wo_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output.weight"), Some(l));
                let ik_dt_e =
                    recipe.tensor_dtype(&format!("blk.{l}.indexer.attn_k.weight"), Some(l));
                let iq_dt_e =
                    recipe.tensor_dtype(&format!("blk.{l}.indexer.attn_q_b.weight"), Some(l));
                let ip_dt_e = recipe.tensor_dtype(&format!("blk.{l}.indexer.proj.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * e55.mla_qk_head_dim, e55.q_lora_rank, qb_dt)
                    + est_matrix_bytes(nh_tp * e55.mla_v_head_dim, e55.q_lora_rank, gate_dt)
                    + est_matrix_bytes(e55.kv_lora_rank + rot_dim, h, mqa_dt)
                    + nh_tp * est_matrix_bytes(e55.kv_lora_rank, qk_nope, kb_dt)
                    + nh_tp * est_matrix_bytes(e55.mla_v_head_dim, e55.kv_lora_rank, vb_dt)
                    + est_matrix_bytes(h, nh_tp * e55.mla_v_head_dim, wo_dt);
                idx_b += est_matrix_bytes(e55.indexer_head_dim, h, ik_dt_e)
                    + est_matrix_bytes(
                        e55.indexer_n_heads * e55.indexer_head_dim,
                        e55.q_lora_rank,
                        iq_dt_e,
                    )
                    + est_matrix_bytes(e55.indexer_n_heads, h, ip_dt_e);
                f32_b += (e55.kv_lora_rank + e55.indexer_head_dim * 2) * 4;
            }
            if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                dense_sh_b +=
                    est_matrix_bytes(inter, h, dense_dt) * 2 + est_matrix_bytes(h, inter, dense_dt);
            } else {
                let r_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_routed_down.weight"), Some(l));
                let sh_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_shexp.weight"), Some(l));
                let gu_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_exps.weight"), Some(l));
                let dn_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_down_exps.weight"), Some(l));
                let lat = e55.expert_latent_size.max(1);
                let sh = config.frontier.shared_intermediate_size;
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                dense_sh_b += est_matrix_bytes(lat, h, r_dt)
                    + est_matrix_bytes(h, lat, r_dt)
                    + if sh > 0 {
                        est_matrix_bytes(sh, h, sh_dt) * 2 + est_matrix_bytes(h, sh, sh_dt)
                    } else {
                        0
                    };
                moe_b += config.n_experts
                    * (est_matrix_bytes(ex_inter, lat, gu_dt) * 2
                        + est_matrix_bytes(lat, ex_inter, dn_dt));
                f32_b += (2 * config.n_experts * h + config.n_experts * 2 + lat) * 4;
            }
        }
        let weights_total = emb_bytes + out_bytes + attn_b + idx_b + dense_sh_b + moe_b + f32_b;
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len;
        let kv_f16 = config
            .kv_cache_config(&profile, ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA ERNIE 5.5 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, idx/comp={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            emb_bytes as f64 / gib,
            out_bytes as f64 / gib,
            attn_b as f64 / gib,
            idx_b as f64 / gib,
            dense_sh_b as f64 / gib,
            moe_b as f64 / gib,
            f32_b as f64 / gib,
        );
        println!(
            "  KV_F16 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_f16 as f64 / gib
        );
        println!(
            "  TOTAL PER NODE         : {:.2} GiB",
            (weights_total + kv_f16) as f64 / gib + 1.5
        );
        return;
    }
    if config.arch == ModelArch::DeepSeekV41 {
        let ds = &config.frontier.deepseek41;
        let rep_emb = est_matrix_bytes(config.vocab_size, h, emb_dt);
        let rep_out = if config.tie_word_embeddings {
            0
        } else {
            est_matrix_bytes(config.vocab_size, h, out_dt)
        };
        let mut attn_b = 0usize;
        let mut idx_b = 0usize;
        let mut sh_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = h * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (ds.o_groups.max(1) / tp).max(1);
        let hpg = (config.n_heads / ds.o_groups.max(1)).max(1);
        let hc = ds.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        for l in 0..config.n_layers {
            let pfx = format!("blk.{l}");
            attn_b += est_matrix_bytes(
                ds.q_lora_rank,
                h,
                recipe.tensor_dtype(&format!("{pfx}.attn_q_a.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                nh_tp * config.head_dim,
                ds.q_lora_rank,
                recipe.tensor_dtype(&format!("{pfx}.attn_q_b.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                config.head_dim,
                h,
                recipe.tensor_dtype(&format!("{pfx}.attn_kv.weight"), Some(l)),
            );
            attn_b += o_grp_tp
                * est_matrix_bytes(
                    ds.o_group_rank,
                    hpg * config.head_dim,
                    recipe.tensor_dtype(&format!("{pfx}.attn_out_a.0.weight"), Some(l)),
                );
            attn_b += est_matrix_bytes(
                h,
                o_grp_tp * ds.o_group_rank,
                recipe.tensor_dtype(&format!("{pfx}.attn_out_b.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                hc_mix,
                hc * h,
                recipe.tensor_dtype(&format!("{pfx}.hc_attn_fn.weight"), Some(l)),
            ) * 2;
            let ratio = ds.csa2_compress_ratios.get(l).copied().unwrap_or(0);
            if ratio > 0 {
                let comp_src = ds.csa2_comp_src.get(l).copied().unwrap_or(-1);
                if comp_src < 0 || comp_src as usize == l {
                    idx_b += est_matrix_bytes(config.head_dim, h, DType::Q8_0)
                        + est_matrix_bytes(config.head_dim, h, DType::Q8_0)
                        + est_matrix_bytes(ds.csa2_indexer_dim, config.head_dim, DType::Q8_0);
                }
                idx_b += est_matrix_bytes(
                    ds.csa2_indexer_heads * ds.csa2_indexer_dim,
                    ds.q_lora_rank,
                    DType::Q8_0,
                ) + est_matrix_bytes(ds.csa2_indexer_heads, h, DType::Q8_0);
            }
            if ds.engram_layers.contains(&l) {
                idx_b += est_matrix_bytes((hc + 1) * h, 6144, DType::Q8_0);
            }
            let gate_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_gate_exps.weight"), Some(l));
            let up_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up_exps.weight"), Some(l));
            let down_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down_exps.weight"), Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            moe_b += config.n_experts
                * (est_matrix_bytes(ex_inter, h, gate_dt)
                    + est_matrix_bytes(ex_inter, h, up_dt)
                    + est_matrix_bytes(h, ex_inter, down_dt));
            if config.frontier.has_shared_expert {
                let sh = config.frontier.shared_intermediate_size / tp;
                sh_b +=
                    est_matrix_bytes(sh, h, DType::Q8_0) * 2 + est_matrix_bytes(h, sh, DType::Q8_0);
            }
            f32_b += (h * 2 + config.n_experts * 2 + hc_mix * 2) * 4;
        }
        let weights_total = rep_emb + rep_out + attn_b + idx_b + sh_b + moe_b + f32_b;
        let engram_rows: usize = ds.engram_num_embeddings.iter().sum();
        let ssd_engram_b = engram_rows * (256 + 8);
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA DeepSeek-V4.1 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb+out={:.2}, attn={:.2}, idx/eg={:.2}, sh={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            (rep_emb + rep_out) as f64 / gib,
            attn_b as f64 / gib,
            idx_b as f64 / gib,
            sh_b as f64 / gib,
            moe_b as f64 / gib,
        );
        println!(
            "  SSD Engram (F8_E8M0)   : {:.2} GiB (engram.dubu, offloaded)",
            ssd_engram_b as f64 / gib
        );
        println!(
            "  KV_Q8 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }

    let mut attn_bytes = 0usize;
    let mut dense_bytes = 0usize;
    let mut moe_bytes = 0usize;
    let mut indexer_bytes = 0usize;
    let mut norm_router_bytes = h * 4; // output_norm

    let is_inkling = matches!(config.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop);
    let ink = &config.frontier.inkling2;

    for l in 0..config.n_layers {
        let q_dt = recipe.tensor_dtype("blk.0.attn_q.weight", Some(l));
        let k_dt = recipe.tensor_dtype("blk.0.attn_k.weight", Some(l));
        let o_dt = recipe.tensor_dtype("blk.0.attn_output.weight", Some(l));
        let sh_dt = recipe.tensor_dtype("blk.0.ffn_gate_shexp.weight", Some(l));
        let d_dt = recipe.tensor_dtype("blk.0.ffn_gate.weight", Some(l));
        attn_bytes += est_matrix_bytes(q_dim / tp, h, q_dt)
            + est_matrix_bytes(kv_dim / tp, h, k_dt) * 2
            + est_matrix_bytes(h, q_dim / tp, o_dt);
        if is_inkling {
            let is_swa = config
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let k_conv = ink.shortconv_kernel.max(2);
            let gate_dt = recipe.tensor_dtype("blk.0.attn_gate.weight", Some(l));
            let rel_dt = recipe.tensor_dtype("blk.0.attn_rel.weight", Some(l));
            let sink_dt = recipe.tensor_dtype("blk.0.attn_sink_proj.weight", Some(l));
            attn_bytes += est_matrix_bytes(q_dim / tp, h, gate_dt)
                + est_matrix_bytes((config.n_heads / tp).max(1) * ink.n_rel, h, rel_dt)
                + est_matrix_bytes((config.n_heads / tp).max(1), h, sink_dt);
            if !is_swa {
                let kc_dt = recipe.tensor_dtype("blk.0.attn_k_conv_proj.weight", Some(l));
                attn_bytes +=
                    est_matrix_bytes((config.n_kv_heads / tp).max(1) * k_conv, h, kc_dt) * 2;
                norm_router_bytes += h * 4 * 3;
            } else {
                norm_router_bytes += h * 4;
            }
            norm_router_bytes += (kv_dim / tp) * k_conv * 4 * 2
                + h * k_conv * 4 * 2
                + ink.rel_extent * ink.n_rel * 4
                + h * 4 * (if is_swa { 2 } else { 4 });
        } else {
            norm_router_bytes += h * 4 * 2 + config.head_dim * 4 * 2;
        }
        if config.frontier.minimax_m3.msa_indexer_dim > 0 {
            let ik_d = config.frontier.minimax_m3.msa_indexer_dim;
            let ik_h = config.frontier.minimax_m3.msa_indexer_heads;
            let iq_rows = if tp > 1 && ik_h.is_multiple_of(tp) {
                (ik_h / tp) * ik_d
            } else {
                ik_h * ik_d
            };
            indexer_bytes += est_matrix_bytes(iq_rows, h, ik_dt) + est_matrix_bytes(ik_d, h, ik_dt);
            norm_router_bytes += ik_d * 4 * 2;
        }
        if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
            let inter = config.intermediate_size / tp;
            dense_bytes += est_matrix_bytes(inter, h, d_dt) * 2 + est_matrix_bytes(h, inter, d_dt);
        } else {
            let sh = config.frontier.shared_intermediate_size / tp;
            if sh > 0 {
                dense_bytes += est_matrix_bytes(sh, h, sh_dt) * 2 + est_matrix_bytes(h, sh, sh_dt);
            }
            let gu_dt = recipe.tensor_dtype("blk.x.ffn_gate_exps.weight", Some(l));
            let dn_dt = recipe.tensor_dtype("blk.x.ffn_down_exps.weight", Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            let per_exp =
                est_matrix_bytes(ex_inter, h, gu_dt) * 2 + est_matrix_bytes(h, ex_inter, dn_dt);
            moe_bytes += per_exp * config.n_experts;
            norm_router_bytes += config.n_experts * h * 4 + config.n_experts * 4;
        }
    }

    let weights_total = emb_bytes
        + out_bytes
        + attn_bytes
        + dense_bytes
        + moe_bytes
        + indexer_bytes
        + norm_router_bytes;
    let kv_bytes_for = |n_ctx: usize| -> (usize, usize) {
        if is_inkling {
            let local_nkv = (config.n_kv_heads / tp).max(1);
            let n_swa = config
                .frontier
                .sliding_window_pattern
                .iter()
                .filter(|&&b| b)
                .count()
                .min(config.n_layers);
            let n_full = config.n_layers.saturating_sub(n_swa);
            let swa_toks = n_ctx.min(config.frontier.sliding_window.max(1));
            let kv_tokens = n_swa * swa_toks + n_full * n_ctx;
            let row_bytes = local_nkv * config.head_dim * 2 * 34 / 32;
            (kv_tokens * row_bytes, 0)
        } else {
            let kv = config.n_layers * n_ctx * (config.n_kv_heads / tp).max(1) * 2 * 68;
            let ik = if config.frontier.minimax_m3.msa_indexer_dim > 0 {
                config.n_layers * n_ctx * 68
            } else {
                0
            };
            (kv, ik)
        }
    };
    let ctx = config.max_context_len;
    let (kv_bytes_ctx, ik_bytes_ctx) = kv_bytes_for(ctx);
    let scratch_rdma_bytes = (1.5 * gib) as usize;
    let total_node = weights_total + kv_bytes_ctx + ik_bytes_ctx + scratch_rdma_bytes;

    println!(
        "=== UMA Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
        recipe.name()
    );
    println!(
        "  token_embd ({:<10}): {:.2} GiB / node",
        emb_dt.name(),
        emb_bytes as f64 / gib
    );
    println!(
        "  lm_head    ({:<10}): {:.2} GiB / node",
        out_dt.name(),
        out_bytes as f64 / gib
    );
    println!(
        "  attention  ({:<10}): {:.2} GiB / node",
        attn_dt.name(),
        attn_bytes as f64 / gib
    );
    println!(
        "  indexer    ({:<10}): {:.2} GiB / node",
        ik_dt.name(),
        indexer_bytes as f64 / gib
    );
    println!(
        "  dense+sh   ({:<10}): {:.2} GiB / node",
        dense_dt.name(),
        dense_bytes as f64 / gib
    );
    println!(
        "  routed moe             : {:.2} GiB / node",
        moe_bytes as f64 / gib
    );
    println!(
        "  norms+router (f32)     : {:.2} GiB / node",
        norm_router_bytes as f64 / gib
    );
    println!("  -------------------------------------------");
    println!(
        "  weights total / node   : {:.2} GiB",
        weights_total as f64 / gib
    );
    let kv_label = if is_inkling { "KV_Q8" } else { "KV_Q4" };
    println!(
        "  {kv_label} @ ctx={ctx:<7}: {:.2} GiB / node",
        kv_bytes_ctx as f64 / gib
    );
    println!(
        "  IK_Q4 @ ctx={ctx:<7}  : {:.2} GiB / node",
        ik_bytes_ctx as f64 / gib
    );
    println!(
        "  scratch + RDMA est     : {:.2} GiB / node",
        scratch_rdma_bytes as f64 / gib
    );
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        total_node as f64 / gib
    );
    if ctx >= 262_144 {
        let (kv256, ik256) = kv_bytes_for(262_144);
        println!(
            "  @ 256K ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv256 + ik256 + scratch_rdma_bytes) as f64 / gib,
            (kv256 + ik256) as f64 / gib
        );
    }
    if ctx >= 1_048_576 {
        let (kv1m, ik1m) = kv_bytes_for(1_048_576);
        println!(
            "  @ 1M   ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv1m + ik1m + scratch_rdma_bytes) as f64 / gib,
            (kv1m + ik1m) as f64 / gib
        );
    }
}

/// Build a budget-constrained mixed-precision weight & KV cache plan for `config`
/// targeting the canonical `.dubu` offset-binary Row-Quad ladder.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
) -> Result<BudgetQuantPlan> {
    let tp = tp.max(1);
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let vocab_tp = (config.vocab_size / tp).max(1);
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let boost = |name: &str, cols: usize, n_exp: usize| -> f64 {
        imatrix.map_or(1.0, |im| im.tensor_sensitivity_boost(name, cols, n_exp))
    };
    let mut tensors = Vec::new();
    let mut push_spec = |name: String, rows: usize, cols: usize, count: usize| {
        let layer_idx = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        let role = classify_tensor_role(&name, layer_idx, n_layers, n_dense_lead);
        let sb = boost(&name, cols, count);
        tensors.push(TensorPlanSpec::new(name, role, rows, cols, count, sb));
    };

    push_spec("token_embd.weight".to_owned(), vocab_tp, h, 1);
    if !config.tie_word_embeddings {
        push_spec("output.weight".to_owned(), vocab_tp, h, 1);
    }
    push_spec("output_norm.weight".to_owned(), 1, h, 1);

    if config.arch == ModelArch::Qwen4 {
        let q4 = &config.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let hc_lr = q4.hc_low_rank.max(256);
        let ssm_k_dim = q4.ssm_k_heads * q4.ssm_d_k;
        let ssm_v_dim = q4.ssm_v_heads * q4.ssm_d_v;
        push_spec("output_hc_down.weight".to_owned(), hc_lr, hc * h, 1);
        push_spec("output_hc_up.weight".to_owned(), h, hc_lr, 1);
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(
                format!("blk.{l}.hc_attn_down_inject.weight"),
                hc_lr + hc,
                hc * h,
                1,
            );
            push_spec(format!("blk.{l}.hc_attn_up.weight"), hc * h, hc_lr, 1);
            push_spec(
                format!("blk.{l}.hc_ffn_down_inject.weight"),
                hc_lr + hc,
                hc * h,
                1,
            );
            push_spec(format!("blk.{l}.hc_ffn_up.weight"), hc * h, hc_lr, 1);
            if q4.is_recurrent_layer(l) {
                push_spec(
                    format!("blk.{l}.attn_qkv.weight"),
                    (ssm_k_dim * 2 + ssm_v_dim) / tp,
                    h,
                    1,
                );
                push_spec(format!("blk.{l}.attn_gate.weight"), ssm_v_dim / tp, h, 1);
                push_spec(
                    format!("blk.{l}.ssm_beta_alpha.weight"),
                    (2 * q4.ssm_v_heads / tp).max(1),
                    h,
                    1,
                );
                push_spec(format!("blk.{l}.ssm_out.weight"), h, ssm_v_dim / tp, 1);
            } else {
                push_spec(format!("blk.{l}.attn_q.weight"), q_dim * 2 / tp, h, 1);
                push_spec(format!("blk.{l}.attn_k.weight"), kv_dim / tp, h, 1);
                push_spec(format!("blk.{l}.attn_v.weight"), kv_dim / tp, h, 1);
                push_spec(format!("blk.{l}.attn_output.weight"), h, q_dim / tp, 1);
                if q4.qsa_indexer_dim > 0 && q4.qsa_indexer_heads > 0 {
                    push_spec(
                        format!("blk.{l}.indexer.q_proj.weight"),
                        q4.qsa_indexer_heads * q4.qsa_indexer_dim,
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.indexer.k_proj.weight"),
                        q4.qsa_indexer_dim,
                        h,
                        1,
                    );
                }
            }
            if q4.ple_layers.contains(&l) {
                let ple_d = (q4.ple_n_heads * config.head_dim).max(h);
                push_spec(format!("blk.{l}.ple_key.weight"), hc * h, ple_d, 1);
                push_spec(format!("blk.{l}.ple_value.weight"), h, ple_d, 1);
            }
            if config.n_experts > 0 {
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            }
            let sh = (config.frontier.shared_intermediate_size / tp).max(1);
            if config.frontier.shared_intermediate_size > 0 {
                push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
            }
        }
    } else if config.arch == ModelArch::Ernie55 {
        let e55 = &config.frontier.ernie55;
        let hc = e55.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = e55.mla_qk_head_dim.saturating_sub(rot_dim);
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (e55.o_groups / tp).max(1);
        let hpg = (config.n_heads / e55.o_groups.max(1)).max(1);
        push_spec("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.hc_attn_fn.weight"), hc_mix, hc * h, 1);
            push_spec(format!("blk.{l}.hc_ffn_fn.weight"), hc_mix, hc * h, 1);
            push_spec(format!("blk.{l}.attn_q_a.weight"), e55.q_lora_rank, h, 1);
            push_spec(format!("blk.{l}.attn_sinks.weight"), 1, nh_tp, 1);
            push_spec(
                format!("blk.{l}.attn_vha.weight"),
                1,
                config.n_heads * nh_tp,
                1,
            );
            let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
            if ratio != 0 {
                push_spec(
                    format!("blk.{l}.attn_q_b.weight"),
                    nh_tp * e55.hca_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    o_grp_tp * e55.o_lora_rank,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.attn_kv.weight"), e55.hca_head_dim, h, 1);
                push_spec(
                    format!("blk.{l}.attn_output_a.weight"),
                    e55.o_lora_rank,
                    hpg * e55.hca_head_dim,
                    o_grp_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_output_b.weight"),
                    h,
                    o_grp_tp * e55.o_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_kv.weight"),
                    e55.hca_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_gate.weight"),
                    e55.hca_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_ape.weight"),
                    1,
                    ratio * e55.hca_head_dim,
                    1,
                );
            } else {
                push_spec(
                    format!("blk.{l}.attn_q_b.weight"),
                    nh_tp * e55.mla_qk_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    nh_tp * e55.mla_v_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_kv_a_mqa.weight"),
                    e55.kv_lora_rank + rot_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_b.weight"),
                    e55.kv_lora_rank,
                    qk_nope,
                    nh_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_v_b.weight"),
                    e55.mla_v_head_dim,
                    e55.kv_lora_rank,
                    nh_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_output.weight"),
                    h,
                    nh_tp * e55.mla_v_head_dim,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_k.weight"),
                    e55.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_q_b.weight"),
                    e55.indexer_n_heads * e55.indexer_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.proj.weight"),
                    e55.indexer_n_heads,
                    h,
                    1,
                );
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    2 * config.n_experts,
                    h,
                    1,
                );
                let lat = e55.expert_latent_size.max(1);
                push_spec(format!("blk.{l}.ffn_routed_down.weight"), lat, h, 1);
                push_spec(format!("blk.{l}.ffn_routed_up.weight"), h, lat, 1);
                let sh = config.frontier.shared_intermediate_size;
                if sh > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    lat,
                    ex_inter,
                    config.n_experts,
                );
            }
        }
    } else if config.arch == ModelArch::NemoChonk {
        let nc = &config.frontier.nemochonk;
        let hc = nc.hc_mult.max(1);
        let nh_tp = (config.n_heads / tp).max(1);
        let nh_ssm_tp = (nc.ssm_n_heads / tp).max(1);
        push_spec("hc_head_read.weight".to_owned(), 1, hc, 1);
        for l in 0..n_layers {
            let pfx = format!("blk.{l}");
            push_spec(format!("{pfx}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("{pfx}.hc_attn_read.weight"), 1, hc, 1);
            push_spec(format!("{pfx}.hc_attn_write.weight"), 1, hc, 1);
            push_spec(format!("{pfx}.hc_attn_mix.weight"), 1, hc * hc, 1);
            let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
            if is_gdp {
                let d_l = nh_ssm_tp * nc.ssm_d_k;
                let v_l = nh_ssm_tp * nc.ssm_d_v;
                let r = nc.ssm_r_steps;
                let ch_l = d_l + r * (d_l + v_l);
                push_spec(format!("{pfx}.attn_q.weight"), d_l, h, 1);
                push_spec(format!("{pfx}.attn_k.weight"), r * d_l, h, 1);
                push_spec(format!("{pfx}.attn_v.weight"), r * v_l, h, 1);
                push_spec(format!("{pfx}.attn_gate.weight"), v_l, h, 1);
                push_spec(format!("{pfx}.attn_output.weight"), h, v_l, 1);
                push_spec(
                    format!("{pfx}.ssm_conv1d.weight"),
                    1,
                    ch_l * nc.ssm_conv_kernel,
                    1,
                );
                push_spec(format!("{pfx}.ssm_alpha.weight"), nh_ssm_tp, h, 1);
                push_spec(format!("{pfx}.ssm_beta.weight"), r * nh_ssm_tp, h, 1);
                push_spec(format!("{pfx}.ssm_a.weight"), 1, nh_ssm_tp, 1);
                push_spec(format!("{pfx}.ssm_dt.bias"), 1, nh_ssm_tp, 1);
                push_spec(format!("{pfx}.ssm_norm.weight"), 1, v_l, 1);
            } else {
                push_spec(
                    format!("{pfx}.attn_q.weight"),
                    nh_tp * config.head_dim,
                    h,
                    1,
                );
                push_spec(format!("{pfx}.attn_k.weight"), config.head_dim, h, 1);
                push_spec(format!("{pfx}.attn_v.weight"), config.head_dim, h, 1);
                push_spec(
                    format!("{pfx}.attn_output.weight"),
                    h,
                    nh_tp * config.head_dim,
                    1,
                );
                push_spec(format!("{pfx}.indexer.q_norm.weight"), 1, h, 1);
                push_spec(format!("{pfx}.indexer.q_norm.bias"), 1, h, 1);
                push_spec(
                    format!("{pfx}.indexer.k_norm.weight"),
                    1,
                    nc.indexer_head_dim,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.k_norm.bias"),
                    1,
                    nc.indexer_head_dim,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.attn_q_b.weight"),
                    nc.indexer_n_heads * nc.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.attn_k.weight"),
                    nc.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.proj.weight"),
                    nc.indexer_n_heads,
                    h,
                    1,
                );
            }
            let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
            let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
            if n_ff > 0 || n_ff_exp > 0 {
                push_spec(format!("{pfx}.ffn_norm.weight"), 1, h, 1);
                push_spec(format!("{pfx}.hc_ffn_read.weight"), 1, hc, 1);
                push_spec(format!("{pfx}.hc_ffn_write.weight"), 1, hc, 1);
                push_spec(format!("{pfx}.hc_ffn_mix.weight"), 1, hc * hc, 1);
                if n_ff_exp == 0 {
                    let inter = (n_ff / tp).max(1);
                    push_spec(format!("{pfx}.ffn_up.weight"), inter, h, 1);
                    push_spec(format!("{pfx}.ffn_down.weight"), h, inter, 1);
                } else {
                    let lat = nc.moe_latent_size;
                    let ex_inter = (n_ff_exp / tp).max(1);
                    push_spec(format!("{pfx}.hc_moe_read.weight"), 1, hc, 1);
                    push_spec(format!("{pfx}.ffn_pre_exp_norm.weight"), 1, h, 1);
                    push_spec(format!("{pfx}.ffn_gate_inp.weight"), config.n_experts, h, 1);
                    push_spec(format!("{pfx}.exp_probs_b.bias"), 1, config.n_experts, 1);
                    push_spec(format!("{pfx}.ffn_latent_down.weight"), lat, h, 1);
                    push_spec(format!("{pfx}.ffn_latent_up.weight"), h, lat, 1);
                    push_spec(format!("{pfx}.ffn_routed_norm.weight"), 1, lat, 1);
                    push_spec(
                        format!("{pfx}.ffn_up_exps.weight"),
                        ex_inter,
                        lat,
                        config.n_experts,
                    );
                    push_spec(
                        format!("{pfx}.ffn_down_exps.weight"),
                        lat,
                        ex_inter,
                        config.n_experts,
                    );
                    push_spec(format!("{pfx}.ffn_up_shexp.weight"), ex_inter, h, 1);
                    push_spec(format!("{pfx}.ffn_down_shexp.weight"), h, ex_inter, 1);
                }
            }
        }
    } else if config.arch == ModelArch::Hy4Flash {
        let hy = &config.frontier.hy4;
        let hc = hy.hc_mult.max(1);
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = hy.key_length_mla.saturating_sub(rot_dim);
        let v_mla = hy.value_length_mla.max(1);
        let abs_dim = hy.kv_lora_rank + rot_dim;
        let idx_h = hy.indexer_heads.max(1);
        let idx_d = hy.indexer_dim.max(1);
        let p_cols = (hy.engram_ngram_size.saturating_sub(1).max(1)
            * hy.engram_heads_per_ngram.max(1))
        .max(1);
        let ple_dim = hy.engram_ple_dim.max(1);
        push_spec("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
        let mut pinned_hy4_specs = Vec::new();
        for l in 0..n_layers {
            let total_nh = hy.head_counts.get(l).copied().unwrap_or(config.n_heads);
            let local_nh = (total_nh / tp).max(1);
            let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.hc_attn_fn.weight"), 2 * hc, hc * h, 1);
            push_spec(format!("blk.{l}.hc_ffn_fn.weight"), 2 * hc, hc * h, 1);
            if hy.engram_layers.contains(&l) {
                push_spec(
                    format!("blk.{l}.engram_kv.weight"),
                    (hc + 1) * h,
                    p_cols * ple_dim,
                    1,
                );
            }
            push_spec(format!("blk.{l}.attn_q_a.weight"), hy.q_lora_rank, h, 1);
            push_spec(
                format!("blk.{l}.attn_q_b.weight"),
                local_nh * hy.key_length_mla,
                hy.q_lora_rank,
                1,
            );
            push_spec(format!("blk.{l}.attn_kv_a_mqa.weight"), abs_dim, h, 1);
            // hy4_batched_head_proj requires Q8_0SoA (or F32); pin attn_k_b / attn_v_b via TokenEmbedding role.
            let kb_name = format!("blk.{l}.attn_k_b.weight");
            pinned_hy4_specs.push(TensorPlanSpec::new(
                kb_name.clone(),
                dubu_core::TensorRole::TokenEmbedding,
                hy.kv_lora_rank,
                qk_nope,
                local_nh,
                boost(&kb_name, qk_nope, local_nh),
            ));
            let vb_name = format!("blk.{l}.attn_v_b.weight");
            pinned_hy4_specs.push(TensorPlanSpec::new(
                vb_name.clone(),
                dubu_core::TensorRole::TokenEmbedding,
                v_mla,
                hy.kv_lora_rank,
                local_nh,
                boost(&vb_name, hy.kv_lora_rank, local_nh),
            ));
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                local_nh * v_mla,
                1,
            );
            push_spec(format!("blk.{l}.attn_gate.weight"), local_nh * v_mla, h, 1);
            if has_idx {
                push_spec(format!("blk.{l}.indexer.attn_k.weight"), idx_d, h, 1);
                push_spec(
                    format!("blk.{l}.indexer_compressor_value.weight"),
                    idx_d,
                    idx_d,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer_compressor_gate.weight"),
                    idx_d,
                    idx_d,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_q_b.weight"),
                    idx_h * idx_d,
                    hy.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.indexer.proj.weight"), idx_h, h, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let lat = if hy.expert_latent_length > 0 {
                    push_spec(
                        format!("blk.{l}.ffn_routed_down.weight"),
                        hy.expert_latent_length,
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.ffn_routed_up.weight"),
                        h,
                        hy.expert_latent_length,
                        1,
                    );
                    hy.expert_latent_length
                } else {
                    h
                };
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    lat,
                    ex_inter,
                    config.n_experts,
                );
                let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                if config.frontier.shared_intermediate_size > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
            }
        }
        tensors.extend(pinned_hy4_specs);
    } else if config.arch == ModelArch::Gemma4 {
        let g4 = &config.frontier.gemma4;
        for l in 0..n_layers {
            let is_swa = config
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let hd_l = if is_swa {
                g4.head_dim_swa.max(1)
            } else {
                g4.head_dim_global.max(1)
            };
            let nkv_l = if is_swa {
                g4.n_kv_heads_swa.max(1)
            } else {
                g4.n_kv_heads_global.max(1)
            };
            let q_dim_l = config.n_heads * hd_l;
            let kv_dim_l = nkv_l * hd_l;
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(
                format!("blk.{l}.attn_q.weight"),
                (q_dim_l / tp).max(1),
                h,
                1,
            );
            push_spec(
                format!("blk.{l}.attn_k.weight"),
                (kv_dim_l / tp).max(1),
                h,
                1,
            );
            if is_swa {
                push_spec(
                    format!("blk.{l}.attn_v.weight"),
                    (kv_dim_l / tp).max(1),
                    h,
                    1,
                );
            }
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                (q_dim_l / tp).max(1),
                1,
            );
            if config.n_experts > 0 {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            } else {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            }
        }
    } else {
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.attn_q.weight"), (q_dim / tp).max(1), h, 1);
            push_spec(format!("blk.{l}.attn_k.weight"), (kv_dim / tp).max(1), h, 1);
            push_spec(format!("blk.{l}.attn_v.weight"), (kv_dim / tp).max(1), h, 1);
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                (q_dim / tp).max(1),
                1,
            );
            if config.arch == ModelArch::MuseGlimmer {
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    (q_dim / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_q_norm.weight"),
                    1,
                    config.head_dim.max(1),
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_norm.weight"),
                    1,
                    config.head_dim.max(1),
                    1,
                );
                push_spec(format!("blk.{l}.attn_post_norm.weight"), 1, h, 1);
                push_spec(format!("blk.{l}.ffn_post_norm.weight"), 1, h, 1);
            }
            if matches!(config.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop) {
                let ink = &config.frontier.inkling2;
                let k_conv = ink.shortconv_kernel.max(2);
                let is_swa = config
                    .frontier
                    .sliding_window_pattern
                    .get(l)
                    .copied()
                    .unwrap_or(false);
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    (q_dim / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_rel.weight"),
                    ((config.n_heads / tp).max(1) * ink.n_rel).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_sink_proj.weight"),
                    (config.n_heads / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_conv.weight"),
                    (kv_dim / tp).max(1),
                    k_conv,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_v_conv.weight"),
                    (kv_dim / tp).max(1),
                    k_conv,
                    1,
                );
                push_spec(format!("blk.{l}.attn_post_conv.weight"), h, k_conv, 1);
                push_spec(format!("blk.{l}.ffn_post_conv.weight"), h, k_conv, 1);
                push_spec(
                    format!("blk.{l}.attn_rel_bias.weight"),
                    ink.rel_extent.max(1),
                    ink.n_rel.max(1),
                    1,
                );
                push_spec(format!("blk.{l}.ffn_res_query.weight"), 1, h, 1);
                if !is_swa {
                    push_spec(
                        format!("blk.{l}.attn_k_conv_proj.weight"),
                        ((config.n_kv_heads / tp).max(1) * k_conv).max(1),
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.attn_v_conv_proj.weight"),
                        ((config.n_kv_heads / tp).max(1) * k_conv).max(1),
                        h,
                        1,
                    );
                }
            }
            if config.frontier.minimax_m3.msa_indexer_dim > 0 {
                let ik_d = config.frontier.minimax_m3.msa_indexer_dim;
                let ik_h = config.frontier.minimax_m3.msa_indexer_heads;
                let iq_rows = if tp > 1 && ik_h.is_multiple_of(tp) {
                    (ik_h / tp) * ik_d
                } else {
                    ik_h * ik_d
                };
                push_spec(format!("blk.{l}.indexer.q_proj.weight"), iq_rows, h, 1);
                push_spec(format!("blk.{l}.indexer.k_proj.weight"), ik_d, h, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let sh = config.frontier.shared_intermediate_size / tp;
                if sh > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            }
        }
    }

    let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
    let mut tp_cfg = config.clone();
    if tp > 1 {
        tp_cfg.n_kv_heads = (tp_cfg.n_kv_heads / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_swa = (tp_cfg.frontier.gemma4.n_kv_heads_swa / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_global =
            (tp_cfg.frontier.gemma4.n_kv_heads_global / tp).max(1);
    }
    let eff_ctx = ctx.max(16);
    let kv_q8_single = if config.arch == ModelArch::Ernie55 {
        let base_kv = tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes());
        let e55 = &config.frontier.ernie55;
        let comp_b: u64 = (0..n_layers)
            .map(|l| {
                let r = e55.compress_ratios.get(l).copied().unwrap_or(128);
                if let Some(q) = eff_ctx.checked_div(r) {
                    (q as u64) * (e55.hca_head_dim as u64) * 4
                } else {
                    (eff_ctx as u64) * (e55.indexer_head_dim as u64) * 4
                }
            })
            .sum();
        base_kv + comp_b
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q8)
            .map_or(0, |c| c.total_bytes())
    };
    let kv_q4h_single = if matches!(
        config.arch,
        ModelArch::Inkling2 | ModelArch::Inkling2Loop | ModelArch::Ernie55
    ) {
        kv_q8_single
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q4)
            .map_or(kv_q8_single, |c| c.total_bytes())
    };

    let batch_mult = batch.max(1) as u64;
    let budget_bytes_per_node = (budget_gb.max(0.5) * 1024.0 * 1024.0 * 1024.0) as u64;
    let topo = dubu_core::MemoryTopology::detect();
    let fast_interleaved_bytes = if topo.is_asymmetrical {
        Some(topo.fast_interleaved_bytes)
    } else {
        None
    };

    let mut plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: None,
        kv_bytes_q8_per_node: kv_q8_single.saturating_mul(batch_mult),
        kv_bytes_q4h_per_node: kv_q4h_single.saturating_mul(batch_mult),
        workload,
        context_len: eff_ctx,
        concurrency: batch.max(1),
        overtraining_d_over_n: d_over_n,
        fast_interleaved_bytes,
        tensors,
    });
    if config.n_experts > 0 && n_layers > n_dense_lead {
        let ex_inter = (config.expert_intermediate_size / tp).max(1);
        let n_exp = config.n_experts;
        let router_probs: Vec<f64> = (0..n_exp)
            .map(|e| {
                let imp_boost = imatrix.map_or(1.0, |im| {
                    im.tensor_sensitivity_boost(
                        &format!("blk.{n_dense_lead}.ffn_gate_exps.weight"),
                        h,
                        n_exp,
                    )
                });
                let prior = 1.0 / ((e + 1) as f64).powf(0.85);
                prior * imp_boost
            })
            .collect();
        let moe_uma_budget = plan.weights_bytes.min(budget_bytes_per_node) / 2;
        let exp_plan = dubu_core::solve_expert_mixed_precision_plan(
            ex_inter,
            h,
            &router_probs,
            moe_uma_budget.max(1),
            DType::DQ4,
            DType::DQ3,
            DType::DQ2,
        );
        let hot_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ4)
            .count();
        let mid_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ3)
            .count();
        let cold_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ2)
            .count();
        plan.advisories.push(format!(
            "MoE mixed-precision plan (4.25/3.25/2.25 bpw across {n_exp} experts): hot(DQ4)={hot_cnt}, warm(DQ3)={mid_cnt}, cold_ssd(DQ2)={cold_cnt}, avg={:.2} bpw, uma_mass={:.1}%",
            exp_plan.average_bpw,
            exp_plan.router_mass_in_uma * 100.0,
        ));
    }
    Ok(plan)
}

fn print_budget_analysis(plan: &BudgetQuantPlan, tp: usize) {
    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "=== Budget-Constrained Quantization Plan (tp={tp}, workload={}, fits={}) ===",
        plan.workload.as_str(),
        plan.fits
    );
    if plan.reserve_bytes == 0 {
        println!(
            "  hard roof / node       : {:.2} GiB (scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    } else {
        println!(
            "  hard roof / node       : {:.2} GiB (reserve {:.2} GiB, scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.reserve_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    }
    println!(
        "  weights total / node   : {:.2} GiB ({:.2} bpw, {:.1}% protected high-prec)",
        plan.weights_bytes as f64 / gib,
        plan.effective_bpw,
        plan.protected_param_fraction * 100.0,
    );
    println!(
        "  KV cache ({:<5})       : {:.2} GiB / node (eviction_preferred={})",
        plan.kv.dtype_name,
        plan.kv.bytes_per_node as f64 / gib,
        plan.kv.eviction_preferred,
    );
    println!("  KV rationale           : {}", plan.kv.rationale);
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        plan.total_bytes as f64 / gib
    );
    if !plan.dtype_param_counts.is_empty() {
        let total_p = plan.total_params.max(1) as f64;
        let summary: Vec<String> = plan
            .dtype_param_counts
            .iter()
            .map(|(dt, p)| format!("{dt}={:.1}%", (*p as f64 / total_p) * 100.0))
            .collect();
        println!("  dtype distribution     : {}", summary.join(", "));
    }
    for adv in &plan.advisories {
        println!("  [advisory] {adv}");
    }
}

#[inline]
fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 7) as f32;
    let val = if exp == 0 {
        man * (-9.0f32).exp2()
    } else {
        (1.0 + man * 0.125) * ((exp - 7) as f32).exp2()
    };
    sign * val
}

#[derive(Clone)]
struct StTensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

struct MappedStShard {
    data: Vec<u8>,
    data_base: usize,
    tensors: HashMap<String, StTensorMeta>,
}

struct SafeTensorsSource {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    open_order: VecDeque<String>,
    shards: HashMap<String, MappedStShard>,
    use_gemma_norm: bool,
}

impl SafeTensorsSource {
    fn open(dir: &Path) -> Result<Self> {
        let idx_raw = std::fs::read(dir.join("model.safetensors.index.json"))?;
        let idx: Value = serde_json::from_slice(&idx_raw)?;
        let wm_obj = idx
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("invalid model.safetensors.index.json")?;
        let mut weight_map = HashMap::with_capacity(wm_obj.len());
        for (k, v) in wm_obj {
            if let Some(s) = v.as_str() {
                weight_map.insert(k.clone(), s.to_owned());
            }
        }
        let cfg_raw = std::fs::read(dir.join("config.json"))?;
        let cfg_val: Value = serde_json::from_slice(&cfg_raw)?;
        let tc = cfg_val.get("text_config").unwrap_or(&cfg_val);
        let mt = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| cfg_val.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        let is_dsv41 = mt == "deepseek_v41"
            || cfg_val
                .get("architectures")
                .and_then(|a| a.as_array())
                .is_some_and(|arr| {
                    arr.iter()
                        .any(|s| s.as_str() == Some("DeepseekV41ForCausalLM"))
                });
        let use_gemma_norm = tc
            .get("use_gemma_norm")
            .and_then(|v| v.as_bool())
            .unwrap_or(!is_dsv41);
        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map,
            open_order: VecDeque::new(),
            shards: HashMap::new(),
            use_gemma_norm,
        })
    }

    fn resolve_key(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&k| self.weight_map.contains_key(k))
            .map(|&s| s.to_owned())
    }

    fn resolve_linear_base(&self, candidates: &[&str]) -> Option<String> {
        candidates
            .iter()
            .find(|&&k| {
                self.weight_map.contains_key(&format!("{k}.weight"))
                    || self.weight_map.contains_key(&format!("{k}.weight_packed"))
            })
            .map(|&s| s.to_owned())
    }

    fn ensure_shard(&mut self, file_name: &str) -> Result<()> {
        if self.shards.contains_key(file_name) {
            return Ok(());
        }
        // Keep at most 1 full shard in RAM so NAS stays well below swap while eliminating
        // random mmap page-fault seeks across spinning disks.
        while !self.open_order.is_empty() {
            if let Some(evict) = self.open_order.pop_front() {
                self.shards.remove(&evict);
            }
        }
        let path = self.dir.join(file_name);
        let mut file = File::open(&path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_len < 8 {
            bail!("truncated safetensors {}", path.display());
        }
        let mut data = Vec::with_capacity(file_len);
        let mut chunk = vec![0u8; 8 * 1024 * 1024];
        loop {
            let n = file.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            data.extend_from_slice(&chunk[..n]);
        }
        if data.len() < 8 {
            bail!("truncated safetensors {}", path.display());
        }
        let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let header: Value = serde_json::from_slice(&data[8..8 + hlen])?;
        let obj = header
            .as_object()
            .context("safetensors header not object")?;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v
                .get("dtype")
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_owned();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|a| a.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let offs = v
                .get("data_offsets")
                .and_then(|a| a.as_array())
                .context("missing data_offsets")?;
            let start = offs[0].as_u64().unwrap_or(0) as usize;
            let end = offs[1].as_u64().unwrap_or(0) as usize;
            tensors.insert(
                k.clone(),
                StTensorMeta {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        self.shards.insert(
            file_name.to_owned(),
            MappedStShard {
                data,
                data_base: 8 + hlen,
                tensors,
            },
        );
        self.open_order.push_back(file_name.to_owned());
        Ok(())
    }

    fn raw_tensor_ref(&mut self, name: &str) -> Result<(StTensorMeta, &[u8])> {
        let shard_name = self
            .weight_map
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name}"))?
            .clone();
        self.ensure_shard(&shard_name)?;
        let shard = self.shards.get(&shard_name).unwrap();
        let meta = shard
            .tensors
            .get(name)
            .with_context(|| format!("tensor {name} missing in {shard_name}"))?
            .clone();
        let bytes = &shard.data[shard.data_base + meta.start..shard.data_base + meta.end];
        Ok((meta, bytes))
    }

    fn raw_tensor(&mut self, name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        Ok((meta, bytes.to_vec()))
    }

    fn load_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (meta, bytes) = self.raw_tensor_ref(name)?;
        let n: usize = meta.shape.iter().product::<usize>().max(1);
        let out: Vec<f32> = match meta.dtype.as_str() {
            "F32" => bytes
                .par_chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => bytes
                .par_chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            "F16" => bytes
                .par_chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect(),
            other => bail!("load_f32 unsupported dtype {other} for {name}"),
        };
        debug_assert_eq!(out.len(), n);
        Ok((meta.shape, out))
    }

    fn load_norm_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (shape, mut vals) = self.load_f32(name)?;
        if self.use_gemma_norm {
            for v in &mut vals {
                *v += 1.0;
            }
        }
        Ok((shape, vals))
    }

    fn tensor_file_region(&self, name: &str) -> Result<(PathBuf, StTensorMeta, u64, u64)> {
        let shard_name = self
            .weight_map
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name}"))?;
        let path = self.dir.join(shard_name);
        let mut file = File::open(&path)?;
        let mut hlen_buf = [0u8; 8];
        file.read_exact(&mut hlen_buf)?;
        let hlen = u64::from_le_bytes(hlen_buf) as usize;
        let mut hdr_bytes = vec![0u8; hlen];
        file.read_exact(&mut hdr_bytes)?;
        let header: Value = serde_json::from_slice(&hdr_bytes)?;
        let obj = header
            .as_object()
            .context("safetensors header not object")?;
        let v = obj
            .get(name)
            .with_context(|| format!("tensor {name} missing in {shard_name}"))?;
        let dtype = v
            .get("dtype")
            .and_then(|s| s.as_str())
            .unwrap_or("")
            .to_owned();
        let shape: Vec<usize> = v
            .get("shape")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect()
            })
            .unwrap_or_default();
        let offs = v
            .get("data_offsets")
            .and_then(|a| a.as_array())
            .context("missing data_offsets")?;
        let start = offs[0].as_u64().unwrap_or(0) as usize;
        let end = offs[1].as_u64().unwrap_or(0) as usize;
        let file_off = 8u64 + hlen as u64 + start as u64;
        let byte_len = (end - start) as u64;
        Ok((
            path,
            StTensorMeta {
                dtype,
                shape,
                start,
                end,
            },
            file_off,
            byte_len,
        ))
    }

    fn load_tensor_direct(&self, name: &str) -> Result<(StTensorMeta, Vec<u8>)> {
        let (path, meta, off, byte_len) = self.tensor_file_region(name)?;
        let mut file = File::open(&path)?;
        file.seek(SeekFrom::Start(off))?;
        let mut buf = vec![0u8; byte_len as usize];
        file.read_exact(&mut buf)?;
        Ok((meta, buf))
    }

    fn load_f32_direct(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (meta, bytes) = self.load_tensor_direct(name)?;
        let vals = decode_float_bytes(&meta.dtype, &bytes, name)?;
        Ok((meta.shape, vals))
    }

    fn load_linear_f32_direct(&self, base: &str) -> Result<(usize, usize, Vec<f32>)> {
        let w_name = format!("{base}.weight");
        let (w_meta, w_bytes) = self.load_tensor_direct(&w_name)?;
        let scale_key = format!("{base}.scale");
        let scale_inv_key = format!("{base}.weight_scale_inv");
        let scale_opt = if self.weight_map.contains_key(&scale_key) {
            Some(self.load_tensor_direct(&scale_key)?)
        } else if self.weight_map.contains_key(&scale_inv_key) {
            Some(self.load_tensor_direct(&scale_inv_key)?)
        } else {
            None
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }

    fn load_linear_f32(&mut self, base_without_weight: &str) -> Result<(usize, usize, Vec<f32>)> {
        let packed_name = format!("{base_without_weight}.weight_packed");
        if self.weight_map.contains_key(&packed_name) {
            let (p_meta, p_bytes) = self.raw_tensor(&packed_name)?;
            let rows = p_meta.shape[0];
            let half_cols = p_meta.shape[1];
            let cols = half_cols * 2;
            let (s_meta, s_bytes) =
                self.raw_tensor(&format!("{base_without_weight}.weight_scale"))?;
            let n_sc = s_meta.shape[1];
            let gscale_name = format!("{base_without_weight}.weight_global_scale");
            let inv_global = if self.weight_map.contains_key(&gscale_name) {
                let (_, gs) = self.load_f32(&gscale_name)?;
                if gs[0] != 0.0 { 1.0 / gs[0] } else { 1.0 }
            } else {
                1.0
            };
            let mut out = vec![0.0f32; rows * cols];
            out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
                let pr = &p_bytes[r * half_cols..(r + 1) * half_cols];
                let sr = &s_bytes[r * n_sc..(r + 1) * n_sc];
                for j in 0..half_cols {
                    let b = pr[j];
                    let s0 = ue4m3_to_f32(sr[(2 * j) / 16] & 0x7F) * inv_global;
                    let s1 = ue4m3_to_f32(sr[(2 * j + 1) / 16] & 0x7F) * inv_global;
                    dst[2 * j] = KVALUES_FP4[(b & 0x0F) as usize] * s0;
                    dst[2 * j + 1] = KVALUES_FP4[(b >> 4) as usize] * s1;
                }
            });
            return Ok((rows, cols, out));
        }

        let w_name = format!("{base_without_weight}.weight");
        let (w_meta, w_bytes) = self.raw_tensor(&w_name)?;
        let scale_key = format!("{base_without_weight}.scale");
        let sinv_name = format!("{base_without_weight}.weight_scale_inv");
        let scale_opt = if self.weight_map.contains_key(&scale_key) {
            Some(self.raw_tensor(&scale_key)?)
        } else if self.weight_map.contains_key(&sinv_name) {
            Some(self.raw_tensor(&sinv_name)?)
        } else {
            None
        };
        dequant_linear_bytes(&w_name, &w_meta, &w_bytes, scale_opt.as_ref())
    }
}

#[inline]
fn e8m0_scale(sb: u8) -> f32 {
    if sb == 255 {
        0.0
    } else if sb == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((sb as u32) << 23)
    }
}

fn decode_float_bytes(dtype: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>> {
    Ok(match dtype {
        "F32" => bytes
            .par_chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        "BF16" => bytes
            .par_chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        "F16" => bytes
            .par_chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect(),
        other => bail!("unsupported float dtype {other} for {name}"),
    })
}

fn dequant_linear_bytes(
    w_name: &str,
    w_meta: &StTensorMeta,
    w_bytes: &[u8],
    scale_opt: Option<&(StTensorMeta, Vec<u8>)>,
) -> Result<(usize, usize, Vec<f32>)> {
    if w_meta.shape.len() != 2 {
        bail!(
            "expected 2D tensor for {w_name}, got shape {:?}",
            w_meta.shape
        );
    }
    if w_meta.dtype == "F8_E4M3"
        && let Some((s_meta, s_bytes)) = scale_opt
    {
        let rows = w_meta.shape[0];
        let cols = w_meta.shape[1];
        let (s_rows, s_cols) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0].max(1), s_meta.shape[1].max(1))
        } else {
            (
                rows.max(1),
                s_meta.shape.first().copied().unwrap_or(1).max(1),
            )
        };
        let r_grp = rows.div_ceil(s_rows).max(1);
        let c_grp = cols.div_ceil(s_cols).max(1);
        let mut out = vec![0.0f32; rows * cols];
        out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
            let wr = &w_bytes[r * cols..(r + 1) * cols];
            let sr = &s_bytes[(r / r_grp) * s_cols..][..s_cols];
            for (c, dv) in dst.iter_mut().enumerate() {
                *dv = fp8_e4m3fn_to_f32(wr[c]) * e8m0_scale(sr[c / c_grp]);
            }
        });
        return Ok((rows, cols, out));
    }

    if (w_meta.dtype == "I8" || w_meta.dtype == "U8")
        && let Some((s_meta, s_bytes)) = scale_opt
    {
        // MXFP4 packed E2M1 nibbles (low = even col, high = odd col) matching convert.py FP4_TABLE.
        const FP4_LUT: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let rows = w_meta.shape[0];
        let half_cols = w_meta.shape[1];
        let cols = half_cols * 2;
        let (s_rows, s_cols) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0].max(1), s_meta.shape[1].max(1))
        } else {
            (rows.max(1), (cols / 32).max(1))
        };
        let r_grp = rows.div_ceil(s_rows).max(1);
        let c_grp = cols.div_ceil(s_cols).max(1);
        let mut out = vec![0.0f32; rows * cols];
        out.par_chunks_mut(cols).enumerate().for_each(|(r, dst)| {
            let pr = &w_bytes[r * half_cols..(r + 1) * half_cols];
            let sr = &s_bytes[(r / r_grp) * s_cols..][..s_cols];
            for j in 0..half_cols {
                let b = pr[j];
                let s0 = e8m0_scale(sr[(2 * j) / c_grp]);
                let s1 = e8m0_scale(sr[(2 * j + 1) / c_grp]);
                dst[2 * j] = FP4_LUT[(b & 0x0F) as usize] * s0;
                dst[2 * j + 1] = FP4_LUT[((b >> 4) & 0x0F) as usize] * s1;
            }
        });
        return Ok((rows, cols, out));
    }

    let rows = w_meta.shape[0];
    let cols = w_meta.shape[1];
    let out = decode_float_bytes(&w_meta.dtype, w_bytes, w_name)?;
    Ok((rows, cols, out))
}

type EncodedPlanes = (usize, Vec<(&'static str, Vec<u8>)>);

fn encode_plane_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    dtype: DType,
    imp: Option<&[f32]>,
) -> Result<EncodedPlanes> {
    Ok(match dtype {
        DType::Q8_0 => {
            if !cols.is_multiple_of(32) {
                bail!("Q8_0 requires cols divisible by 32, got {cols}");
            }
            let row_chunks: Vec<Vec<u8>> = weights
                .par_chunks_exact(cols)
                .map(quantize_q8_0_row)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let flat_size: usize = row_chunks.iter().map(|v| v.len()).sum();
            let mut raw = Vec::with_capacity(flat_size);
            for rc in row_chunks {
                raw.extend_from_slice(&rc);
            }
            let rep = repack_q8_0_multi_bytes(&[(&raw, rows)], cols, false)?;
            (
                rows,
                vec![
                    ("qs", bytemuck::cast_slice(&rep.qs).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ4 => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_uprog24_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_uprog24_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_hi", bytemuck::cast_slice(&rep.plane_hi).to_vec()),
                    ("plane_lo", bytemuck::cast_slice(&rep.plane_lo).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ2 => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_u2_i8_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_u2_i8_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ2_64 => {
            let rep = quantize_u2_i8_64_with_imatrix(weights, rows, cols, imp)?;
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ3 => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_u3_sliced_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_u3_sliced_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("plane_b1", bytemuck::cast_slice(&rep.plane_b1).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ3X => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_uspq3_ldlq_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_uspq3_ldlq_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.dense.padded_rows,
                vec![
                    (
                        "plane_b2",
                        bytemuck::cast_slice(&rep.dense.plane_b2).to_vec(),
                    ),
                    (
                        "plane_b1",
                        bytemuck::cast_slice(&rep.dense.plane_b1).to_vec(),
                    ),
                    ("scales", bytemuck::cast_slice(&rep.dense.scales).to_vec()),
                    ("outliers", bytemuck::cast_slice(&rep.outliers).to_vec()),
                ],
            )
        }
        DType::DQ4R => {
            let rep = quantize_ures24_with_imatrix(weights, rows, cols, imp)?;
            (
                rep.padded_rows,
                vec![
                    ("plane_base", bytemuck::cast_slice(&rep.plane_base).to_vec()),
                    (
                        "scales_base",
                        bytemuck::cast_slice(&rep.scales_base).to_vec(),
                    ),
                    ("plane_res", bytemuck::cast_slice(&rep.plane_res).to_vec()),
                    ("scales_res", bytemuck::cast_slice(&rep.scales_res).to_vec()),
                ],
            )
        }
        DType::DQ5 => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_uprog45_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_uprog45_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b4", bytemuck::cast_slice(&rep.plane_b4).to_vec()),
                    ("plane_b1", bytemuck::cast_slice(&rep.plane_b1).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ6 => {
            let rep = if use_block_ldlq_or_e2e_qp(cols) {
                quantize_uprog46_block32_diag_ldlq(weights, rows, cols, imp, true)?
            } else {
                quantize_uprog46_with_imatrix(weights, rows, cols, imp)?
            };
            (
                rep.padded_rows,
                vec![
                    ("plane_b4", bytemuck::cast_slice(&rep.plane_b4).to_vec()),
                    ("plane_b2", bytemuck::cast_slice(&rep.plane_b2).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::DQ8 => {
            let rep = quantize_u8_h_with_imatrix(weights, rows, cols, imp)?;
            (
                rep.padded_rows,
                vec![
                    ("qs", bytemuck::cast_slice(&rep.qs).to_vec()),
                    ("scales", bytemuck::cast_slice(&rep.scales).to_vec()),
                ],
            )
        }
        DType::BF16 => {
            let mut bytes = Vec::with_capacity(weights.len() * 2);
            for &v in weights {
                bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            (rows, vec![("data", bytes)])
        }
        DType::F16 => {
            let mut bytes = Vec::with_capacity(weights.len() * 2);
            for &v in weights {
                bytes.extend_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
            (rows, vec![("data", bytes)])
        }
        DType::F32 => (rows, vec![("data", bytemuck::cast_slice(weights).to_vec())]),
        other => bail!("encode_plane_matrix does not support target dtype {other:?}"),
    })
}

fn slice_cols(
    weights: &[f32],
    rows: usize,
    total_cols: usize,
    c0: usize,
    c_len: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * c_len];
    out.par_chunks_mut(c_len).enumerate().for_each(|(r, dst)| {
        let src = &weights[r * total_cols + c0..r * total_cols + c0 + c_len];
        dst.copy_from_slice(src);
    });
    out
}

fn safe_2d_dtype(dt: DType, rows: usize, cols: usize) -> DType {
    match dt {
        DType::DQ4
        | DType::DQ2
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8 => {
            if rows >= 4 && cols.is_multiple_of(32) {
                dt
            } else {
                DType::BF16
            }
        }
        DType::DQ2_64 => {
            if rows >= 4 && cols.is_multiple_of(64) {
                dt
            } else if rows >= 4 && cols.is_multiple_of(32) {
                DType::DQ2
            } else {
                DType::BF16
            }
        }
        DType::Q8_0 => {
            if cols.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::BF16
            }
        }
        other => other,
    }
}

fn repack_q8_0_rows(
    src_dt: DType,
    src_chunk: &[u8],
    src_row_bytes: usize,
    n_r: usize,
    cols: usize,
    col_start: usize,
    shard_cols: usize,
) -> Result<dubu_core::repack::RepackedQ8_0Bytes> {
    if src_dt == DType::Q8_0 && col_start == 0 && shard_cols == cols {
        return Ok(repack_q8_0_multi_bytes(&[(src_chunk, n_r)], cols, false)?);
    }
    if src_dt == DType::Q8_0 && col_start.is_multiple_of(32) && shard_cols.is_multiple_of(32) {
        let blk_off = (col_start / 32) * 34;
        let blk_len = (shard_cols / 32) * 34;
        let mut flat = Vec::with_capacity(n_r * blk_len);
        for r in 0..n_r {
            let row_off = r * src_row_bytes + blk_off;
            flat.extend_from_slice(&src_chunk[row_off..row_off + blk_len]);
        }
        return Ok(repack_q8_0_multi_bytes(&[(&flat, n_r)], shard_cols, false)?);
    }
    let row_chunks: Vec<Vec<u8>> = (0..n_r)
        .into_par_iter()
        .map(|r| -> Result<Vec<u8>> {
            let mut f32_row = vec![0.0f32; cols];
            dequantize_row(
                src_dt,
                &src_chunk[r * src_row_bytes..(r + 1) * src_row_bytes],
                &mut f32_row,
            )?;
            Ok(quantize_q8_0_row(
                &f32_row[col_start..col_start + shard_cols],
            )?)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut flat = Vec::with_capacity(row_chunks.iter().map(|v| v.len()).sum());
    for rc in row_chunks {
        flat.extend_from_slice(&rc);
    }
    Ok(repack_q8_0_multi_bytes(&[(&flat, n_r)], shard_cols, false)?)
}

fn write_streaming_host_2d(
    writers: &mut [DubuShardWriter],
    gguf: &GgufFile,
    name: &str,
    rows: usize,
    cols: usize,
    target_dt: DType,
    shard_axis: Option<u8>,
) -> Result<()> {
    let info = gguf.tensor_info(name)?;
    let src_dt = info.ggml_type.to_dtype()?;
    let raw = gguf.tensor_bytes(name)?;
    let src_row_bytes = src_dt.row_bytes(cols)?;
    let tp = writers.len();
    let (eff_rows, eff_cols) = match shard_axis {
        None => (rows, cols),
        Some(0) if tp > 1 => {
            if !rows.is_multiple_of(tp) {
                bail!("tensor {name} rows {rows} not divisible by TP={tp}");
            }
            (rows / tp, cols)
        }
        Some(1) if tp > 1 => {
            if !cols.is_multiple_of(tp) {
                bail!("tensor {name} cols {cols} not divisible by TP={tp}");
            }
            (rows, cols / tp)
        }
        Some(0 | 1) => (rows, cols),
        Some(other) => bail!("unsupported shard_axis {other} for {name}"),
    };
    let eff_dt = safe_2d_dtype(target_dt, eff_rows, eff_cols);

    if eff_dt == DType::BF16 && src_dt == DType::BF16 {
        if tp > 1 && shard_axis == Some(0) {
            let sr = rows / tp;
            let rb = sr * cols * 2;
            for (rank, w) in writers.iter_mut().enumerate() {
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![sr, cols],
                    sr,
                    Some(0),
                    &[("data", &raw[rank * rb..(rank + 1) * rb])],
                )?;
            }
        } else if tp > 1 && shard_axis == Some(1) {
            let sc = cols / tp;
            let src_rb = cols * 2;
            let dst_rb = sc * 2;
            for (rank, w) in writers.iter_mut().enumerate() {
                let c0_b = rank * dst_rb;
                let mut rank_raw = Vec::<u8>::with_capacity(rows * dst_rb);
                for r in 0..rows {
                    let row_off = r * src_rb + c0_b;
                    rank_raw.extend_from_slice(&raw[row_off..row_off + dst_rb]);
                }
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![rows, sc],
                    rows,
                    Some(1),
                    &[("data", &rank_raw)],
                )?;
            }
        } else {
            for w in writers {
                w.add_tensor(
                    name,
                    DType::BF16,
                    vec![rows, cols],
                    rows,
                    None,
                    &[("data", raw)],
                )?;
            }
        }
        return Ok(());
    }

    if eff_dt == DType::Q8_0 {
        let chunk_rows = 4096usize;
        if tp > 1 && shard_axis == Some(0) {
            let sr = rows / tp;
            let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(cols, false);
            for (rank, w) in writers.iter_mut().enumerate() {
                let rank_r0 = rank * sr;
                let mut rank_qs = Vec::<u8>::with_capacity(sr * qs_u32 * 4);
                let mut rank_sc = Vec::<u8>::with_capacity(sr * sc_u32 * 4);
                for off in (0..sr).step_by(chunk_rows) {
                    let n_r = (sr - off).min(chunk_rows);
                    let g_r0 = rank_r0 + off;
                    let src_chunk = &raw[g_r0 * src_row_bytes..(g_r0 + n_r) * src_row_bytes];
                    let rep =
                        repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, 0, cols)?;
                    rank_qs.extend_from_slice(&rep.qs);
                    rank_sc.extend_from_slice(&rep.scales);
                }
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![sr, cols],
                    sr,
                    Some(0),
                    &[("qs", &rank_qs), ("scales", &rank_sc)],
                )?;
            }
        } else if tp > 1 && shard_axis == Some(1) {
            let sc = cols / tp;
            let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(sc, false);
            for (rank, w) in writers.iter_mut().enumerate() {
                let c0 = rank * sc;
                let mut rank_qs = Vec::<u8>::with_capacity(rows * qs_u32 * 4);
                let mut rank_sc = Vec::<u8>::with_capacity(rows * sc_u32 * 4);
                for r0 in (0..rows).step_by(chunk_rows) {
                    let n_r = (rows - r0).min(chunk_rows);
                    let src_chunk = &raw[r0 * src_row_bytes..(r0 + n_r) * src_row_bytes];
                    let rep =
                        repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, c0, sc)?;
                    rank_qs.extend_from_slice(&rep.qs);
                    rank_sc.extend_from_slice(&rep.scales);
                }
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![rows, sc],
                    rows,
                    Some(1),
                    &[("qs", &rank_qs), ("scales", &rank_sc)],
                )?;
            }
        } else {
            let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(cols, false);
            let mut all_qs = Vec::<u8>::with_capacity(rows * qs_u32 * 4);
            let mut all_sc = Vec::<u8>::with_capacity(rows * sc_u32 * 4);
            for r0 in (0..rows).step_by(chunk_rows) {
                let n_r = (rows - r0).min(chunk_rows);
                let src_chunk = &raw[r0 * src_row_bytes..(r0 + n_r) * src_row_bytes];
                let rep = repack_q8_0_rows(src_dt, src_chunk, src_row_bytes, n_r, cols, 0, cols)?;
                all_qs.extend_from_slice(&rep.qs);
                all_sc.extend_from_slice(&rep.scales);
            }
            for w in writers {
                w.add_tensor(
                    name,
                    DType::Q8_0,
                    vec![rows, cols],
                    rows,
                    None,
                    &[("qs", &all_qs), ("scales", &all_sc)],
                )?;
            }
        }
        return Ok(());
    }

    let (r, c, mat) = load_gguf_2d_f32(gguf, name)?;
    write_sharded_2d(writers, name, r, c, &mat, eff_dt, shard_axis, None)
}

fn write_2d_tensor_entry(
    w: &mut DubuShardWriter,
    name: &str,
    eff_dt: DType,
    shape: Vec<usize>,
    padded: usize,
    shard_axis: Option<u8>,
    refs: &[(&str, &[u8])],
) -> Result<()> {
    let ssd_tierable =
        matches!(
            eff_dt,
            DType::DQ2 | DType::DQ2_64 | DType::DQ3 | DType::DQ3X | DType::DQ4R
        ) && (name.contains("ffn_") || name.contains("engram") || name.contains("per_layer_"));
    if ssd_tierable {
        w.add_tensor_aligned(
            name,
            eff_dt,
            shape,
            padded,
            shard_axis,
            SHARD_SSD_ALIGN,
            StorageTier::SsdColdTail,
            refs,
        )?;
    } else {
        w.add_tensor(name, eff_dt, shape, padded, shard_axis, refs)?;
    }
    Ok(())
}

/// Emit 4 KiB-aligned coalesced `(gate+up+down)` cold-tail MoE clusters for [`StorageTier::SsdColdTail`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn write_coalesced_cold_expert_clusters(
    writer: &mut DubuShardWriter,
    layer_idx: usize,
    clusters: &[(usize, DType, usize, usize, Vec<u8>)],
) -> Result<usize> {
    let mut written = 0usize;
    for (exp_id, dt, rows, cols, cluster_bytes) in clusters {
        writer.add_coalesced_expert_cluster(
            format!("blk.{layer_idx}.ffn_exps.{exp_id}"),
            *dt,
            vec![1, *rows, *cols],
            *rows,
            Some(0),
            StorageTier::SsdColdTail,
            cluster_bytes,
        )?;
        written += 1;
    }
    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn write_sharded_2d(
    writers: &mut [DubuShardWriter],
    name: &str,
    rows: usize,
    cols: usize,
    weights: &[f32],
    dtype: DType,
    shard_axis: Option<u8>,
    imatrix: Option<&ImatrixTable>,
) -> Result<()> {
    let tp = writers.len();
    for (rank, w) in writers.iter_mut().enumerate() {
        match shard_axis {
            None => {
                let eff_dt = safe_2d_dtype(dtype, rows, cols);
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let (padded, planes) =
                    encode_plane_matrix(weights, rows, cols, eff_dt, imp.as_deref())?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(w, name, eff_dt, vec![rows, cols], padded, None, &refs)?;
            }
            Some(0) => {
                let shard_rows = rows / tp;
                let eff_dt = safe_2d_dtype(dtype, shard_rows, cols);
                let r0 = rank * shard_rows;
                let sub = &weights[r0 * cols..(r0 + shard_rows) * cols];
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let (padded, planes) =
                    encode_plane_matrix(sub, shard_rows, cols, eff_dt, imp.as_deref())?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(
                    w,
                    name,
                    eff_dt,
                    vec![shard_rows, cols],
                    padded,
                    Some(0),
                    &refs,
                )?;
            }
            Some(1) => {
                let shard_cols = cols / tp;
                let eff_dt = safe_2d_dtype(dtype, rows, shard_cols);
                let c0 = rank * shard_cols;
                let sub = slice_cols(weights, rows, cols, c0, shard_cols);
                let imp =
                    imatrix.and_then(|t| t.shard_importance(name, cols, c0, shard_cols, None));
                let (padded, planes) =
                    encode_plane_matrix(&sub, rows, shard_cols, eff_dt, imp.as_deref())?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                write_2d_tensor_entry(
                    w,
                    name,
                    eff_dt,
                    vec![rows, shard_cols],
                    padded,
                    Some(1),
                    &refs,
                )?;
            }
            Some(other) => bail!("unsupported shard_axis {other}"),
        }
    }
    Ok(())
}

fn write_replicated_1d(writers: &mut [DubuShardWriter], name: &str, vals: &[f32]) -> Result<()> {
    let bytes = bytemuck::cast_slice::<f32, u8>(vals);
    for w in writers {
        w.add_tensor(
            name,
            DType::F32,
            vec![vals.len()],
            vals.len(),
            None,
            &[("data", bytes)],
        )?;
    }
    Ok(())
}

fn quantize_hf_model(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    writers: &mut [DubuShardWriter],
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    {
        let emb_key = st
            .resolve_linear_base(&["language_model.model.embed_tokens", "model.embed_tokens"])
            .context("missing embed_tokens")?;
        let (r, c, w) = st.load_linear_f32(&emb_key)?;
        write_sharded_2d(
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            Some(0),
            imatrix,
        )?;
    }

    if !config.tie_word_embeddings {
        let out_key = st
            .resolve_linear_base(&["language_model.lm_head", "lm_head"])
            .context("missing lm_head")?;
        let (r, c, w) = st.load_linear_f32(&out_key)?;
        write_sharded_2d(
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            Some(0),
            imatrix,
        )?;
    }

    let onorm_key = st
        .resolve_key(&["language_model.model.norm.weight", "model.norm.weight"])
        .context("missing final norm.weight")?;
    let (_, onorm) = st.load_norm_f32(&onorm_key)?;
    write_replicated_1d(writers, "output_norm.weight", &onorm)?;

    let prefix = if st
        .weight_map
        .keys()
        .any(|k| k.starts_with("language_model.model."))
    {
        "language_model.model"
    } else {
        "model"
    };

    for l in 0..config.n_layers {
        println!("quantizing layer {}/{}...", l + 1, config.n_layers);
        let lp = format!("{prefix}.layers.{l}");
        let (_, an) = st.load_norm_f32(&format!("{lp}.input_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an)?;
        let (_, fnm) = st.load_norm_f32(&format!("{lp}.post_attention_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm)?;

        for (st_s, gg_s, axis) in [
            ("self_attn.q_proj", "attn_q", Some(0u8)),
            ("self_attn.k_proj", "attn_k", Some(0u8)),
            ("self_attn.v_proj", "attn_v", Some(0u8)),
            ("self_attn.o_proj", "attn_output", Some(1u8)),
        ] {
            let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
            let gname = format!("blk.{l}.{gg_s}.weight");
            write_sharded_2d(
                writers,
                &gname,
                rows,
                cols,
                &mat,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                axis,
                imatrix,
            )?;
        }
        if config.has_qk_norm {
            let (_, qn) = st.load_norm_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn)?;
            let (_, kn) = st.load_norm_f32(&format!("{lp}.self_attn.k_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn)?;
        }

        if config.frontier.minimax_m3.msa_indexer_dim > 0 {
            for (st_s, gg_s) in [
                ("self_attn.index_q_proj", "indexer.q_proj"),
                ("self_attn.index_k_proj", "indexer.k_proj"),
            ] {
                let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                let shard_axis = if st_s == "self_attn.index_q_proj"
                    && tp > 1
                    && config
                        .frontier
                        .minimax_m3
                        .msa_indexer_heads
                        .is_multiple_of(tp)
                {
                    Some(0u8)
                } else {
                    None
                };
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    shard_axis,
                    imatrix,
                )?;
            }
            for (st_s, gg_s) in [
                ("self_attn.index_q_norm.weight", "indexer.q_norm.weight"),
                ("self_attn.index_k_norm.weight", "indexer.k_norm.weight"),
            ] {
                if st.weight_map.contains_key(&format!("{lp}.{st_s}")) {
                    let (_, v) = st.load_norm_f32(&format!("{lp}.{st_s}"))?;
                    write_replicated_1d(writers, &format!("blk.{l}.{gg_s}"), &v)?;
                }
            }
        }

        if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
            for (st_s, gg_s, axis) in [
                ("mlp.gate_proj", "ffn_gate", Some(0u8)),
                ("mlp.up_proj", "ffn_up", Some(0u8)),
                ("mlp.down_proj", "ffn_down", Some(1u8)),
            ] {
                let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                )?;
            }
        } else {
            let (rr, rc, gate_w) = st.load_linear_f32(&format!("{lp}.block_sparse_moe.gate"))?;
            write_sharded_2d(
                writers,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                rr,
                rc,
                &gate_w,
                DType::F32,
                None,
                None,
            )?;
            let bias_key = format!("{lp}.block_sparse_moe.e_score_correction_bias");
            if st.weight_map.contains_key(&bias_key) {
                let (_, bv) = st.load_f32(&bias_key)?;
                write_replicated_1d(writers, &format!("blk.{l}.exp_probs_b.bias"), &bv)?;
            }
            for (st_s, gg_s, axis) in [
                (
                    "block_sparse_moe.shared_experts.gate_proj",
                    "ffn_gate_shexp",
                    Some(0u8),
                ),
                (
                    "block_sparse_moe.shared_experts.up_proj",
                    "ffn_up_shexp",
                    Some(0u8),
                ),
                (
                    "block_sparse_moe.shared_experts.down_proj",
                    "ffn_down_shexp",
                    Some(1u8),
                ),
            ] {
                let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                )?;
            }

            // Stream and stack routed experts [n_experts] directly into quantized plane buffers per rank.
            for (st_w, gg_e, axis) in [
                ("w1", "ffn_gate_exps.weight", 0u8),
                ("w3", "ffn_up_exps.weight", 0u8),
                ("w2", "ffn_down_exps.weight", 1u8),
            ] {
                let gname = format!("blk.{l}.{gg_e}");
                let dt = recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead);
                let mut rank_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut rank_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut rank_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut plane_names: Vec<&'static str> = Vec::new();
                let mut out_rows = 0usize;
                let mut out_cols = 0usize;
                let mut exp_padded_rows = 0usize;

                for e in 0..config.n_experts {
                    let base = format!("{lp}.block_sparse_moe.experts.{e}.{st_w}");
                    let (erows, ecols, mat) = st.load_linear_f32(&base)?;
                    for rank in 0..tp {
                        let (sr, sc, sub, imp) = if axis == 0 {
                            let s = erows / tp;
                            let r0 = rank * s;
                            let imp =
                                imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
                            (s, ecols, mat[r0 * ecols..(r0 + s) * ecols].to_vec(), imp)
                        } else {
                            let s = ecols / tp;
                            let c0 = rank * s;
                            let imp = imatrix
                                .and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                            (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp)
                        };
                        let (padded, planes) =
                            encode_plane_matrix(&sub, sr, sc, dt, imp.as_deref())?;
                        if rank == 0 && e == 0 {
                            out_rows = sr;
                            out_cols = sc;
                            exp_padded_rows = padded;
                            plane_names = planes.iter().map(|(n, _)| *n).collect();
                        }
                        if !planes.is_empty() {
                            rank_p0[rank].extend_from_slice(&planes[0].1);
                        }
                        if planes.len() > 1 {
                            rank_p1[rank].extend_from_slice(&planes[1].1);
                        }
                        if planes.len() > 2 {
                            rank_p2[rank].extend_from_slice(&planes[2].1);
                        }
                    }
                }
                for rank in 0..tp {
                    let mut p_refs: Vec<(&str, &[u8])> = Vec::new();
                    if !plane_names.is_empty() {
                        p_refs.push((plane_names[0], &rank_p0[rank]));
                    }
                    if plane_names.len() > 1 {
                        p_refs.push((plane_names[1], &rank_p1[rank]));
                    }
                    if plane_names.len() > 2 {
                        p_refs.push((plane_names[2], &rank_p2[rank]));
                    }
                    writers[rank].add_tensor(
                        &gname,
                        dt,
                        vec![config.n_experts, out_rows, out_cols],
                        exp_padded_rows,
                        Some(axis),
                        &p_refs,
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn quantize_hf_deepseek41(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    writers: &mut [DubuShardWriter],
    output_dir: &Path,
    metadata_json: &Value,
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let ds = &config.frontier.deepseek41;

    // Replicated token embedding and LM head (`gpu_forward_deepseek41_dist` uses full vocab).
    {
        let emb_base = st
            .resolve_linear_base(&[
                "embed",
                "model.embed_tokens",
                "language_model.model.embed_tokens",
            ])
            .context("missing DeepSeekV41 embed")?;
        let (r, c, w) = st.load_linear_f32(&emb_base)?;
        write_sharded_2d(
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            None,
            imatrix,
        )?;
    }

    if !config.tie_word_embeddings {
        let head_base = st
            .resolve_linear_base(&["head", "lm_head", "language_model.lm_head"])
            .context("missing DeepSeekV41 head")?;
        let (r, c, w) = st.load_linear_f32(&head_base)?;
        write_sharded_2d(
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            None,
            imatrix,
        )?;
    }

    let onorm_key = st
        .resolve_key(&[
            "norm.weight",
            "model.norm.weight",
            "language_model.model.norm.weight",
        ])
        .context("missing DeepSeekV41 final norm.weight")?;
    let (_, onorm) = st.load_norm_f32(&onorm_key)?;
    write_replicated_1d(writers, "output_norm.weight", &onorm)?;

    let lpfx = if st.weight_map.keys().any(|k| k.starts_with("layers.")) {
        "layers"
    } else if st
        .weight_map
        .keys()
        .any(|k| k.starts_with("language_model.model.layers."))
    {
        "language_model.model.layers"
    } else {
        "model.layers"
    };

    let mut engram_writer: Option<DubuShardWriter> = None;

    for l in 0..n_layers {
        println!("quantizing DeepSeekV41 layer {}/{}...", l + 1, n_layers);
        let _ = std::io::stdout().flush();
        let lp = format!("{lpfx}.{l}");
        let bp = format!("blk.{l}");

        let (_, an) = st.load_norm_f32(&format!("{lp}.attn_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_norm.weight"), &an)?;
        let (_, fnm) = st.load_norm_f32(&format!("{lp}.ffn_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.ffn_norm.weight"), &fnm)?;

        let sink_key = format!("{lp}.attn.attn_sink");
        if st.weight_map.contains_key(&sink_key) {
            let (_, sinks) = st.load_f32(&sink_key)?;
            let local_nh = sinks.len() / tp;
            for (rank, w) in writers.iter_mut().enumerate() {
                let sub = &sinks[rank * local_nh..(rank + 1) * local_nh];
                w.add_tensor(
                    format!("{bp}.attn_sinks.weight"),
                    DType::F32,
                    vec![local_nh],
                    local_nh,
                    if tp > 1 { Some(0) } else { None },
                    &[("data", bytemuck::cast_slice(sub))],
                )?;
            }
        }

        let (_, qn) = st.load_norm_f32(&format!("{lp}.attn.q_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_q_a_norm.weight"), &qn)?;
        let (_, kvn) = st.load_norm_f32(&format!("{lp}.attn.kv_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_kv_norm.weight"), &kvn)?;

        for (st_s, gg_s, axis) in [
            ("attn.wq_a", "attn_q_a", None),
            (
                "attn.wq_b",
                "attn_q_b",
                if tp > 1 { Some(0u8) } else { None },
            ),
            ("attn.wkv", "attn_kv", None),
            (
                "attn.wo_b",
                "attn_out_b",
                if tp > 1 { Some(1u8) } else { None },
            ),
        ] {
            let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
            let gname = format!("{bp}.{gg_s}.weight");
            write_sharded_2d(
                writers,
                &gname,
                rows,
                cols,
                &mat,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                axis,
                imatrix,
            )?;
        }

        // Split wo_a [o_groups * o_group_rank, g_in] into local_o_groups per rank.
        {
            let (woa_r, woa_c, woa_mat) = st.load_linear_f32(&format!("{lp}.attn.wo_a"))?;
            let o_groups = ds.o_groups.max(1);
            let o_group_rank = ds.o_group_rank;
            if woa_r != o_groups * o_group_rank {
                bail!(
                    "layer {l} wo_a rows {woa_r} != o_groups ({o_groups}) * o_group_rank ({o_group_rank})"
                );
            }
            if !o_groups.is_multiple_of(tp) {
                bail!("o_groups ({o_groups}) not divisible by tp ({tp})");
            }
            let local_ng = o_groups / tp;
            for (rank, w) in writers.iter_mut().enumerate() {
                for g in 0..local_ng {
                    let abs_g = rank * local_ng + g;
                    let r0 = abs_g * o_group_rank;
                    let sub = &woa_mat[r0 * woa_c..(r0 + o_group_rank) * woa_c];
                    let gname = format!("{bp}.attn_out_a.{g}.weight");
                    let dt = safe_2d_dtype(
                        recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                        o_group_rank,
                        woa_c,
                    );
                    let (padded, planes) = encode_plane_matrix(sub, o_group_rank, woa_c, dt, None)?;
                    let refs: Vec<(&str, &[u8])> =
                        planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                    w.add_tensor(
                        &gname,
                        dt,
                        vec![o_group_rank, woa_c],
                        padded,
                        if tp > 1 { Some(0) } else { None },
                        &refs,
                    )?;
                }
            }
        }

        // Optional CSA2 compressor + lightning indexer tensors
        for (st_s, gg_s) in [
            ("attn.compressor.wkv", "attn_comp_wkv"),
            ("attn.compressor.wgate", "attn_comp_wgate"),
            ("attn.indexer.wk", "indexer_attn_k"),
            ("attn.indexer.wq_b", "indexer_attn_q_b"),
            ("attn.indexer.weights_proj", "indexer_proj"),
        ] {
            let base = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&format!("{base}.weight")) {
                let (rows, cols, mat) = st.load_linear_f32(&base)?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    None,
                    imatrix,
                )?;
            }
        }
        for (st_s, gg_s) in [
            ("attn.compressor.norm.weight", "attn_comp_norm.weight"),
            ("attn.indexer.k_norm.weight", "indexer_k_norm.weight"),
        ] {
            let k = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&k) {
                let (_, v) = st.load_norm_f32(&k)?;
                write_replicated_1d(writers, &format!("{bp}.{gg_s}"), &v)?;
            }
        }

        // mHC tensors (no `.weight` suffix in DeepSeek-V4.1-Flash-1214 safetensors)
        for pfx in ["hc_attn", "hc_ffn"] {
            let fn_key = format!("{lp}.{pfx}_fn");
            let (fn_shape, fn_mat) = st.load_f32(&fn_key)?;
            if fn_shape.len() != 2 {
                bail!("expected 2D tensor for {fn_key}, got {:?}", fn_shape);
            }
            let gname = format!("{bp}.{pfx}_fn.weight");
            write_sharded_2d(
                writers,
                &gname,
                fn_shape[0],
                fn_shape[1],
                &fn_mat,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                None,
                imatrix,
            )?;
            let (_, base_v) = st.load_f32(&format!("{lp}.{pfx}_base"))?;
            write_replicated_1d(writers, &format!("{bp}.{pfx}_base.weight"), &base_v)?;
            let (_, scale_v) = st.load_f32(&format!("{lp}.{pfx}_scale"))?;
            write_replicated_1d(writers, &format!("{bp}.{pfx}_scale.weight"), &scale_v)?;
        }

        // Optional Engram conditional memory: stream gigantic table directly to engram.dubu
        let eg_emb_w = format!("{lp}.engram.embed.weight");
        let eg_emb_s = format!("{lp}.engram.embed.scale");
        if st.weight_map.contains_key(&eg_emb_w) {
            let (w_path, w_meta, w_off, w_len) = st.tensor_file_region(&eg_emb_w)?;
            let (s_path, s_meta, s_off, s_len) = st.tensor_file_region(&eg_emb_s)?;
            if w_meta.shape.len() != 2 || s_meta.shape.len() != 2 {
                bail!(
                    "expected 2D Engram table shapes, got {:?} / {:?}",
                    w_meta.shape,
                    s_meta.shape
                );
            }
            if engram_writer.is_none() {
                let eg_path = output_dir.join(dubu_core::dubu_engram_filename());
                engram_writer = Some(DubuShardWriter::create(
                    &eg_path,
                    config.arch.prefix(),
                    0,
                    1,
                    "replicated",
                    recipe.name(),
                    serde_json::json!({
                        "kind": "engram",
                        "config": metadata_json.get("config").cloned().unwrap_or(Value::Null),
                    }),
                )?);
            }
            println!(
                "streaming {eg_emb_w} ({:?}, {:.2} GiB) -> engram.dubu",
                w_meta.shape,
                (w_len + s_len) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            let _ = std::io::stdout().flush();
            engram_writer.as_mut().unwrap().add_tensor_streaming(
                format!("{bp}.engram_embd.weight"),
                DType::F8_E4M3,
                vec![w_meta.shape[0], w_meta.shape[1]],
                w_meta.shape[0],
                None,
                &[
                    DubuShardStreamingPlane {
                        plane_name: "weight",
                        path: &w_path,
                        offset: w_off,
                        byte_len: w_len,
                    },
                    DubuShardStreamingPlane {
                        plane_name: "scales",
                        path: &s_path,
                        offset: s_off,
                        byte_len: s_len,
                    },
                ],
            )?;
        }
        let eg_wkv = format!("{lp}.engram.wkv");
        if st.weight_map.contains_key(&format!("{eg_wkv}.weight")) {
            let (r, c, w) = st.load_linear_f32_direct(&eg_wkv)?;
            let gname = format!("{bp}.engram_kv.weight");
            write_sharded_2d(
                writers,
                &gname,
                r,
                c,
                &w,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                None,
                imatrix,
            )?;
            let (_, q_w) = st.load_f32_direct(&format!("{lp}.engram.q_weight"))?;
            let (_, k_w) = st.load_f32_direct(&format!("{lp}.engram.k_weight"))?;
            if q_w.len() != k_w.len() {
                bail!(
                    "layer {l} engram q_weight len {} != k_weight len {}",
                    q_w.len(),
                    k_w.len()
                );
            }
            let gate_w: Vec<f32> = q_w.iter().zip(k_w.iter()).map(|(&q, &k)| q * k).collect();
            write_replicated_1d(writers, &format!("{bp}.engram_gate.weight"), &gate_w)?;
        }

        // MoE router + bias + shared experts + 384 MXFP4 routed experts
        let (rr, rc, gate_w) = st.load_linear_f32(&format!("{lp}.ffn.gate"))?;
        write_sharded_2d(
            writers,
            &format!("{bp}.ffn_gate_inp.weight"),
            rr,
            rc,
            &gate_w,
            DType::F32,
            None,
            None,
        )?;
        let bias_key = format!("{lp}.ffn.gate.bias");
        if st.weight_map.contains_key(&bias_key) {
            let (_, bv) = st.load_f32(&bias_key)?;
            write_replicated_1d(writers, &format!("{bp}.exp_probs_b.bias"), &bv)?;
        }
        for (st_s, gg_s, axis) in [
            ("ffn.shared_experts.w1", "ffn_gate_shexp", Some(0u8)),
            ("ffn.shared_experts.w3", "ffn_up_shexp", Some(0u8)),
            ("ffn.shared_experts.w2", "ffn_down_shexp", Some(1u8)),
        ] {
            let base = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&format!("{base}.weight")) {
                let (rows, cols, mat) = st.load_linear_f32(&base)?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    if tp > 1 { axis } else { None },
                    imatrix,
                )?;
            }
        }

        for (st_w, gg_e, axis) in [
            ("w1", "ffn_gate_exps.weight", 0u8),
            ("w3", "ffn_up_exps.weight", 0u8),
            ("w2", "ffn_down_exps.weight", 1u8),
        ] {
            let gname = format!("{bp}.{gg_e}");
            let dt = recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead);
            let mut rank_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut plane_names: Vec<&'static str> = Vec::new();
            let (mut out_rows, mut out_cols, mut exp_padded_rows) = (0usize, 0usize, 0usize);

            for e in 0..config.n_experts {
                let base = format!("{lp}.ffn.experts.{e}.{st_w}");
                let (erows, ecols, mat) = st.load_linear_f32(&base)?;
                for rank in 0..tp {
                    let (sr, sc, sub, imp) = if axis == 0 {
                        let s = erows / tp;
                        let r0 = rank * s;
                        let imp = imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
                        (s, ecols, mat[r0 * ecols..(r0 + s) * ecols].to_vec(), imp)
                    } else {
                        let s = ecols / tp;
                        let c0 = rank * s;
                        let imp =
                            imatrix.and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                        (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp)
                    };
                    let (padded, planes) = encode_plane_matrix(&sub, sr, sc, dt, imp.as_deref())?;
                    if rank == 0 && e == 0 {
                        out_rows = sr;
                        out_cols = sc;
                        exp_padded_rows = padded;
                        plane_names = planes.iter().map(|(n, _)| *n).collect();
                    }
                    if !planes.is_empty() {
                        rank_p0[rank].extend_from_slice(&planes[0].1);
                    }
                    if planes.len() > 1 {
                        rank_p1[rank].extend_from_slice(&planes[1].1);
                    }
                    if planes.len() > 2 {
                        rank_p2[rank].extend_from_slice(&planes[2].1);
                    }
                }
            }
            for rank in 0..tp {
                let mut p_refs: Vec<(&str, &[u8])> = Vec::new();
                if !plane_names.is_empty() {
                    p_refs.push((plane_names[0], &rank_p0[rank]));
                }
                if plane_names.len() > 1 {
                    p_refs.push((plane_names[1], &rank_p1[rank]));
                }
                if plane_names.len() > 2 {
                    p_refs.push((plane_names[2], &rank_p2[rank]));
                }
                writers[rank].add_tensor(
                    &gname,
                    dt,
                    vec![config.n_experts, out_rows, out_cols],
                    exp_padded_rows,
                    Some(axis),
                    &p_refs,
                )?;
            }
        }
    }

    if let Some(ew) = engram_writer {
        let header = ew.finish()?;
        let eg_path = output_dir.join(dubu_core::dubu_engram_filename());
        let disk_bytes = std::fs::metadata(&eg_path)?.len();
        println!(
            "wrote {} ({} tensors, {:.2} GiB on disk)",
            eg_path.display(),
            header.tensors.len(),
            disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn load_gguf_2d_f32(gguf: &GgufFile, name: &str) -> Result<(usize, usize, Vec<f32>)> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dtype = info.ggml_type.to_dtype()?;
    let bytes = gguf.tensor_bytes(name)?;
    let row_bytes = dtype.row_bytes(cols)?;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| {
            dequantize_row(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes], dst)
        })?;
    Ok((rows, cols, out))
}

fn quantize_gguf_model(
    gguf: &GgufFile,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    writers: &mut [DubuShardWriter],
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    for (name, info) in &gguf.tensors {
        let layer_idx = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        if layer_idx.is_some_and(|l| l >= n_layers) {
            continue;
        }
        if info.dims.len() == 1 {
            if name.contains("_exps.scale") {
                continue;
            }
            let n = info.dims[0];
            let bytes = gguf.tensor_bytes(name)?;
            let dt = info.ggml_type.to_dtype()?;
            let mut vals = vec![0.0f32; n];
            dequantize_row(dt, bytes, &mut vals)?;
            if tp > 1
                && (name.ends_with(".attn_k_conv.weight")
                    || name.ends_with(".attn_v_conv.weight")
                    || (matches!(config.arch, ModelArch::Ernie55 | ModelArch::Hy4Flash)
                        && name.ends_with(".attn_sinks.weight")))
            {
                if !n.is_multiple_of(tp) {
                    bail!("tensor {name} len {n} not divisible by TP={tp}");
                }
                let slice_len = n / tp;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let sub = &vals[rank * slice_len..(rank + 1) * slice_len];
                    let raw_sub = bytemuck::cast_slice(sub);
                    w.add_tensor(
                        name,
                        DType::F32,
                        vec![slice_len],
                        slice_len,
                        Some(0),
                        &[("data", raw_sub)],
                    )?;
                }
            } else {
                write_replicated_1d(writers, name, &vals)?;
            }
            continue;
        }
        if config.arch == ModelArch::Hy4Flash
            && info.dims.len() == 3
            && (name.ends_with(".attn_k_b.weight") || name.ends_with(".attn_v_b.weight"))
        {
            let cols = info.dims[0];
            let rows_per_head = info.dims[1];
            let total_heads = info.dims[2];
            if !total_heads.is_multiple_of(tp) {
                bail!("tensor {name} heads {total_heads} not divisible by TP={tp}");
            }
            let local_nh = total_heads / tp;
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let slice_bytes = rows_per_head * row_bytes;
            let total_rows = local_nh * rows_per_head;
            // hy4_batched_head_proj only supports Q8_0SoA or F32.
            let target_dt = if cols.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::F32
            };
            let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
            for (rank, w) in writers.iter_mut().enumerate() {
                let h_start = rank * local_nh;
                let mut mat = vec![0.0f32; total_rows * cols];
                for h_loc in 0..local_nh {
                    let sraw =
                        &raw[(h_start + h_loc) * slice_bytes..(h_start + h_loc + 1) * slice_bytes];
                    let dst_slice =
                        &mut mat[h_loc * rows_per_head * cols..(h_loc + 1) * rows_per_head * cols];
                    dst_slice
                        .par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &sraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                }
                let (padded, planes) =
                    encode_plane_matrix(&mat, total_rows, cols, target_dt, imp.as_deref())?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                w.add_tensor(
                    name,
                    target_dt,
                    vec![total_rows, cols],
                    padded,
                    if tp > 1 { Some(0) } else { None },
                    &refs,
                )?;
            }
            continue;
        }
        if config.arch == ModelArch::Ernie55
            && ((info.dims.len() == 3
                && (name.ends_with(".attn_output_a.weight")
                    || name.ends_with(".attn_k_b.weight")
                    || name.ends_with(".attn_v_b.weight")))
                || (info.dims.len() == 2 && name.ends_with(".attn_output_a.weight")))
        {
            let (cols, erows, slices) = if info.dims.len() == 3 {
                (info.dims[0], info.dims[1], info.dims[2])
            } else {
                let slices = config.frontier.ernie55.o_groups;
                if slices == 0 || !info.dims[1].is_multiple_of(slices) {
                    bail!(
                        "tensor {name} 2D rows {} not divisible by ernie55 o_groups={slices}",
                        info.dims[1]
                    );
                }
                (info.dims[0], info.dims[1] / slices, slices)
            };
            if !slices.is_multiple_of(tp) {
                bail!("tensor {name} slices {slices} not divisible by TP={tp}");
            }
            let local_slices = slices / tp;
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let slice_bytes = erows * row_bytes;
            let target_dt = safe_2d_dtype(
                recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead),
                erows,
                cols,
            );
            let base = name.strip_suffix(".weight").unwrap_or(name);
            for (rank, w) in writers.iter_mut().enumerate() {
                for s_local in 0..local_slices {
                    let s_global = rank * local_slices + s_local;
                    let sraw = &raw[s_global * slice_bytes..(s_global + 1) * slice_bytes];
                    let mut mat = vec![0.0f32; erows * cols];
                    mat.par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &sraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                    let slice_name = format!("{base}.{s_local}.weight");
                    let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                    let (padded, planes) =
                        encode_plane_matrix(&mat, erows, cols, target_dt, imp.as_deref())?;
                    let refs: Vec<(&str, &[u8])> =
                        planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                    w.add_tensor(
                        &slice_name,
                        target_dt,
                        vec![erows, cols],
                        padded,
                        None,
                        &refs,
                    )?;
                }
            }
            continue;
        }
        if info.dims.len() == 2 {
            let cols = info.dims[0];
            let rows = info.dims[1];
            if config.arch == ModelArch::Ernie55 && name.ends_with(".attn_vha.weight") {
                let (vrows, vcols, mat) = load_gguf_2d_f32(gguf, name)?;
                if !vcols.is_multiple_of(tp) {
                    bail!("tensor {name} cols {vcols} not divisible by TP={tp}");
                }
                let sub_cols = vcols / tp;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let sub = slice_cols(&mat, vrows, vcols, rank * sub_cols, sub_cols);
                    let raw_sub = bytemuck::cast_slice(&sub);
                    w.add_tensor(
                        name,
                        DType::F32,
                        vec![vrows * sub_cols],
                        vrows * sub_cols,
                        if tp > 1 { Some(1) } else { None },
                        &[("data", raw_sub)],
                    )?;
                }
                continue;
            }
            if config.arch == ModelArch::Hy4Flash
                && (name.ends_with(".engram_kv_b.weight")
                    || name.ends_with(".engram_gate.weight")
                    || name.ends_with(".engram_lookup_norm.weight")
                    || name.ends_with(".engram_hc_scale.weight")
                    || name.ends_with(".indexer_compressor_ape.weight"))
            {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            if config.arch == ModelArch::NemoChonk
                && (name.ends_with(".hc_attn_mix.weight")
                    || name.ends_with(".hc_ffn_mix.weight")
                    || name.ends_with(".ssm_conv1d.weight"))
            {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            if config.arch == ModelArch::Ernie55 && name.ends_with(".attn_compressor_ape.weight") {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            let target_dt = recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead);
            let axis = if tp <= 1 {
                None
            } else if config.arch == ModelArch::Ernie55 {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q_b.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ffn_gate.weight")
                    || name.ends_with(".ffn_up.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output_b.weight")
                    || name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if config.arch == ModelArch::NemoChonk {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ssm_alpha.weight")
                    || name.ends_with(".ffn_up.weight")
                    || name.ends_with(".ffn_up_shexp.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                    || name.ends_with(".ffn_down_shexp.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if config.arch == ModelArch::Hy4Flash {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q_b.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ffn_gate.weight")
                    || name.ends_with(".ffn_up.weight")
                    || name.ends_with(".ffn_gate_shexp.weight")
                    || name.ends_with(".ffn_up_shexp.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                    || name.ends_with(".ffn_down_shexp.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if name == "token_embd.weight"
                || name == "output.weight"
                || name.ends_with(".attn_q.weight")
                || name.ends_with(".attn_qkv.weight")
                || name.ends_with(".attn_qkv_gate.weight")
                || name.ends_with(".attn_k.weight")
                || name.ends_with(".attn_v.weight")
                || name.ends_with(".attn_gate.weight")
                || name.ends_with(".attn_rel.weight")
                || name.ends_with(".attn_sink_proj.weight")
                || name.ends_with(".attn_k_conv_proj.weight")
                || name.ends_with(".attn_v_conv_proj.weight")
                || name.ends_with(".attn_k_conv.weight")
                || name.ends_with(".attn_v_conv.weight")
                || name.ends_with(".ffn_gate.weight")
                || name.ends_with(".ffn_up.weight")
                || name.ends_with(".ffn_gate_shexp.weight")
                || name.ends_with(".ffn_up_shexp.weight")
            {
                Some(0u8)
            } else if name.ends_with(".attn_output.weight")
                || name.ends_with(".ffn_down.weight")
                || name.ends_with(".ffn_down_shexp.weight")
            {
                Some(1u8)
            } else {
                None
            };
            if name == "per_layer_token_embd.weight"
                || name == "per_layer_tok_embd.weight"
                || rows * cols > 50_000_000
            {
                write_streaming_host_2d(writers, gguf, name, rows, cols, target_dt, axis)?;
                continue;
            }
            let (rows, cols, mat) = load_gguf_2d_f32(gguf, name)?;
            write_sharded_2d(writers, name, rows, cols, &mat, target_dt, axis, imatrix)?;
            continue;
        }
        if info.dims.len() == 3 && name.ends_with("_exps.weight") {
            let cols = info.dims[0];
            let erows = info.dims[1];
            let n_exp = info.dims[2];
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let exp_scales: Option<Vec<f32>> = {
                let scale_name = name.replace(".weight", ".scale");
                if gguf.tensors.contains_key(&scale_name) {
                    let sinfo = gguf.tensor_info(&scale_name)?;
                    let sdt = sinfo.ggml_type.to_dtype()?;
                    let sbytes = gguf.tensor_bytes(&scale_name)?;
                    let mut sv = vec![0.0f32; n_exp];
                    dequantize_row(sdt, sbytes, &mut sv)?;
                    Some(sv)
                } else {
                    None
                }
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let exp_bytes = erows * row_bytes;

            if name.contains("ffn_gate_up_exps") {
                let half_rows = erows / 2;
                let gate_name = name.replace("ffn_gate_up_exps", "ffn_gate_exps");
                let up_name = name.replace("ffn_gate_up_exps", "ffn_up_exps");
                let gate_dt = recipe.tensor_dtype(&gate_name, layer_idx, n_layers, n_dense_lead);
                let up_dt = recipe.tensor_dtype(&up_name, layer_idx, n_layers, n_dense_lead);
                println!(
                    "quantizing & splitting {name} ({n_exp} experts, {erows}x{cols}, has_scale={}) -> gate={gate_dt:?}, up={up_dt:?}...",
                    exp_scales.is_some()
                );
                let _ = std::io::stdout().flush();

                let mut g_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut g_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut g_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut u_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut u_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut u_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut g_names: Vec<&'static str> = Vec::new();
                let mut u_names: Vec<&'static str> = Vec::new();
                let (mut g_sr, mut g_pad) = (0usize, 0usize);
                let (mut u_sr, mut u_pad) = (0usize, 0usize);

                for e in 0..n_exp {
                    let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                    let mut mat = vec![0.0f32; erows * cols];
                    mat.par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &eraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                    if let Some(sv) = &exp_scales {
                        let sc = sv[e];
                        if sc != 1.0 {
                            mat.par_iter_mut().for_each(|v| *v *= sc);
                        }
                    }
                    let g_slice = &mat[..half_rows * cols];
                    let u_slice = &mat[half_rows * cols..];
                    for rank in 0..tp {
                        let s = half_rows / tp;
                        let r0 = rank * s;
                        let imp_g =
                            imatrix.and_then(|t| t.row_importance(&gate_name, cols, Some(e)));
                        let imp_u = imatrix.and_then(|t| t.row_importance(&up_name, cols, Some(e)));
                        let (gp, g_planes) = encode_plane_matrix(
                            &g_slice[r0 * cols..(r0 + s) * cols],
                            s,
                            cols,
                            gate_dt,
                            imp_g.as_deref(),
                        )?;
                        let (up, u_planes) = encode_plane_matrix(
                            &u_slice[r0 * cols..(r0 + s) * cols],
                            s,
                            cols,
                            up_dt,
                            imp_u.as_deref(),
                        )?;
                        if rank == 0 && e == 0 {
                            g_sr = s;
                            g_pad = gp;
                            g_names = g_planes.iter().map(|(n, _)| *n).collect();
                            u_sr = s;
                            u_pad = up;
                            u_names = u_planes.iter().map(|(n, _)| *n).collect();
                        }
                        if !g_planes.is_empty() {
                            g_p0[rank].extend_from_slice(&g_planes[0].1);
                        }
                        if g_planes.len() > 1 {
                            g_p1[rank].extend_from_slice(&g_planes[1].1);
                        }
                        if g_planes.len() > 2 {
                            g_p2[rank].extend_from_slice(&g_planes[2].1);
                        }
                        if !u_planes.is_empty() {
                            u_p0[rank].extend_from_slice(&u_planes[0].1);
                        }
                        if u_planes.len() > 1 {
                            u_p1[rank].extend_from_slice(&u_planes[1].1);
                        }
                        if u_planes.len() > 2 {
                            u_p2[rank].extend_from_slice(&u_planes[2].1);
                        }
                    }
                }
                for rank in 0..tp {
                    for (tname, tdt, tsr, tpad, names, p0, p1, p2) in [
                        (
                            &gate_name,
                            gate_dt,
                            g_sr,
                            g_pad,
                            &g_names,
                            &g_p0[rank],
                            &g_p1[rank],
                            &g_p2[rank],
                        ),
                        (
                            &up_name,
                            up_dt,
                            u_sr,
                            u_pad,
                            &u_names,
                            &u_p0[rank],
                            &u_p1[rank],
                            &u_p2[rank],
                        ),
                    ] {
                        let mut refs: Vec<(&str, &[u8])> = Vec::new();
                        if !names.is_empty() {
                            refs.push((names[0], p0));
                        }
                        if names.len() > 1 {
                            refs.push((names[1], p1));
                        }
                        if names.len() > 2 {
                            refs.push((names[2], p2));
                        }
                        writers[rank].add_tensor(
                            tname,
                            tdt,
                            vec![n_exp, tsr, cols],
                            tpad,
                            Some(0),
                            &refs,
                        )?;
                    }
                }
                continue;
            }

            let axis = if name.contains("ffn_down_exps") {
                1u8
            } else {
                0u8
            };
            let target_dt = recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead);
            println!(
                "quantizing {name} ({n_exp} experts, {erows}x{cols}, has_scale={}) -> {target_dt:?}...",
                exp_scales.is_some()
            );
            let _ = std::io::stdout().flush();
            let exp_bytes = erows * row_bytes;
            let mut rank_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut plane_names: Vec<&'static str> = Vec::new();
            let mut out_rows = 0usize;
            let mut out_cols = 0usize;
            let mut exp_padded = 0usize;

            for e in 0..n_exp {
                let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                let mut mat = vec![0.0f32; erows * cols];
                mat.par_chunks_mut(cols)
                    .enumerate()
                    .try_for_each(|(r, dst)| {
                        dequantize_row(src_dt, &eraw[r * row_bytes..(r + 1) * row_bytes], dst)
                    })?;
                if let Some(sv) = &exp_scales {
                    let sc = sv[e];
                    if sc != 1.0 {
                        mat.par_iter_mut().for_each(|v| *v *= sc);
                    }
                }
                for rank in 0..tp {
                    let (sr, sc, sub, imp) = if axis == 0 {
                        let s = erows / tp;
                        let r0 = rank * s;
                        let imp = imatrix.and_then(|t| t.row_importance(name, cols, Some(e)));
                        (s, cols, mat[r0 * cols..(r0 + s) * cols].to_vec(), imp)
                    } else {
                        let s = cols / tp;
                        let c0 = rank * s;
                        let imp =
                            imatrix.and_then(|t| t.shard_importance(name, cols, c0, s, Some(e)));
                        (erows, s, slice_cols(&mat, erows, cols, c0, s), imp)
                    };
                    let (padded, planes) =
                        encode_plane_matrix(&sub, sr, sc, target_dt, imp.as_deref())?;
                    if rank == 0 && e == 0 {
                        out_rows = sr;
                        out_cols = sc;
                        exp_padded = padded;
                        plane_names = planes.iter().map(|(n, _)| *n).collect();
                    }
                    if !planes.is_empty() {
                        rank_p0[rank].extend_from_slice(&planes[0].1);
                    }
                    if planes.len() > 1 {
                        rank_p1[rank].extend_from_slice(&planes[1].1);
                    }
                    if planes.len() > 2 {
                        rank_p2[rank].extend_from_slice(&planes[2].1);
                    }
                }
            }
            for rank in 0..tp {
                let mut p_refs: Vec<(&str, &[u8])> = Vec::new();
                if !plane_names.is_empty() {
                    p_refs.push((plane_names[0], &rank_p0[rank]));
                }
                if plane_names.len() > 1 {
                    p_refs.push((plane_names[1], &rank_p1[rank]));
                }
                if plane_names.len() > 2 {
                    p_refs.push((plane_names[2], &rank_p2[rank]));
                }
                writers[rank].add_tensor(
                    name,
                    target_dt,
                    vec![n_exp, out_rows, out_cols],
                    exp_padded,
                    Some(axis),
                    &p_refs,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "quantize_tests.rs"]
mod tests;
