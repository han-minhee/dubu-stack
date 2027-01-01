use std::fs;
use std::io::Write;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::Args;
use dubu::tooling::kernels::{BackendPreference, Device, norm};
use dubu::tooling::models::diffusion::flux3_klein::{Flux3KleinConfig, GpuFlux3StreamBlock};
use dubu::tooling::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, add_inplace_gpu, bidirectional_attention_gpu,
    build_joint_2d_rope_tables, concat_rows_gpu, forward_shared_input, forward_swiglu_pair,
    layer_norm_dual_stream_modulate_gpu, residual_dual_stream_gated_add_gpu, rms_norm_modulate_gpu,
    rms_norm_rotary_tables_inplace_gpu, sigmoid_mul_chunked, split_gate_up_swiglu_gpu,
    split_rows_gpu,
};
use dubu::tooling::models::diffusion::krea2_turbo::{GpuKrea2DitBlock, Krea2TurboConfig};
use dubu::tooling::models::diffusion::minimax_h3::MiniMaxH3DitConfig;
use dubu::tooling::models::diffusion::minimax_h3_gpu::{
    GpuMiniMaxH3Block, GpuMiniMaxH3DitModel, MiniMaxH3GpuScratch,
};
use dubu::tooling::models::diffusion::teacache::{
    TeaCacheConfig, TeaCacheController, TeaCacheDecision,
};
use serde::{Deserialize, Serialize};

const GIB_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;
const SCHEMA_VERSION: u32 = 1;
const MAX_RESOLUTION: u32 = 4096;
const MAX_TXT_LEN: usize = 4096;
const MAX_STEPS: usize = 1024;
const MAX_WARMUP: usize = 64;

#[derive(Args, Clone, Debug)]
pub(crate) struct BenchMediaArgs {
    /// Comma-separated diffusion models: flux3-klein, krea2-turbo, minimax-h3, or all
    #[arg(long, default_value = "flux3-klein,krea2-turbo")]
    pub models: String,
    /// Comma-separated weight formats: bf16, int8 (W8A8 convrot G=256), fp8 (E4M3 scaled)
    #[arg(long, default_value = "bf16,int8,fp8")]
    pub formats: String,
    /// Square pixel resolution for the latent grid (positive multiple of 16, <= 4096)
    #[arg(long, default_value_t = 512)]
    pub resolution: u32,
    /// Text conditioning token count (1..=4096)
    #[arg(long, default_value_t = 256)]
    pub txt_len: usize,
    /// Timed denoising steps per benchmark cell (1..=1024)
    #[arg(long, default_value_t = 2)]
    pub steps: usize,
    /// Warmup denoising steps per benchmark cell (0..=64, 0 disables)
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Report TeaCache decision overhead and proxy skip rate for flux3-klein
    #[arg(long, default_value_t = false)]
    pub teacache: bool,
    /// Skip cells whose full estimated weight VRAM exceeds this GiB budget
    #[arg(long)]
    pub max_weight_gib: Option<f64>,
    /// Write the JSON report to this path in addition to stdout
    #[arg(short = 'o', long)]
    pub output: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaModel {
    Flux3Klein,
    Krea2Turbo,
    MinimaxH3,
}

impl MediaModel {
    const ALL: [Self; 3] = [Self::Flux3Klein, Self::Krea2Turbo, Self::MinimaxH3];

    fn name(self) -> &'static str {
        match self {
            Self::Flux3Klein => "flux3-klein",
            Self::Krea2Turbo => "krea2-turbo",
            Self::MinimaxH3 => "minimax-h3",
        }
    }

    fn std_steps(self) -> usize {
        match self {
            Self::Flux3Klein => 15,
            Self::Krea2Turbo => 8,
            Self::MinimaxH3 => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BenchFormat {
    Bf16,
    Int8,
    Fp8,
}

impl BenchFormat {
    const ALL: [Self; 3] = [Self::Bf16, Self::Int8, Self::Fp8];

    fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
        }
    }

    fn weight_format(self) -> GpuWeightFormat {
        match self {
            Self::Bf16 => GpuWeightFormat::Bf16Packed,
            Self::Int8 => GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
            Self::Fp8 => GpuWeightFormat::Fp8E4M3Scaled,
        }
    }
}

fn push_unique<T: PartialEq>(out: &mut Vec<T>, item: T) {
    if !out.contains(&item) {
        out.push(item);
    }
}

fn parse_models(csv: &str) -> Result<Vec<MediaModel>> {
    let mut out = Vec::new();
    for raw in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match raw.to_ascii_lowercase().as_str() {
            "all" => {
                for model in MediaModel::ALL {
                    push_unique(&mut out, model);
                }
            }
            "flux3-klein" | "flux3" | "flux-3" | "flux3_klein" | "flux-3-klein" => {
                push_unique(&mut out, MediaModel::Flux3Klein);
            }
            "krea2-turbo" | "krea2" | "krea-2" | "krea2_turbo" | "krea-2-turbo" => {
                push_unique(&mut out, MediaModel::Krea2Turbo);
            }
            "minimax-h3" | "minimax3" | "minimax_h3" | "minimax" | "minimax-h3-gpu" => {
                push_unique(&mut out, MediaModel::MinimaxH3);
            }
            other => bail!(
                "unknown diffusion model '{other}' (expected flux3-klein, krea2-turbo, minimax-h3, or all)"
            ),
        }
    }
    ensure!(!out.is_empty(), "no diffusion models specified");
    Ok(out)
}

fn parse_formats(csv: &str) -> Result<Vec<BenchFormat>> {
    let mut out = Vec::new();
    for raw in csv.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match raw.to_ascii_lowercase().as_str() {
            "all" => {
                for format in BenchFormat::ALL {
                    push_unique(&mut out, format);
                }
            }
            "bf16" | "bfloat16" | "bf16packed" => push_unique(&mut out, BenchFormat::Bf16),
            "int8" | "w8a8" | "w8a8int8convrot" | "w8a8-convrot" => {
                push_unique(&mut out, BenchFormat::Int8);
            }
            "fp8" | "fp8e4m3" | "fp8e4m3scaled" => push_unique(&mut out, BenchFormat::Fp8),
            other => bail!("unknown weight format '{other}' (expected bf16, int8, fp8, or all)"),
        }
    }
    ensure!(!out.is_empty(), "no weight formats specified");
    Ok(out)
}

fn validate_resolution(resolution: u32) -> Result<usize> {
    let px = resolution as usize;
    ensure!(px > 0, "resolution must be > 0");
    ensure!(
        px <= MAX_RESOLUTION as usize,
        "resolution ({px}) must be <= {MAX_RESOLUTION}"
    );
    ensure!(
        px.is_multiple_of(16),
        "resolution ({px}) must be a multiple of 16"
    );
    let grid = px / 16;
    grid.checked_mul(grid)
        .context("latent grid element count overflow")
}

fn validate_measurement_params(
    resolution: u32,
    txt_len: usize,
    steps: usize,
    warmup: usize,
) -> Result<usize> {
    let img_len = validate_resolution(resolution)?;
    ensure!(txt_len >= 1, "--txt-len must be >= 1");
    ensure!(
        txt_len <= MAX_TXT_LEN,
        "--txt-len ({txt_len}) must be <= {MAX_TXT_LEN}"
    );
    ensure!(
        (1..=MAX_STEPS).contains(&steps),
        "--steps ({steps}) must be in 1..={MAX_STEPS}"
    );
    ensure!(
        warmup <= MAX_WARMUP,
        "--warmup ({warmup}) must be <= {MAX_WARMUP}"
    );
    Ok(img_len)
}

fn validate_max_weight_gib(cap: Option<f64>) -> Result<()> {
    if let Some(cap) = cap {
        ensure!(
            cap.is_finite() && cap >= 0.0,
            "--max-weight-gib must be finite and >= 0"
        );
    }
    Ok(())
}

fn checked_usize_mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

fn checked_usize_add(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

fn checked_elems(rows: usize, cols: usize, what: &str) -> Result<usize> {
    checked_usize_mul(rows, cols, what)
}

fn checked_u128_mul(a: u128, b: u128, what: &str) -> Result<u128> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

fn checked_u128_add(a: u128, b: u128, what: &str) -> Result<u128> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

fn checked_u64_mul(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

fn checked_u64_add(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

fn estimate_step_flops(model: MediaModel, img_len: usize, txt_len: usize) -> Result<f64> {
    let mul = checked_u128_mul;
    let add = checked_u128_add;
    let img = img_len as u128;
    let txt = txt_len as u128;
    let total = add(img, txt, "token count while estimating FLOPs")?;
    match model {
        MediaModel::Flux3Klein => {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size as u128;
            let mlp = cfg.mlp_hidden as u128;
            let params = add(
                mul(4, mul(d, d, "flux3 FLOPs")?, "flux3 FLOPs")?,
                mul(3, mul(mlp, d, "flux3 FLOPs")?, "flux3 FLOPs")?,
                "flux3 FLOPs",
            )?;
            let blocks = add(
                cfg.dual_depth as u128,
                cfg.single_depth as u128,
                "flux3 depth",
            )?;
            let linear = mul(
                2,
                mul(blocks, mul(total, params, "flux3 FLOPs")?, "flux3 FLOPs")?,
                "flux3 FLOPs",
            )?;
            let attn = mul(
                4,
                mul(
                    blocks,
                    mul(mul(total, total, "flux3 FLOPs")?, d, "flux3 FLOPs")?,
                    "flux3 FLOPs",
                )?,
                "flux3 FLOPs",
            )?;
            Ok(add(linear, attn, "flux3 FLOPs")? as f64)
        }
        MediaModel::Krea2Turbo => {
            let cfg = Krea2TurboConfig::krea2_turbo_bf16();
            let d = cfg.hidden_size as u128;
            let kv_d = cfg.kv_dim() as u128;
            let mlp = cfg.mlp_hidden as u128;
            let params = add(
                add(
                    mul(3, mul(d, d, "krea2 FLOPs")?, "krea2 FLOPs")?,
                    mul(2, mul(kv_d, d, "krea2 FLOPs")?, "krea2 FLOPs")?,
                    "krea2 FLOPs",
                )?,
                mul(3, mul(mlp, d, "krea2 FLOPs")?, "krea2 FLOPs")?,
                "krea2 FLOPs",
            )?;
            let blocks = cfg.num_blocks as u128;
            let linear = mul(
                2,
                mul(blocks, mul(total, params, "krea2 FLOPs")?, "krea2 FLOPs")?,
                "krea2 FLOPs",
            )?;
            let attn = mul(
                4,
                mul(
                    blocks,
                    mul(mul(total, total, "krea2 FLOPs")?, d, "krea2 FLOPs")?,
                    "krea2 FLOPs",
                )?,
                "krea2 FLOPs",
            )?;
            Ok(add(linear, attn, "krea2 FLOPs")? as f64)
        }
        MediaModel::MinimaxH3 => {
            let cfg = MiniMaxH3DitConfig::image_33b();
            let d = cfg.hidden_size as u128;
            let attn_dim =
                cfg.num_heads
                    .checked_mul(cfg.head_dim)
                    .context("minimax attention dimension overflow")? as u128;
            let mlp = cfg.mlp_hidden as u128;
            let params = add(
                add(
                    mul(3, mul(attn_dim, d, "minimax FLOPs")?, "minimax FLOPs")?,
                    mul(d, attn_dim, "minimax FLOPs")?,
                    "minimax FLOPs",
                )?,
                add(
                    mul(2, mul(mlp, d, "minimax FLOPs")?, "minimax FLOPs")?,
                    mul(d, mlp, "minimax FLOPs")?,
                    "minimax FLOPs",
                )?,
                "minimax FLOPs",
            )?;
            let layers = cfg.num_layers as u128;
            let linear = mul(
                2,
                mul(
                    layers,
                    mul(total, params, "minimax FLOPs")?,
                    "minimax FLOPs",
                )?,
                "minimax FLOPs",
            )?;
            let attn = mul(
                4,
                mul(
                    layers,
                    mul(
                        mul(total, total, "minimax FLOPs")?,
                        attn_dim,
                        "minimax FLOPs",
                    )?,
                    "minimax FLOPs",
                )?,
                "minimax FLOPs",
            )?;
            Ok(add(linear, attn, "minimax FLOPs")? as f64)
        }
    }
}

fn estimate_full_weight_bytes(model: MediaModel, format: BenchFormat) -> Result<u64> {
    let mul = checked_u64_mul;
    let add = checked_u64_add;
    let (params, out_rows, norm_elems, fp32_params, blocks) = match model {
        MediaModel::Flux3Klein => {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size as u64;
            let mlp = cfg.mlp_hidden as u64;
            let head_dim = cfg.head_dim as u64;
            let params = add(
                mul(4, mul(d, d, "flux3 weight")?, "flux3 weight")?,
                mul(3, mul(mlp, d, "flux3 weight")?, "flux3 weight")?,
                "flux3 weight",
            )?;
            let out_rows = add(
                mul(5, d, "flux3 weight")?,
                mul(2, mlp, "flux3 weight")?,
                "flux3 weight",
            )?;
            let norm_elems = mul(2, head_dim, "flux3 norm weight")?;
            let blocks = add(
                mul(2, cfg.dual_depth as u64, "flux3 depth")?,
                cfg.single_depth as u64,
                "flux3 depth",
            )?;
            (params, out_rows, norm_elems, 0, blocks)
        }
        MediaModel::Krea2Turbo => {
            let cfg = Krea2TurboConfig::krea2_turbo_bf16();
            let kv_d = cfg.kv_dim() as u64;
            let d = cfg.hidden_size as u64;
            let mlp = cfg.mlp_hidden as u64;
            let head_dim = cfg.head_dim as u64;
            let params = add(
                add(
                    mul(3, mul(d, d, "krea2 weight")?, "krea2 weight")?,
                    mul(2, mul(kv_d, d, "krea2 weight")?, "krea2 weight")?,
                    "krea2 weight",
                )?,
                mul(3, mul(mlp, d, "krea2 weight")?, "krea2 weight")?,
                "krea2 weight",
            )?;
            let out_rows = add(
                add(
                    mul(4, d, "krea2 weight")?,
                    mul(2, kv_d, "krea2 weight")?,
                    "krea2 weight",
                )?,
                mul(2, mlp, "krea2 weight")?,
                "krea2 weight",
            )?;
            let norm_elems = add(
                mul(8, d, "krea2 norm weight")?,
                mul(2, head_dim, "krea2 norm weight")?,
                "krea2 norm weight",
            )?;
            (params, out_rows, norm_elems, 0, cfg.num_blocks as u64)
        }
        MediaModel::MinimaxH3 => {
            let cfg = MiniMaxH3DitConfig::image_33b();
            let d = cfg.hidden_size as u64;
            let attn_dim = cfg
                .num_heads
                .checked_mul(cfg.head_dim)
                .context("minimax attention dimension overflow")? as u64;
            let mlp = cfg.mlp_hidden as u64;
            let adaln_embed = cfg.adaln_embed_dim as u64;
            let head_dim = cfg.head_dim as u64;
            // `GpuMiniMaxH3Block::adaln_proj` is always stored as F32 (`GpuWeightFormat::F32`).
            let adaln_elems = mul(
                6,
                mul(d, adaln_embed, "minimax adaln weight")?,
                "minimax adaln weight",
            )?;
            let params = add(
                add(
                    mul(3, mul(attn_dim, d, "minimax weight")?, "minimax weight")?,
                    mul(d, attn_dim, "minimax weight")?,
                    "minimax weight",
                )?,
                add(
                    mul(2, mul(mlp, d, "minimax weight")?, "minimax weight")?,
                    mul(d, mlp, "minimax weight")?,
                    "minimax weight",
                )?,
                "minimax weight",
            )?;
            let out_rows = add(
                add(mul(3, attn_dim, "minimax weight")?, d, "minimax weight")?,
                add(mul(2, mlp, "minimax weight")?, d, "minimax weight")?,
                "minimax weight",
            )?;
            let norm_elems = add(
                mul(2, d, "minimax norm weight")?,
                mul(2, head_dim, "minimax norm weight")?,
                "minimax norm weight",
            )?;
            (
                params,
                out_rows,
                norm_elems,
                adaln_elems,
                cfg.num_layers as u64,
            )
        }
    };
    let norm_bytes = mul(norm_elems, 4, "norm weight bytes")?;
    let fp32_bytes = mul(fp32_params, 4, "fp32 weight bytes")?;
    let per_block = match format {
        BenchFormat::Bf16 => add(
            add(mul(params, 2, "weight bytes")?, norm_bytes, "weight bytes")?,
            fp32_bytes,
            "weight bytes",
        )?,
        BenchFormat::Int8 | BenchFormat::Fp8 => add(
            add(
                add(
                    params,
                    mul(out_rows, 4, "weight scale bytes")?,
                    "weight bytes",
                )?,
                norm_bytes,
                "weight bytes",
            )?,
            fp32_bytes,
            "weight bytes",
        )?,
    };
    mul(per_block, blocks, "total weight bytes")
}

fn is_alloc_or_oom_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "alloc",
        "out of memory",
        "oom",
        "insufficient memory",
        "buffer size",
        "vram",
        "allocation",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB_BYTES
}

fn make_linear(
    dev: &Device,
    rows: usize,
    cols: usize,
    format: GpuWeightFormat,
) -> Result<GpuLinear> {
    let len = rows
        .checked_mul(cols)
        .context("synthetic weight dimension overflow")?;
    let weights: Vec<f32> = (0..len)
        .map(|i| (((i % 97) as f32) - 48.0) * 0.001)
        .collect();
    GpuLinear::from_f32(dev, rows, cols, &weights, None, format)
}

struct BenchParams {
    resolution: u32,
    img_len: usize,
    txt_len: usize,
    steps: usize,
    warmup: usize,
}

struct CellOutcome {
    s_per_step: f64,
    weight_vram_bytes: u64,
    cold_pool_blocks: usize,
    fallback_reason: Option<String>,
}

struct CellFailure {
    error: String,
    fallback_reason: Option<String>,
}

fn run_cell_attempt(
    dev: &Arc<Device>,
    model: MediaModel,
    format: BenchFormat,
    params: &BenchParams,
    pool_blocks: usize,
) -> Result<CellOutcome> {
    match model {
        MediaModel::Flux3Klein => run_flux3_cell(dev, format.weight_format(), params, pool_blocks),
        MediaModel::Krea2Turbo => run_krea2_cell(dev, format.weight_format(), params, pool_blocks),
        MediaModel::MinimaxH3 => run_minimax_cell(dev, format.weight_format(), params, pool_blocks),
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "allocation or execution panicked".to_owned()
    }
}

fn run_cell_with_fallback(
    dev: &Arc<Device>,
    model: MediaModel,
    format: BenchFormat,
    params: &BenchParams,
) -> std::result::Result<CellOutcome, CellFailure> {
    let first_error = match catch_unwind(AssertUnwindSafe(|| {
        run_cell_attempt(dev, model, format, params, 2)
    })) {
        Ok(Ok(outcome)) => return Ok(outcome),
        Ok(Err(err)) => format!("{err:#}"),
        Err(payload) => {
            // A panic may leave the shared device unusable; report it honestly and
            // never retry it with a smaller cold pool.
            return Err(CellFailure {
                error: format!("panic: {}", panic_message(payload.as_ref())),
                fallback_reason: None,
            });
        }
    };
    if !is_alloc_or_oom_error(&first_error) {
        return Err(CellFailure {
            error: first_error,
            fallback_reason: None,
        });
    }
    let fallback_reason =
        format!("cold-pool fallback 2->1 after allocation failure: {first_error}");
    match catch_unwind(AssertUnwindSafe(|| {
        run_cell_attempt(dev, model, format, params, 1)
    })) {
        Ok(Ok(mut outcome)) => {
            outcome.fallback_reason = Some(fallback_reason);
            Ok(outcome)
        }
        Ok(Err(err)) => Err(CellFailure {
            error: format!("{first_error}; fallback also failed: {err:#}"),
            fallback_reason: Some(fallback_reason),
        }),
        Err(payload) => Err(CellFailure {
            error: format!(
                "{first_error}; fallback panicked: {}",
                panic_message(payload.as_ref())
            ),
            fallback_reason: Some(fallback_reason),
        }),
    }
}

fn run_flux3_cell(
    dev: &Arc<Device>,
    format: GpuWeightFormat,
    params: &BenchParams,
    pool_blocks: usize,
) -> Result<CellOutcome> {
    let dref = dev.as_ref();
    let cfg = Flux3KleinConfig::f3_image_small();
    let d = cfg.hidden_size;
    let mlp = cfg.mlp_hidden;
    let img_len = params.img_len;
    let txt_len = params.txt_len;
    let total = checked_usize_add(img_len, txt_len, "flux3 total token count")?;
    let grid = (params.resolution as usize) / 16;
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let two_mlp = checked_usize_mul(2, mlp, "flux3 MLP width")?;

    let make_block = || -> Result<GpuFlux3StreamBlock> {
        Ok(GpuFlux3StreamBlock {
            q_proj: make_linear(dref, d, d, format)?,
            k_proj: make_linear(dref, d, d, format)?,
            v_proj: make_linear(dref, d, d, format)?,
            attn_out: make_linear(dref, d, d, format)?,
            mlp_in: make_linear(dref, two_mlp, d, format)?,
            mlp_out: make_linear(dref, d, mlp, format)?,
            query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
        })
    };
    let dual_img: Vec<GpuFlux3StreamBlock> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;
    let dual_txt: Vec<GpuFlux3StreamBlock> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;
    let single_pool: Vec<GpuFlux3StreamBlock> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;

    let dual_weight_bytes = dual_img[0]
        .vram_bytes()
        .checked_add(dual_txt[0].vram_bytes())
        .context("flux3 dual block VRAM estimate overflow")?;
    let dual_weight_total = dual_weight_bytes
        .checked_mul(cfg.dual_depth as u64)
        .context("flux3 dual depth VRAM estimate overflow")?;
    let single_weight_total = single_pool[0]
        .vram_bytes()
        .checked_mul(cfg.single_depth as u64)
        .context("flux3 single depth VRAM estimate overflow")?;
    let full_weight_bytes = dual_weight_total
        .checked_add(single_weight_total)
        .context("flux3 total VRAM estimate overflow")?;

    let img_d = checked_elems(img_len, d, "flux3 image activation elements")?;
    let txt_d = checked_elems(txt_len, d, "flux3 text activation elements")?;
    let total_d = checked_elems(total, d, "flux3 joint activation elements")?;
    let total_2mlp = checked_elems(total, two_mlp, "flux3 joint MLP input elements")?;
    let total_mlp = checked_elems(total, mlp, "flux3 joint MLP activation elements")?;
    let half = cfg.head_dim / 2;
    let txt_half = checked_elems(txt_len, half, "flux3 text RoPE slice")?;
    let img_half = checked_elems(img_len, half, "flux3 image RoPE slice")?;

    let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), two_mlp);
    let img = dref.create_f32(&vec![0.05; img_d]);
    let txt = dref.create_f32(&vec![0.05; txt_d]);
    let joint = dref.create_f32(&vec![0.05; total_d]);
    let img_norm = dref.empty_f32(img_d);
    let txt_norm = dref.empty_f32(txt_d);
    let iq = dref.empty_f32(img_d);
    let ik = dref.empty_f32(img_d);
    let iv = dref.empty_f32(img_d);
    let iq_n = dref.empty_f32(img_d);
    let ik_n = dref.empty_f32(img_d);
    let tq = dref.empty_f32(txt_d);
    let tk = dref.empty_f32(txt_d);
    let tv = dref.empty_f32(txt_d);
    let tq_n = dref.empty_f32(txt_d);
    let tk_n = dref.empty_f32(txt_d);
    let jq = dref.empty_f32(total_d);
    let jk = dref.empty_f32(total_d);
    let jv = dref.empty_f32(total_d);
    let jq_n = dref.empty_f32(total_d);
    let jk_n = dref.empty_f32(total_d);
    let j_attn = dref.empty_f32(total_d);
    let j_norm = dref.empty_f32(total_d);
    let j_proj = dref.empty_f32(total_d);
    let j_mlp_in = dref.empty_f32(total_2mlp);
    let j_mlp_act = dref.empty_f32(total_mlp);
    let j_mlp_out = dref.empty_f32(total_d);
    let mod_z = dref.zeros_f32(d);
    let mod_g = dref.create_f32(&vec![0.1; d]);
    let (cos_h, sin_h) =
        build_joint_2d_rope_tables(txt_len, grid, grid, cfg.head_dim, cfg.rope_theta);
    let cos_g = dref.create_f32(&cos_h);
    let sin_g = dref.create_f32(&sin_h);
    let t_cos = cos_g.slice_elems(0, txt_half);
    let t_sin = sin_g.slice_elems(0, txt_half);
    let i_cos = cos_g.slice_elems(txt_half, img_half);
    let i_sin = sin_g.slice_elems(txt_half, img_half);

    let run_dual = |bi: usize| {
        let iblk = &dual_img[bi % dual_img.len()];
        let tblk = &dual_txt[bi % dual_txt.len()];
        norm::layer_norm_adaln_modulate(
            dref, &img, &mod_z, &mod_z, &img_norm, img_len, d, 1e-6, true,
        );
        norm::layer_norm_adaln_modulate(
            dref, &txt, &mod_z, &mod_z, &txt_norm, txt_len, d, 1e-6, true,
        );
        forward_shared_input(
            dref,
            &img_norm,
            &[
                (&iblk.q_proj, &iq),
                (&iblk.k_proj, &ik),
                (&iblk.v_proj, &iv),
            ],
            &gemm,
            img_len,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &iq,
            &iblk.query_norm,
            &i_cos,
            &i_sin,
            &iq_n,
            img_len,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &ik,
            &iblk.key_norm,
            &i_cos,
            &i_sin,
            &ik_n,
            img_len,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        forward_shared_input(
            dref,
            &txt_norm,
            &[
                (&tblk.q_proj, &tq),
                (&tblk.k_proj, &tk),
                (&tblk.v_proj, &tv),
            ],
            &gemm,
            txt_len,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &tq,
            &tblk.query_norm,
            &t_cos,
            &t_sin,
            &tq_n,
            txt_len,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &tk,
            &tblk.key_norm,
            &t_cos,
            &t_sin,
            &tk_n,
            txt_len,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        concat_rows_gpu(dref, &tq, &iq, &jq, txt_len, img_len, d);
        concat_rows_gpu(dref, &tk, &ik, &jk, txt_len, img_len, d);
        concat_rows_gpu(dref, &tv, &iv, &jv, txt_len, img_len, d);
        bidirectional_attention_gpu(
            dref,
            &jq,
            &jk,
            &jv,
            &j_attn,
            total,
            total,
            cfg.num_heads,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        );
        split_rows_gpu(dref, &j_attn, &tq, &iq, txt_len, img_len, d);
        tblk.attn_out.forward(dref, &tq, &tk, &gemm, txt_len);
        iblk.attn_out.forward(dref, &iq, &ik, &gemm, img_len);
        norm::residual_gated_add(dref, &txt, &mod_g, &tk, txt_len, d, true);
        norm::residual_gated_add(dref, &img, &mod_g, &ik, img_len, d, true);
        norm::layer_norm_adaln_modulate(
            dref, &txt, &mod_z, &mod_z, &txt_norm, txt_len, d, 1e-6, true,
        );
        norm::layer_norm_adaln_modulate(
            dref, &img, &mod_z, &mod_z, &img_norm, img_len, d, 1e-6, true,
        );
        tblk.mlp_in
            .forward(dref, &txt_norm, &j_mlp_in, &gemm, txt_len);
        split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, txt_len, mlp);
        tblk.mlp_out.forward(dref, &j_mlp_act, &tk, &gemm, txt_len);
        norm::residual_gated_add(dref, &txt, &mod_g, &tk, txt_len, d, true);
        iblk.mlp_in
            .forward(dref, &img_norm, &j_mlp_in, &gemm, img_len);
        split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, img_len, mlp);
        iblk.mlp_out.forward(dref, &j_mlp_act, &ik, &gemm, img_len);
        norm::residual_gated_add(dref, &img, &mod_g, &ik, img_len, d, true);
    };
    let run_single = |bi: usize| {
        let sblk = &single_pool[bi % single_pool.len()];
        layer_norm_dual_stream_modulate_gpu(
            dref, &joint, &mod_z, &mod_z, &mod_z, &mod_z, &j_norm, total, txt_len, d, 1e-6,
        );
        forward_shared_input(
            dref,
            &j_norm,
            &[
                (&sblk.q_proj, &jq),
                (&sblk.k_proj, &jk),
                (&sblk.v_proj, &jv),
                (&sblk.mlp_in, &j_mlp_in),
            ],
            &gemm,
            total,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &jq,
            &sblk.query_norm,
            &cos_g,
            &sin_g,
            &jq_n,
            total,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &jk,
            &sblk.key_norm,
            &cos_g,
            &sin_g,
            &jk_n,
            total,
            cfg.num_heads,
            cfg.head_dim,
            1e-6,
        );
        bidirectional_attention_gpu(
            dref,
            &jq,
            &jk,
            &jv,
            &j_attn,
            total,
            total,
            cfg.num_heads,
            cfg.num_heads,
            cfg.head_dim,
            scale,
        );
        sblk.attn_out.forward(dref, &j_attn, &j_proj, &gemm, total);
        split_gate_up_swiglu_gpu(dref, &j_mlp_in, &j_mlp_act, total, mlp);
        sblk.mlp_out
            .forward(dref, &j_mlp_act, &j_mlp_out, &gemm, total);
        add_inplace_gpu(dref, &j_proj, &j_mlp_out, total_d);
        residual_dual_stream_gated_add_gpu(
            dref, &joint, &mod_g, &mod_g, &j_proj, total, txt_len, d,
        );
    };

    for step in 0..params.warmup {
        for i in 0..cfg.dual_depth {
            run_dual(step * cfg.dual_depth + i);
        }
        for i in 0..cfg.single_depth {
            run_single(step * cfg.single_depth + i);
        }
    }
    dref.sync()?;

    let start = Instant::now();
    for step in 0..params.steps {
        for i in 0..cfg.dual_depth {
            run_dual(step * cfg.dual_depth + i);
        }
        for i in 0..cfg.single_depth {
            run_single(step * cfg.single_depth + i);
        }
    }
    dref.sync()?;
    let s_per_step = start.elapsed().as_secs_f64() / params.steps as f64;
    Ok(CellOutcome {
        s_per_step,
        weight_vram_bytes: full_weight_bytes,
        cold_pool_blocks: pool_blocks,
        fallback_reason: None,
    })
}

fn run_krea2_cell(
    dev: &Arc<Device>,
    format: GpuWeightFormat,
    params: &BenchParams,
    pool_blocks: usize,
) -> Result<CellOutcome> {
    let dref = dev.as_ref();
    let cfg = Krea2TurboConfig::krea2_turbo_bf16();
    let d = cfg.hidden_size;
    let kv_d = cfg.kv_dim();
    let mlp = cfg.mlp_hidden;
    let seq = checked_usize_add(params.img_len, params.txt_len, "krea2 total token count")?;
    let txt_len = params.txt_len;
    let grid = (params.resolution as usize) / 16;
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
    let six_d = checked_usize_mul(6, d, "krea2 modulation width")?;

    let make_block = || -> Result<GpuKrea2DitBlock> {
        Ok(GpuKrea2DitBlock {
            prenorm: dref.create_f32(&vec![1.0; d]),
            postnorm: dref.create_f32(&vec![1.0; d]),
            mod_lin: dref.zeros_f32(six_d),
            qnorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            knorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            wq: make_linear(dref, d, d, format)?,
            wk: make_linear(dref, kv_d, d, format)?,
            wv: make_linear(dref, kv_d, d, format)?,
            wo: make_linear(dref, d, d, format)?,
            attn_gate: make_linear(dref, d, d, format)?,
            mlp_gate: make_linear(dref, mlp, d, format)?,
            mlp_up: make_linear(dref, mlp, d, format)?,
            mlp_down: make_linear(dref, d, mlp, format)?,
        })
    };
    let blocks: Vec<GpuKrea2DitBlock> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;
    let full_weight_bytes = blocks[0]
        .vram_bytes()
        .checked_mul(cfg.num_blocks as u64)
        .context("krea2 total VRAM estimate overflow")?;

    let seq_d = checked_elems(seq, d, "krea2 activation elements")?;
    let seq_kv = checked_elems(seq, kv_d, "krea2 KV activation elements")?;
    let seq_mlp = checked_elems(seq, mlp, "krea2 MLP activation elements")?;

    let gemm = GpuGemmScratch::new(dref, seq, d.max(mlp), mlp.max(six_d));
    let x = dref.create_f32(&vec![0.05; seq_d]);
    let x_norm = dref.empty_f32(seq_d);
    let q = dref.empty_f32(seq_d);
    let k = dref.empty_f32(seq_kv);
    let v = dref.empty_f32(seq_kv);
    let q_n = dref.empty_f32(seq_d);
    let k_n = dref.empty_f32(seq_kv);
    let ag = dref.empty_f32(seq_d);
    let attn = dref.empty_f32(seq_d);
    let attn_gated = dref.empty_f32(seq_d);
    let proj = dref.empty_f32(seq_d);
    let mlp_g = dref.empty_f32(seq_mlp);
    let mlp_u = dref.empty_f32(seq_mlp);
    let mlp_act = dref.empty_f32(seq_mlp);
    let mod_z = dref.zeros_f32(d);
    let mod_g = dref.create_f32(&vec![0.1; d]);
    let (cos_h, sin_h) =
        build_joint_2d_rope_tables(txt_len, grid, grid, cfg.head_dim, cfg.rope_theta);
    let cos_g = dref.create_f32(&cos_h);
    let sin_g = dref.create_f32(&sin_h);

    let run_block = |bi: usize| {
        let blk = &blocks[bi % blocks.len()];
        rms_norm_modulate_gpu(
            dref,
            &x,
            &blk.prenorm,
            &mod_z,
            &mod_z,
            &x_norm,
            seq,
            d,
            1e-6,
            true,
        );
        forward_shared_input(
            dref,
            &x_norm,
            &[
                (&blk.wq, &q),
                (&blk.wk, &k),
                (&blk.wv, &v),
                (&blk.attn_gate, &ag),
            ],
            &gemm,
            seq,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &q,
            &blk.qnorm,
            &cos_g,
            &sin_g,
            &q_n,
            seq,
            cfg.num_q_heads,
            cfg.head_dim,
            1e-6,
        );
        rms_norm_rotary_tables_inplace_gpu(
            dref,
            &k,
            &blk.knorm,
            &cos_g,
            &sin_g,
            &k_n,
            seq,
            cfg.num_kv_heads,
            cfg.head_dim,
            1e-6,
        );
        bidirectional_attention_gpu(
            dref,
            &q,
            &k,
            &v,
            &attn,
            seq,
            seq,
            cfg.num_q_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            scale,
        );
        sigmoid_mul_chunked(dref, &attn, &ag, &attn_gated, seq_d);
        blk.wo.forward(dref, &attn_gated, &proj, &gemm, seq);
        norm::residual_gated_add(dref, &x, &mod_g, &proj, seq, d, true);
        rms_norm_modulate_gpu(
            dref,
            &x,
            &blk.postnorm,
            &mod_z,
            &mod_z,
            &x_norm,
            seq,
            d,
            1e-6,
            true,
        );
        forward_swiglu_pair(
            dref,
            &x_norm,
            &blk.mlp_gate,
            &blk.mlp_up,
            &mlp_g,
            &mlp_u,
            &mlp_act,
            &gemm,
            seq,
        );
        blk.mlp_down.forward(dref, &mlp_act, &proj, &gemm, seq);
        norm::residual_gated_add(dref, &x, &mod_g, &proj, seq, d, true);
    };

    for step in 0..params.warmup {
        for i in 0..cfg.num_blocks {
            run_block(step * cfg.num_blocks + i);
        }
    }
    dref.sync()?;

    let start = Instant::now();
    for step in 0..params.steps {
        for i in 0..cfg.num_blocks {
            run_block(step * cfg.num_blocks + i);
        }
    }
    dref.sync()?;
    let s_per_step = start.elapsed().as_secs_f64() / params.steps as f64;
    Ok(CellOutcome {
        s_per_step,
        weight_vram_bytes: full_weight_bytes,
        cold_pool_blocks: pool_blocks,
        fallback_reason: None,
    })
}

fn run_minimax_cell(
    dev: &Arc<Device>,
    format: GpuWeightFormat,
    params: &BenchParams,
    pool_blocks: usize,
) -> Result<CellOutcome> {
    let dref = dev.as_ref();
    let cfg = MiniMaxH3DitConfig::image_33b();
    let d = cfg.hidden_size;
    let attn_dim = cfg
        .num_heads
        .checked_mul(cfg.head_dim)
        .context("minimax attention dimension overflow")?;
    let mlp = cfg.mlp_hidden;
    let seq = checked_usize_add(params.img_len, params.txt_len, "minimax total token count")?;
    let three_attn = checked_usize_mul(3, attn_dim, "minimax QKV width overflow")?;
    let two_mlp = checked_usize_mul(2, mlp, "minimax MLP width overflow")?;
    let six_d = checked_usize_mul(6, d, "minimax AdaLN width overflow")?;
    let seq_d = checked_elems(seq, d, "minimax activation elements overflow")?;
    let seq_coords = checked_elems(seq, 3, "minimax coordinate elements overflow")?;

    let scratch = MiniMaxH3GpuScratch::new(dref, &cfg, seq);
    let make_block = || -> Result<GpuMiniMaxH3Block> {
        Ok(GpuMiniMaxH3Block {
            norm1: dref.create_f32(&vec![1.0; d]),
            norm2: dref.create_f32(&vec![1.0; d]),
            q_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            k_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            qkv_proj: make_linear(dref, three_attn, d, format)?,
            out_proj: make_linear(dref, d, attn_dim, format)?,
            mlp_fc1: make_linear(dref, two_mlp, d, format)?,
            mlp_fc2: make_linear(dref, d, mlp, format)?,
            adaln_proj: Some(make_linear(
                dref,
                six_d,
                cfg.adaln_embed_dim,
                GpuWeightFormat::F32,
            )?),
        })
    };
    let blocks: Vec<GpuMiniMaxH3Block> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;
    let full_weight_bytes = blocks[0]
        .vram_bytes()
        .checked_mul(cfg.num_layers as u64)
        .context("minimax total VRAM estimate overflow")?;

    let hidden = dref.create_f32(&vec![0.05; seq_d]);
    let emb = dref.create_f32(&vec![0.1; cfg.adaln_embed_dim]);
    let inv_freq = dref.create_f32(&[0.01; 16]);
    let coords = dref.zeros_u32(seq_coords);
    let runner = GpuMiniMaxH3DitModel {
        device: dev.clone(),
        config: cfg.clone(),
        adaln_t_table: Vec::new(),
        condition_proj: make_linear(dref, 32, 32, GpuWeightFormat::F32)?,
        video_patch_proj: make_linear(dref, 32, 32, GpuWeightFormat::F32)?,
        rope_inv_freq: inv_freq,
        rope_inv_freq_len: 16,
        token_refiner_blocks: Vec::new(),
        token_refiner_final_norm: dref.create_f32(&vec![1.0; d]),
        blocks,
        final_norm: dref.create_f32(&vec![1.0; d]),
        final_adaln_proj: make_linear(dref, 32, 32, GpuWeightFormat::F32)?,
        final_video_out: make_linear(dref, 32, 32, GpuWeightFormat::F32)?,
    };

    for step in 0..params.warmup {
        for i in 0..cfg.num_layers {
            runner.run_block_gpu(
                &hidden,
                seq,
                &runner.blocks[(step * cfg.num_layers + i) % runner.blocks.len()],
                Some(&coords),
                Some(&emb),
                &scratch,
            );
        }
    }
    dref.sync()?;

    let start = Instant::now();
    for step in 0..params.steps {
        for i in 0..cfg.num_layers {
            runner.run_block_gpu(
                &hidden,
                seq,
                &runner.blocks[(step * cfg.num_layers + i) % runner.blocks.len()],
                Some(&coords),
                Some(&emb),
                &scratch,
            );
        }
    }
    dref.sync()?;
    let s_per_step = start.elapsed().as_secs_f64() / params.steps as f64;
    Ok(CellOutcome {
        s_per_step,
        weight_vram_bytes: full_weight_bytes,
        cold_pool_blocks: pool_blocks,
        fallback_reason: None,
    })
}

/// Measure TeaCacheController decision overhead and proxy skip rate on realistic
/// slowly-varying timestep modulation embeddings for flux3-klein's 15-step schedule.
fn teacache_proxy(hidden_size: usize) -> (f64, f64) {
    let total_steps = MediaModel::Flux3Klein.std_steps();
    let denom = (total_steps - 1) as f32;
    let fingerprints: Vec<Vec<f32>> = (0..total_steps)
        .map(|step| {
            let t = 1.0 - (step as f32) / denom;
            (0..hidden_size)
                .map(|c| {
                    let f = ((c % 64) as f32 + 1.0) * 0.05;
                    (t * 2.0 + f).sin() + 0.35 * (t * 0.9 - f).cos()
                })
                .collect()
        })
        .collect();
    let mut ctrl = TeaCacheController::new(TeaCacheConfig::balanced());
    let start = Instant::now();
    for (step_idx, fingerprint) in fingerprints.iter().enumerate() {
        if ctrl.decide(step_idx, total_steps, fingerprint) == TeaCacheDecision::Compute {
            ctrl.mark_residual_stored();
        }
    }
    let decision_ms = start.elapsed().as_secs_f64() * 1000.0;
    (ctrl.stats().skip_ratio() as f64, decision_ms)
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MediaBenchReport {
    schema_version: u32,
    device_name: String,
    backend: String,
    synthetic_weights: bool,
    resolution: u32,
    img_len: usize,
    txt_len: usize,
    steps_timed: usize,
    /// Warmup denoising steps executed per cell before timing.
    warmup: usize,
    results: Vec<MediaBenchRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MediaBenchRow {
    model: String,
    format: String,
    status: String,
    cold_pool_blocks: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    fallback_reason: Option<String>,
    s_per_step: Option<f64>,
    effective_tflops: Option<f64>,
    weight_vram_gib: f64,
    std_steps: usize,
    projected_full_gen_s: Option<f64>,
    /// Synthetic 15-step proxy, emitted only on successful flux3-klein cells.
    teacache_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacache_decision_ms: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacache_synthetic_proxy: Option<bool>,
    error: Option<String>,
}

fn cell_teacache_fields(
    model: MediaModel,
    status: &str,
    metrics: Option<(f64, f64)>,
) -> (Option<f64>, Option<f64>, Option<bool>) {
    if status != "ok" || model != MediaModel::Flux3Klein {
        return (None, None, None);
    }
    match metrics {
        Some((hit_rate, decision_ms)) => (Some(hit_rate), Some(decision_ms), Some(true)),
        None => (None, None, None),
    }
}

fn ensure_report_success(report: &MediaBenchReport) -> Result<()> {
    let ok_count = report
        .results
        .iter()
        .filter(|row| row.status == "ok")
        .count();
    let error_count = report
        .results
        .iter()
        .filter(|row| row.status == "error")
        .count();
    if error_count > 0 && ok_count == 0 {
        bail!("all {error_count} executed benchmark cells failed (0 succeeded)");
    }
    Ok(())
}

fn write_output_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| anyhow!("output path {} has no file name", path.display()))?;
    let tmp_path = path.with_file_name(format!(
        ".{}.tmp.{}",
        file_name.to_string_lossy(),
        std::process::id()
    ));
    let write_result = (|| -> Result<()> {
        let mut file = fs::File::create(&tmp_path)
            .with_context(|| format!("create temporary output {}", tmp_path.display()))?;
        file.write_all(text.as_bytes())
            .with_context(|| format!("write temporary output {}", tmp_path.display()))?;
        file.flush()
            .with_context(|| format!("flush temporary output {}", tmp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("sync temporary output {}", tmp_path.display()))?;
        drop(file);
        fs::rename(&tmp_path, path).with_context(|| {
            format!(
                "replace {} with temporary output {}",
                path.display(),
                tmp_path.display()
            )
        })?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result
}

pub(crate) fn cmd_bench_media(args: BenchMediaArgs, backend_arg: &str, json: bool) -> Result<()> {
    let models = parse_models(&args.models)?;
    let formats = parse_formats(&args.formats)?;
    let img_len =
        validate_measurement_params(args.resolution, args.txt_len, args.steps, args.warmup)?;
    validate_max_weight_gib(args.max_weight_gib)?;

    let pref = BackendPreference::parse(backend_arg)?;
    let dev = Arc::new(Device::init(pref).context("failed to initialize CubeCL UMA device")?);
    let params = BenchParams {
        resolution: args.resolution,
        img_len,
        txt_len: args.txt_len,
        steps: args.steps,
        warmup: args.warmup,
    };
    let teacache_metrics = if args.teacache {
        let cfg = Flux3KleinConfig::f3_image_small();
        Some(teacache_proxy(cfg.hidden_size))
    } else {
        None
    };

    let mut results = Vec::with_capacity(models.len() * formats.len());
    for model in &models {
        let std_steps = model.std_steps();
        let step_flops = estimate_step_flops(*model, img_len, args.txt_len)?;
        for format in &formats {
            let estimated_gib = bytes_to_gib(estimate_full_weight_bytes(*model, *format)?);
            if let Some(cap) = args.max_weight_gib
                && estimated_gib > cap
            {
                let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                    cell_teacache_fields(*model, "skipped_budget", teacache_metrics);
                results.push(MediaBenchRow {
                    model: model.name().to_owned(),
                    format: format.name().to_owned(),
                    status: "skipped_budget".to_owned(),
                    cold_pool_blocks: 0,
                    fallback_reason: None,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: estimated_gib,
                    std_steps,
                    projected_full_gen_s: None,
                    teacache_hit_rate,
                    teacache_decision_ms,
                    teacache_synthetic_proxy,
                    error: None,
                });
                continue;
            }
            match run_cell_with_fallback(&dev, *model, *format, &params) {
                Ok(outcome) => {
                    let eff_tflops = step_flops / (outcome.s_per_step * 1e12);
                    let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                        cell_teacache_fields(*model, "ok", teacache_metrics);
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "ok".to_owned(),
                        cold_pool_blocks: outcome.cold_pool_blocks,
                        fallback_reason: outcome.fallback_reason,
                        s_per_step: Some(outcome.s_per_step),
                        effective_tflops: Some(eff_tflops),
                        weight_vram_gib: bytes_to_gib(outcome.weight_vram_bytes),
                        std_steps,
                        projected_full_gen_s: Some(outcome.s_per_step * std_steps as f64),
                        teacache_hit_rate,
                        teacache_decision_ms,
                        teacache_synthetic_proxy,
                        error: None,
                    });
                }
                Err(failure) => {
                    let (teacache_hit_rate, teacache_decision_ms, teacache_synthetic_proxy) =
                        cell_teacache_fields(*model, "error", teacache_metrics);
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "error".to_owned(),
                        cold_pool_blocks: 0,
                        fallback_reason: failure.fallback_reason,
                        s_per_step: None,
                        effective_tflops: None,
                        weight_vram_gib: estimated_gib,
                        std_steps,
                        projected_full_gen_s: None,
                        teacache_hit_rate,
                        teacache_decision_ms,
                        teacache_synthetic_proxy,
                        error: Some(failure.error),
                    });
                }
            }
        }
    }

    let report = MediaBenchReport {
        schema_version: SCHEMA_VERSION,
        device_name: dev.profile.name.clone(),
        backend: dev.profile.backend_name.clone(),
        synthetic_weights: true,
        resolution: args.resolution,
        img_len,
        txt_len: args.txt_len,
        steps_timed: args.steps,
        warmup: args.warmup,
        results,
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    if let Some(path) = &args.output {
        let mut text = serde_json::to_string_pretty(&report)?;
        text.push('\n');
        write_output_atomic(path, &text)?;
    }
    if !json {
        print_human_report(&report, teacache_metrics);
    }
    ensure_report_success(&report)?;
    Ok(())
}

fn print_human_report(report: &MediaBenchReport, teacache: Option<(f64, f64)>) {
    println!(
        "Diffusion media bench ({}) on {} [synthetic weights]",
        report.backend, report.device_name
    );
    println!(
        "resolution={}px grid={}x{} img_len={} txt_len={} timed_steps={} warmup={}",
        report.resolution,
        report.resolution / 16,
        report.resolution / 16,
        report.img_len,
        report.txt_len,
        report.steps_timed,
        report.warmup
    );
    if let Some((hit_rate, decision_ms)) = teacache {
        println!(
            "TeaCache (flux3-klein balanced, 15-step synthetic proxy): skip_rate={:.1}% decision_overhead={:.4} ms",
            hit_rate * 100.0,
            decision_ms
        );
    }
    println!(
        "{:<12} {:<6} {:<15} {:>5} {:>10} {:>10} {:>11} {:>12} {:>9}",
        "MODEL",
        "FORMAT",
        "STATUS",
        "POOL",
        "S/STEP",
        "TFLOPS",
        "WEIGHT_GIB",
        "FULL_GEN_S",
        "TC_HIT"
    );
    for row in &report.results {
        let s_per_step = row
            .s_per_step
            .map(|v| format!("{v:.4}"))
            .unwrap_or_else(|| "-".to_owned());
        let tflops = row
            .effective_tflops
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_owned());
        let full_gen = row
            .projected_full_gen_s
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_owned());
        let tc_hit = row
            .teacache_hit_rate
            .map(|v| format!("{:.1}%", v * 100.0))
            .unwrap_or_else(|| "-".to_owned());
        println!(
            "{:<12} {:<6} {:<15} {:>5} {:>10} {:>10} {:>11.2} {:>12} {:>9}",
            row.model,
            row.format,
            row.status,
            row.cold_pool_blocks,
            s_per_step,
            tflops,
            row.weight_vram_gib,
            full_gen,
            tc_hit
        );
    }
    for row in &report.results {
        if let Some(error) = &row.error {
            println!("error {}/{}: {error}", row.model, row.format);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::{BenchAction, Cli, Commands};
    use clap::Parser;

    fn parse_media(cli: &Cli) -> &BenchMediaArgs {
        let Some(Commands::Bench { action }) = &cli.command else {
            panic!("expected bench command");
        };
        let BenchAction::Media(args) = action.as_ref() else {
            panic!("expected bench media action");
        };
        args
    }

    #[test]
    fn parse_models_and_formats_filters() {
        assert_eq!(
            parse_models("flux3-klein").unwrap(),
            vec![MediaModel::Flux3Klein]
        );
        assert_eq!(
            parse_models("flux3,flux3-klein").unwrap(),
            vec![MediaModel::Flux3Klein]
        );
        assert_eq!(
            parse_models("all").unwrap(),
            vec![
                MediaModel::Flux3Klein,
                MediaModel::Krea2Turbo,
                MediaModel::MinimaxH3
            ]
        );
        assert_eq!(
            parse_models("krea2,minimax-h3,krea2-turbo").unwrap(),
            vec![MediaModel::Krea2Turbo, MediaModel::MinimaxH3]
        );
        assert!(parse_models("").is_err());
        assert!(parse_models("flux3-klein,bogus").is_err());

        assert_eq!(
            parse_formats("bf16,int8,fp8").unwrap(),
            vec![BenchFormat::Bf16, BenchFormat::Int8, BenchFormat::Fp8]
        );
        assert_eq!(
            parse_formats("fp8,fp8,fp8e4m3").unwrap(),
            vec![BenchFormat::Fp8]
        );
        assert_eq!(
            parse_formats("all").unwrap(),
            vec![BenchFormat::Bf16, BenchFormat::Int8, BenchFormat::Fp8]
        );
        assert!(parse_formats("").is_err());
        assert!(parse_formats("int4").is_err());
    }

    #[test]
    fn resolution_validation_rejects_bad_sizes() {
        assert!(validate_resolution(0).is_err());
        assert!(validate_resolution(15).is_err());
        assert!(validate_resolution(100).is_err());
        assert!(validate_resolution(500).is_err());
        assert_eq!(validate_resolution(256).unwrap(), 256);
        assert_eq!(validate_resolution(512).unwrap(), 1024);
        assert_eq!(validate_resolution(1024).unwrap(), 4096);
    }

    #[test]
    fn cli_parses_bench_media_and_diffusion_alias() {
        let media = Cli::try_parse_from(["dubu", "bench", "media"]).unwrap();
        let args = parse_media(&media);
        assert_eq!(args.models, "flux3-klein,krea2-turbo");
        assert_eq!(args.formats, "bf16,int8,fp8");
        assert_eq!(args.resolution, 512);
        assert_eq!(args.txt_len, 256);
        assert_eq!(args.steps, 2);
        assert_eq!(args.warmup, 1);
        assert!(!args.teacache);
        assert!(args.max_weight_gib.is_none());
        assert!(args.output.is_none());

        let alias = Cli::try_parse_from([
            "dubu",
            "bench",
            "diffusion",
            "--models",
            "all",
            "--formats",
            "fp8,int8",
            "--resolution",
            "1024",
            "--txt-len",
            "128",
            "--steps",
            "3",
            "--warmup",
            "0",
            "--teacache",
            "--max-weight-gib",
            "16.5",
            "--output",
            "media.json",
        ])
        .unwrap();
        let args = parse_media(&alias);
        assert_eq!(args.models, "all");
        assert_eq!(args.formats, "fp8,int8");
        assert_eq!(args.resolution, 1024);
        assert_eq!(args.txt_len, 128);
        assert_eq!(args.steps, 3);
        assert_eq!(args.warmup, 0);
        assert!(args.teacache);
        assert_eq!(args.max_weight_gib, Some(16.5));
        assert_eq!(args.output, Some(PathBuf::from("media.json")));
    }

    #[test]
    fn report_json_roundtrips_with_skipped_and_error_rows() {
        let report = MediaBenchReport {
            schema_version: SCHEMA_VERSION,
            device_name: "Test GPU".to_owned(),
            backend: "wgpu".to_owned(),
            synthetic_weights: true,
            resolution: 512,
            img_len: 1024,
            txt_len: 256,
            steps_timed: 2,
            warmup: 1,
            results: vec![
                MediaBenchRow {
                    model: "flux3-klein".to_owned(),
                    format: "bf16".to_owned(),
                    status: "ok".to_owned(),
                    cold_pool_blocks: 2,
                    fallback_reason: None,
                    s_per_step: Some(1.25),
                    effective_tflops: Some(9.5),
                    weight_vram_gib: 12.5,
                    std_steps: 15,
                    projected_full_gen_s: Some(18.75),
                    teacache_hit_rate: Some(0.4),
                    teacache_decision_ms: Some(0.05),
                    teacache_synthetic_proxy: Some(true),
                    error: None,
                },
                MediaBenchRow {
                    model: "minimax-h3".to_owned(),
                    format: "bf16".to_owned(),
                    status: "skipped_budget".to_owned(),
                    cold_pool_blocks: 0,
                    fallback_reason: None,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: 38.5,
                    std_steps: 6,
                    projected_full_gen_s: None,
                    teacache_hit_rate: None,
                    teacache_decision_ms: None,
                    teacache_synthetic_proxy: None,
                    error: None,
                },
                MediaBenchRow {
                    model: "krea2-turbo".to_owned(),
                    format: "fp8".to_owned(),
                    status: "error".to_owned(),
                    cold_pool_blocks: 0,
                    fallback_reason: Some("synthetic fallback".to_owned()),
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: 24.0,
                    std_steps: 8,
                    projected_full_gen_s: None,
                    teacache_hit_rate: None,
                    teacache_decision_ms: None,
                    teacache_synthetic_proxy: None,
                    error: Some("synthetic allocation failure".to_owned()),
                },
            ],
        };
        let text = serde_json::to_string(&report).unwrap();
        let parsed: MediaBenchReport = serde_json::from_str(&text).unwrap();
        assert_eq!(report, parsed);

        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(value["schema_version"], SCHEMA_VERSION);
        assert_eq!(value["synthetic_weights"], true);
        assert_eq!(value["results"][1]["status"], "skipped_budget");
        assert!(value["results"][1]["s_per_step"].is_null());
        assert_eq!(value["results"][2]["status"], "error");
        assert_eq!(value["results"][2]["error"], "synthetic allocation failure");
        assert_eq!(
            value["results"][0]["teacache_synthetic_proxy"],
            serde_json::json!(true)
        );
        assert!(value["results"][1].get("fallback_reason").is_none());
        assert_eq!(value["results"][2]["fallback_reason"], "synthetic fallback");
    }

    #[test]
    fn tflops_estimate_scales_with_resolution() {
        let f1024 = estimate_step_flops(MediaModel::Flux3Klein, 4096, 256).unwrap() / 1e12;
        let f512 = estimate_step_flops(MediaModel::Flux3Klein, 1024, 256).unwrap() / 1e12;
        let f256 = estimate_step_flops(MediaModel::Flux3Klein, 256, 256).unwrap() / 1e12;
        assert!((f1024 - 42.919).abs() < 0.01, "flux3 1024 TFLOP={f1024}");
        assert!(f1024 > f512 && f512 > f256 && f256 > 0.0);

        let k1024 = estimate_step_flops(MediaModel::Krea2Turbo, 4096, 256).unwrap() / 1e12;
        assert!((k1024 - 118.831).abs() < 0.05, "krea2 1024 TFLOP={k1024}");

        let m1024 = estimate_step_flops(MediaModel::MinimaxH3, 4096, 256).unwrap() / 1e12;
        assert!((m1024 - 194.86).abs() < 0.05, "minimax 1024 TFLOP={m1024}");
    }

    #[test]
    fn dimension_bounds_and_checked_math_reject_overflow() {
        assert_eq!(
            validate_measurement_params(4096, 4096, 1024, 64).unwrap(),
            65536
        );
        assert!(validate_resolution(4112).is_err());
        assert!(validate_resolution(10000).is_err());
        assert!(validate_measurement_params(512, usize::MAX, 1, 0).is_err());
        assert!(validate_measurement_params(512, 4097, 1, 0).is_err());
        assert!(validate_measurement_params(512, 0, 1, 0).is_err());
        assert!(validate_measurement_params(512, 256, 0, 0).is_err());
        assert!(validate_measurement_params(512, 256, 1025, 0).is_err());
        assert!(validate_measurement_params(512, 256, 1, 65).is_err());

        assert!(checked_elems(usize::MAX, 2, "test elements").is_err());
        assert!(checked_usize_add(usize::MAX, 1, "test add").is_err());
        assert!(checked_u64_mul(u64::MAX, 2, "test bytes").is_err());
        assert!(checked_u64_add(u64::MAX, 1, "test bytes").is_err());
    }

    #[test]
    fn non_finite_and_negative_budget_rejected() {
        assert!(validate_max_weight_gib(None).is_ok());
        assert!(validate_max_weight_gib(Some(0.0)).is_ok());
        assert!(validate_max_weight_gib(Some(16.5)).is_ok());
        assert!(validate_max_weight_gib(Some(f64::NAN)).is_err());
        assert!(validate_max_weight_gib(Some(f64::INFINITY)).is_err());
        assert!(validate_max_weight_gib(Some(f64::NEG_INFINITY)).is_err());
        assert!(validate_max_weight_gib(Some(-1.0)).is_err());
    }

    #[test]
    fn exit_error_when_all_executed_cells_fail() {
        let row = |status: &str| MediaBenchRow {
            model: "flux3-klein".to_owned(),
            format: "bf16".to_owned(),
            status: status.to_owned(),
            cold_pool_blocks: 0,
            fallback_reason: None,
            s_per_step: None,
            effective_tflops: None,
            weight_vram_gib: 12.0,
            std_steps: 15,
            projected_full_gen_s: None,
            teacache_hit_rate: None,
            teacache_decision_ms: None,
            teacache_synthetic_proxy: None,
            error: (status == "error").then(|| "synthetic failure".to_owned()),
        };
        let report = |rows: Vec<MediaBenchRow>| MediaBenchReport {
            schema_version: SCHEMA_VERSION,
            device_name: "Test GPU".to_owned(),
            backend: "wgpu".to_owned(),
            synthetic_weights: true,
            resolution: 512,
            img_len: 1024,
            txt_len: 256,
            steps_timed: 2,
            warmup: 1,
            results: rows,
        };

        assert!(ensure_report_success(&report(vec![row("error")])).is_err());
        assert!(ensure_report_success(&report(vec![row("error"), row("error")])).is_err());
        assert!(ensure_report_success(&report(vec![row("error"), row("skipped_budget")])).is_err());
        assert!(ensure_report_success(&report(vec![row("error"), row("ok")])).is_ok());
        assert!(ensure_report_success(&report(vec![row("skipped_budget")])).is_ok());
    }

    #[test]
    fn fallback_classifier_only_retries_alloc_errors() {
        for message in [
            "allocation failed",
            "device allocation error",
            "out of memory while uploading",
            "CUDA OOM",
            "insufficient memory for buffer",
            "buffer size exceeds limit",
            "VRAM exhausted",
        ] {
            assert!(
                is_alloc_or_oom_error(message),
                "expected alloc/OOM classification for {message:?}"
            );
        }
        for message in [
            "shape mismatch",
            "invalid argument",
            "kernel compilation failed",
            "device lost",
            "panic: arithmetic overflow",
        ] {
            assert!(
                !is_alloc_or_oom_error(message),
                "unexpected alloc/OOM classification for {message:?}"
            );
        }
    }

    #[test]
    fn minimax_adaln_budgeted_at_f32_bytes() {
        let cfg = MiniMaxH3DitConfig::image_33b();
        let d = cfg.hidden_size as u64;
        let attn_dim = (cfg.num_heads * cfg.head_dim) as u64;
        let mlp = cfg.mlp_hidden as u64;
        let layers = cfg.num_layers as u64;
        let dense = 3 * attn_dim * d + d * attn_dim + 2 * mlp * d + d * mlp;
        let dense_out_rows = 3 * attn_dim + d + 2 * mlp + d;
        let norm_elems = 2 * d + 2 * cfg.head_dim as u64;
        let adaln_elems = 6 * d * cfg.adaln_embed_dim as u64;
        let linear_only_1b = dense * layers;

        let int8 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Int8).unwrap();
        let fp8 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Fp8).unwrap();
        let bf16 = estimate_full_weight_bytes(MediaModel::MinimaxH3, BenchFormat::Bf16).unwrap();
        assert_eq!(int8, fp8);
        assert!(int8 > linear_only_1b);
        let expected_int8 =
            (dense + 4 * dense_out_rows + 4 * norm_elems + 4 * adaln_elems) * layers;
        assert_eq!(int8, expected_int8);
        let expected_bf16 = (2 * dense + 4 * norm_elems + 4 * adaln_elems) * layers;
        assert_eq!(bf16, expected_bf16);
    }

    #[test]
    fn teacache_suppressed_on_skipped_or_failed_cells_and_labeled_proxy() {
        let metrics = Some((0.4, 0.05));
        assert_eq!(
            cell_teacache_fields(MediaModel::Flux3Klein, "ok", metrics),
            (Some(0.4), Some(0.05), Some(true))
        );
        assert_eq!(
            cell_teacache_fields(MediaModel::Flux3Klein, "skipped_budget", metrics),
            (None, None, None)
        );
        assert_eq!(
            cell_teacache_fields(MediaModel::Flux3Klein, "error", metrics),
            (None, None, None)
        );
        assert_eq!(
            cell_teacache_fields(MediaModel::Krea2Turbo, "ok", metrics),
            (None, None, None)
        );
        assert_eq!(
            cell_teacache_fields(MediaModel::MinimaxH3, "ok", metrics),
            (None, None, None)
        );
        assert_eq!(
            cell_teacache_fields(MediaModel::Flux3Klein, "ok", None),
            (None, None, None)
        );

        let (hit, ms, proxy) = cell_teacache_fields(MediaModel::Flux3Klein, "ok", metrics);
        let row = MediaBenchRow {
            model: "flux3-klein".to_owned(),
            format: "int8".to_owned(),
            status: "ok".to_owned(),
            cold_pool_blocks: 1,
            fallback_reason: Some("cold-pool fallback 2->1".to_owned()),
            s_per_step: Some(1.0),
            effective_tflops: Some(10.0),
            weight_vram_gib: 10.0,
            std_steps: 15,
            projected_full_gen_s: Some(15.0),
            teacache_hit_rate: hit,
            teacache_decision_ms: ms,
            teacache_synthetic_proxy: proxy,
            error: None,
        };
        let value = serde_json::to_value(&row).unwrap();
        assert_eq!(value["teacache_synthetic_proxy"], true);
        assert_eq!(value["teacache_hit_rate"], 0.4);
        assert_eq!(value["fallback_reason"], "cold-pool fallback 2->1");
    }

    #[test]
    fn atomic_output_write_replaces_target_cleanly() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "dubu-bench-media-atomic-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("report.json");
        fs::write(&target, "old-content").unwrap();
        write_output_atomic(&target, "{\"ok\":true}\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "{\"ok\":true}\n");
        let leftovers: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "report.json")
            .collect();
        assert!(leftovers.is_empty(), "unexpected temp files: {leftovers:?}");
        let _ = fs::remove_dir_all(&dir);
    }
}
