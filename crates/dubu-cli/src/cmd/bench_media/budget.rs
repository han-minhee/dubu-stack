//! Model/format parsing, input validation, and checked FLOP/VRAM budget math.

use anyhow::{Context, Result, bail, ensure};
use dubu_models::models::diffusion::flux3_klein::Flux3KleinConfig;
use dubu_models::models::diffusion::gpu_ops::GpuWeightFormat;
use dubu_models::models::diffusion::krea2_turbo::Krea2TurboConfig;
use dubu_models::models::diffusion::minimax_h3::MiniMaxH3DitConfig;

pub(super) const GIB_BYTES: f64 = 1024.0 * 1024.0 * 1024.0;
pub(super) const MAX_RESOLUTION: u32 = 4096;
pub(super) const MAX_TXT_LEN: usize = 4096;
pub(super) const MAX_STEPS: usize = 1024;
pub(super) const MAX_WARMUP: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MediaModel {
    Flux3Klein,
    Krea2Turbo,
    MinimaxH3,
}

impl MediaModel {
    pub(super) const ALL: [Self; 3] = [Self::Flux3Klein, Self::Krea2Turbo, Self::MinimaxH3];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Flux3Klein => "flux3-klein",
            Self::Krea2Turbo => "krea2-turbo",
            Self::MinimaxH3 => "minimax-h3",
        }
    }

    pub(super) fn std_steps(self) -> usize {
        match self {
            Self::Flux3Klein => 15,
            Self::Krea2Turbo => 8,
            Self::MinimaxH3 => 6,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BenchFormat {
    Bf16,
    Int8,
    Fp8,
}

impl BenchFormat {
    pub(super) const ALL: [Self; 3] = [Self::Bf16, Self::Int8, Self::Fp8];

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Fp8 => "fp8",
        }
    }

    pub(super) fn weight_format(self) -> GpuWeightFormat {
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

pub(super) fn parse_models(csv: &str) -> Result<Vec<MediaModel>> {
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

pub(super) fn parse_formats(csv: &str) -> Result<Vec<BenchFormat>> {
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

pub(super) fn validate_resolution(resolution: u32) -> Result<usize> {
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

pub(super) fn validate_measurement_params(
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

pub(super) fn validate_max_weight_gib(cap: Option<f64>) -> Result<()> {
    if let Some(cap) = cap {
        ensure!(
            cap.is_finite() && cap >= 0.0,
            "--max-weight-gib must be finite and >= 0"
        );
    }
    Ok(())
}

pub(super) fn checked_usize_mul(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

pub(super) fn checked_usize_add(a: usize, b: usize, what: &str) -> Result<usize> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

pub(super) fn checked_elems(rows: usize, cols: usize, what: &str) -> Result<usize> {
    checked_usize_mul(rows, cols, what)
}

fn checked_u128_mul(a: u128, b: u128, what: &str) -> Result<u128> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

fn checked_u128_add(a: u128, b: u128, what: &str) -> Result<u128> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

pub(super) fn checked_u64_mul(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_mul(b).with_context(|| format!("{what} overflow"))
}

pub(super) fn checked_u64_add(a: u64, b: u64, what: &str) -> Result<u64> {
    a.checked_add(b).with_context(|| format!("{what} overflow"))
}

pub(super) fn estimate_step_flops(
    model: MediaModel,
    img_len: usize,
    txt_len: usize,
) -> Result<f64> {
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

pub(super) fn estimate_full_weight_bytes(model: MediaModel, format: BenchFormat) -> Result<u64> {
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

pub(super) fn is_alloc_or_oom_error(message: &str) -> bool {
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

pub(super) fn bytes_to_gib(bytes: u64) -> f64 {
    bytes as f64 / GIB_BYTES
}
