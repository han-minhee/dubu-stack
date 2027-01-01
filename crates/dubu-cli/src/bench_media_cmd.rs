use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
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

#[derive(Args, Clone, Debug)]
pub(crate) struct BenchMediaArgs {
    /// Comma-separated diffusion models: flux3-klein, krea2-turbo, minimax-h3, or all
    #[arg(long, default_value = "flux3-klein,krea2-turbo")]
    pub models: String,
    /// Comma-separated weight formats: bf16, int8 (W8A8 convrot G=256), fp8 (E4M3 scaled)
    #[arg(long, default_value = "bf16,int8,fp8")]
    pub formats: String,
    /// Square pixel resolution for the latent grid (positive multiple of 16)
    #[arg(long, default_value_t = 512)]
    pub resolution: u32,
    /// Text conditioning token count
    #[arg(long, default_value_t = 256)]
    pub txt_len: usize,
    /// Timed denoising steps per benchmark cell
    #[arg(long, default_value_t = 2)]
    pub steps: usize,
    /// Warmup steps per benchmark cell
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
        px.is_multiple_of(16),
        "resolution ({px}) must be a multiple of 16"
    );
    let grid = px / 16;
    grid.checked_mul(grid)
        .context("latent grid element count overflow")
}

fn estimate_step_flops(model: MediaModel, img_len: usize, txt_len: usize) -> f64 {
    let img = img_len as f64;
    let txt = txt_len as f64;
    match model {
        MediaModel::Flux3Klein => {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size as f64;
            let mlp = cfg.mlp_hidden as f64;
            let params = 4.0 * d * d + 3.0 * mlp * d;
            let total = img + txt;
            let blocks = (cfg.dual_depth + cfg.single_depth) as f64;
            2.0 * blocks * total * params + 4.0 * blocks * total * total * d
        }
        MediaModel::Krea2Turbo => {
            let cfg = Krea2TurboConfig::krea2_turbo_bf16();
            let d = cfg.hidden_size as f64;
            let kv_d = cfg.kv_dim() as f64;
            let mlp = cfg.mlp_hidden as f64;
            let params = 3.0 * d * d + 2.0 * kv_d * d + 3.0 * mlp * d;
            let seq = img + txt;
            let blocks = cfg.num_blocks as f64;
            2.0 * blocks * seq * params + 4.0 * blocks * seq * seq * d
        }
        MediaModel::MinimaxH3 => {
            let cfg = MiniMaxH3DitConfig::image_33b();
            let d = cfg.hidden_size as f64;
            let attn_dim = (cfg.num_heads * cfg.head_dim) as f64;
            let mlp = cfg.mlp_hidden as f64;
            let params = 3.0 * attn_dim * d + d * attn_dim + 2.0 * mlp * d + d * mlp;
            let seq = img + txt;
            let layers = cfg.num_layers as f64;
            2.0 * layers * seq * params + 4.0 * layers * seq * seq * attn_dim
        }
    }
}

fn estimate_full_weight_bytes(model: MediaModel, format: BenchFormat) -> u64 {
    let (params, out_rows, norm_elems, blocks) = match model {
        MediaModel::Flux3Klein => {
            let cfg = Flux3KleinConfig::f3_image_small();
            let d = cfg.hidden_size as u64;
            let mlp = cfg.mlp_hidden as u64;
            (
                4 * d * d + 3 * mlp * d,
                5 * d + 2 * mlp,
                2 * cfg.head_dim as u64,
                (2 * cfg.dual_depth + cfg.single_depth) as u64,
            )
        }
        MediaModel::Krea2Turbo => {
            let cfg = Krea2TurboConfig::krea2_turbo_bf16();
            let d = cfg.hidden_size as u64;
            let kv_d = cfg.kv_dim() as u64;
            let mlp = cfg.mlp_hidden as u64;
            (
                3 * d * d + 2 * kv_d * d + 3 * mlp * d,
                4 * d + 2 * kv_d + 2 * mlp,
                8 * d + 2 * cfg.head_dim as u64,
                cfg.num_blocks as u64,
            )
        }
        MediaModel::MinimaxH3 => {
            let cfg = MiniMaxH3DitConfig::image_33b();
            let d = cfg.hidden_size as u64;
            let attn_dim = (cfg.num_heads * cfg.head_dim) as u64;
            let mlp = cfg.mlp_hidden as u64;
            let adaln_embed = cfg.adaln_embed_dim as u64;
            (
                3 * attn_dim * d + d * attn_dim + 2 * mlp * d + d * mlp + 6 * d * adaln_embed,
                3 * attn_dim + d + 2 * mlp + d + 6 * d,
                2 * d + 2 * cfg.head_dim as u64,
                cfg.num_layers as u64,
            )
        }
    };
    let per_block = match format {
        BenchFormat::Bf16 => params * 2 + norm_elems * 4,
        BenchFormat::Int8 | BenchFormat::Fp8 => params + out_rows * 4 + norm_elems * 4,
    };
    per_block * blocks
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
) -> std::result::Result<CellOutcome, String> {
    let mut last_error = String::new();
    for pool_blocks in [2usize, 1usize] {
        match catch_unwind(AssertUnwindSafe(|| {
            run_cell_attempt(dev, model, format, params, pool_blocks)
        })) {
            Ok(Ok(outcome)) => return Ok(outcome),
            Ok(Err(err)) => last_error = format!("{err:#}"),
            Err(payload) => last_error = panic_message(payload.as_ref()),
        }
    }
    Err(last_error)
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
    let total = img_len + txt_len;
    let grid = (params.resolution as usize) / 16;
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

    let make_block = || -> Result<GpuFlux3StreamBlock> {
        Ok(GpuFlux3StreamBlock {
            q_proj: make_linear(dref, d, d, format)?,
            k_proj: make_linear(dref, d, d, format)?,
            v_proj: make_linear(dref, d, d, format)?,
            attn_out: make_linear(dref, d, d, format)?,
            mlp_in: make_linear(dref, 2 * mlp, d, format)?,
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

    let full_weight_bytes = (dual_img[0].vram_bytes() + dual_txt[0].vram_bytes())
        * (cfg.dual_depth as u64)
        + single_pool[0].vram_bytes() * (cfg.single_depth as u64);

    let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), 2 * mlp);
    let img = dref.create_f32(&vec![0.05; img_len * d]);
    let txt = dref.create_f32(&vec![0.05; txt_len * d]);
    let joint = dref.create_f32(&vec![0.05; total * d]);
    let img_norm = dref.empty_f32(img_len * d);
    let txt_norm = dref.empty_f32(txt_len * d);
    let iq = dref.empty_f32(img_len * d);
    let ik = dref.empty_f32(img_len * d);
    let iv = dref.empty_f32(img_len * d);
    let iq_n = dref.empty_f32(img_len * d);
    let ik_n = dref.empty_f32(img_len * d);
    let tq = dref.empty_f32(txt_len * d);
    let tk = dref.empty_f32(txt_len * d);
    let tv = dref.empty_f32(txt_len * d);
    let tq_n = dref.empty_f32(txt_len * d);
    let tk_n = dref.empty_f32(txt_len * d);
    let jq = dref.empty_f32(total * d);
    let jk = dref.empty_f32(total * d);
    let jv = dref.empty_f32(total * d);
    let jq_n = dref.empty_f32(total * d);
    let jk_n = dref.empty_f32(total * d);
    let j_attn = dref.empty_f32(total * d);
    let j_norm = dref.empty_f32(total * d);
    let j_proj = dref.empty_f32(total * d);
    let j_mlp_in = dref.empty_f32(total * 2 * mlp);
    let j_mlp_act = dref.empty_f32(total * mlp);
    let j_mlp_out = dref.empty_f32(total * d);
    let mod_z = dref.zeros_f32(d);
    let mod_g = dref.create_f32(&vec![0.1; d]);
    let (cos_h, sin_h) =
        build_joint_2d_rope_tables(txt_len, grid, grid, cfg.head_dim, cfg.rope_theta);
    let cos_g = dref.create_f32(&cos_h);
    let sin_g = dref.create_f32(&sin_h);
    let half = cfg.head_dim / 2;
    let t_cos = cos_g.slice_elems(0, txt_len * half);
    let t_sin = sin_g.slice_elems(0, txt_len * half);
    let i_cos = cos_g.slice_elems(txt_len * half, img_len * half);
    let i_sin = sin_g.slice_elems(txt_len * half, img_len * half);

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
        add_inplace_gpu(dref, &j_proj, &j_mlp_out, total * d);
        residual_dual_stream_gated_add_gpu(
            dref, &joint, &mod_g, &mod_g, &j_proj, total, txt_len, d,
        );
    };

    for w in 0..params.warmup {
        run_dual(w);
        run_single(w);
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
    let seq = params.img_len + params.txt_len;
    let txt_len = params.txt_len;
    let grid = (params.resolution as usize) / 16;
    let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

    let make_block = || -> Result<GpuKrea2DitBlock> {
        Ok(GpuKrea2DitBlock {
            prenorm: dref.create_f32(&vec![1.0; d]),
            postnorm: dref.create_f32(&vec![1.0; d]),
            mod_lin: dref.zeros_f32(6 * d),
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
    let full_weight_bytes = blocks[0].vram_bytes() * (cfg.num_blocks as u64);

    let gemm = GpuGemmScratch::new(dref, seq, d.max(mlp), mlp.max(6 * d));
    let x = dref.create_f32(&vec![0.05; seq * d]);
    let x_norm = dref.empty_f32(seq * d);
    let q = dref.empty_f32(seq * d);
    let k = dref.empty_f32(seq * kv_d);
    let v = dref.empty_f32(seq * kv_d);
    let q_n = dref.empty_f32(seq * d);
    let k_n = dref.empty_f32(seq * kv_d);
    let ag = dref.empty_f32(seq * d);
    let attn = dref.empty_f32(seq * d);
    let attn_gated = dref.empty_f32(seq * d);
    let proj = dref.empty_f32(seq * d);
    let mlp_g = dref.empty_f32(seq * mlp);
    let mlp_u = dref.empty_f32(seq * mlp);
    let mlp_act = dref.empty_f32(seq * mlp);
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
        sigmoid_mul_chunked(dref, &attn, &ag, &attn_gated, seq * d);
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

    for w in 0..params.warmup {
        run_block(w);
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
    let attn_dim = cfg.num_heads * cfg.head_dim;
    let mlp = cfg.mlp_hidden;
    let seq = params.img_len + params.txt_len;

    let scratch = MiniMaxH3GpuScratch::new(dref, &cfg, seq);
    let make_block = || -> Result<GpuMiniMaxH3Block> {
        Ok(GpuMiniMaxH3Block {
            norm1: dref.create_f32(&vec![1.0; d]),
            norm2: dref.create_f32(&vec![1.0; d]),
            q_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            k_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            qkv_proj: make_linear(dref, 3 * attn_dim, d, format)?,
            out_proj: make_linear(dref, d, attn_dim, format)?,
            mlp_fc1: make_linear(dref, 2 * mlp, d, format)?,
            mlp_fc2: make_linear(dref, d, mlp, format)?,
            adaln_proj: Some(make_linear(
                dref,
                6 * d,
                cfg.adaln_embed_dim,
                GpuWeightFormat::F32,
            )?),
        })
    };
    let blocks: Vec<GpuMiniMaxH3Block> = (0..pool_blocks)
        .map(|_| make_block())
        .collect::<Result<Vec<_>>>()?;
    let full_weight_bytes = blocks[0].vram_bytes() * (cfg.num_layers as u64);

    let hidden = dref.create_f32(&vec![0.05; seq * d]);
    let emb = dref.create_f32(&vec![0.1; cfg.adaln_embed_dim]);
    let inv_freq = dref.create_f32(&[0.01; 16]);
    let coords = dref.zeros_u32(seq * 3);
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

    for w in 0..params.warmup {
        runner.run_block_gpu(
            &hidden,
            seq,
            &runner.blocks[w % runner.blocks.len()],
            Some(&coords),
            Some(&emb),
            &scratch,
        );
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
    warmup: usize,
    results: Vec<MediaBenchRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct MediaBenchRow {
    model: String,
    format: String,
    status: String,
    cold_pool_blocks: usize,
    s_per_step: Option<f64>,
    effective_tflops: Option<f64>,
    weight_vram_gib: f64,
    std_steps: usize,
    projected_full_gen_s: Option<f64>,
    teacache_hit_rate: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    teacache_decision_ms: Option<f64>,
    error: Option<String>,
}

pub(crate) fn cmd_bench_media(args: BenchMediaArgs, backend_arg: &str, json: bool) -> Result<()> {
    let models = parse_models(&args.models)?;
    let formats = parse_formats(&args.formats)?;
    let img_len = validate_resolution(args.resolution)?;
    ensure!(args.steps >= 1, "--steps must be >= 1");
    ensure!(args.txt_len >= 1, "--txt-len must be >= 1");
    if let Some(cap) = args.max_weight_gib {
        ensure!(
            cap.is_finite() && cap >= 0.0,
            "--max-weight-gib must be finite and >= 0"
        );
    }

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
        let step_flops = estimate_step_flops(*model, img_len, args.txt_len);
        let (teacache_hit_rate, teacache_decision_ms) = if *model == MediaModel::Flux3Klein {
            match teacache_metrics {
                Some((hit_rate, decision_ms)) => (Some(hit_rate), Some(decision_ms)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        for format in &formats {
            let estimated_gib = bytes_to_gib(estimate_full_weight_bytes(*model, *format));
            if let Some(cap) = args.max_weight_gib
                && estimated_gib > cap
            {
                results.push(MediaBenchRow {
                    model: model.name().to_owned(),
                    format: format.name().to_owned(),
                    status: "skipped_budget".to_owned(),
                    cold_pool_blocks: 0,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: estimated_gib,
                    std_steps,
                    projected_full_gen_s: None,
                    teacache_hit_rate,
                    teacache_decision_ms,
                    error: None,
                });
                continue;
            }
            match run_cell_with_fallback(&dev, *model, *format, &params) {
                Ok(outcome) => {
                    let eff_tflops = step_flops / (outcome.s_per_step * 1e12);
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "ok".to_owned(),
                        cold_pool_blocks: outcome.cold_pool_blocks,
                        s_per_step: Some(outcome.s_per_step),
                        effective_tflops: Some(eff_tflops),
                        weight_vram_gib: bytes_to_gib(outcome.weight_vram_bytes),
                        std_steps,
                        projected_full_gen_s: Some(outcome.s_per_step * std_steps as f64),
                        teacache_hit_rate,
                        teacache_decision_ms,
                        error: None,
                    });
                }
                Err(error) => {
                    results.push(MediaBenchRow {
                        model: model.name().to_owned(),
                        format: format.name().to_owned(),
                        status: "error".to_owned(),
                        cold_pool_blocks: 0,
                        s_per_step: None,
                        effective_tflops: None,
                        weight_vram_gib: estimated_gib,
                        std_steps,
                        projected_full_gen_s: None,
                        teacache_hit_rate,
                        teacache_decision_ms,
                        error: Some(error),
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
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create output directory {}", parent.display()))?;
        }
        let mut text = serde_json::to_string_pretty(&report)?;
        text.push('\n');
        fs::write(path, text).with_context(|| format!("write {}", path.display()))?;
    }
    if !json {
        print_human_report(&report, teacache_metrics);
    }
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
            "TeaCache (flux3-klein balanced, 15-step proxy): skip_rate={:.1}% decision_overhead={:.4} ms",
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
                    s_per_step: Some(1.25),
                    effective_tflops: Some(9.5),
                    weight_vram_gib: 12.5,
                    std_steps: 15,
                    projected_full_gen_s: Some(18.75),
                    teacache_hit_rate: Some(0.4),
                    teacache_decision_ms: Some(0.05),
                    error: None,
                },
                MediaBenchRow {
                    model: "minimax-h3".to_owned(),
                    format: "bf16".to_owned(),
                    status: "skipped_budget".to_owned(),
                    cold_pool_blocks: 0,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: 38.5,
                    std_steps: 6,
                    projected_full_gen_s: None,
                    teacache_hit_rate: None,
                    teacache_decision_ms: None,
                    error: None,
                },
                MediaBenchRow {
                    model: "krea2-turbo".to_owned(),
                    format: "fp8".to_owned(),
                    status: "error".to_owned(),
                    cold_pool_blocks: 0,
                    s_per_step: None,
                    effective_tflops: None,
                    weight_vram_gib: 24.0,
                    std_steps: 8,
                    projected_full_gen_s: None,
                    teacache_hit_rate: None,
                    teacache_decision_ms: None,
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
    }

    #[test]
    fn tflops_estimate_scales_with_resolution() {
        let f1024 = estimate_step_flops(MediaModel::Flux3Klein, 4096, 256) / 1e12;
        let f512 = estimate_step_flops(MediaModel::Flux3Klein, 1024, 256) / 1e12;
        let f256 = estimate_step_flops(MediaModel::Flux3Klein, 256, 256) / 1e12;
        assert!((f1024 - 42.919).abs() < 0.01, "flux3 1024 TFLOP={f1024}");
        assert!(f1024 > f512 && f512 > f256 && f256 > 0.0);

        let k1024 = estimate_step_flops(MediaModel::Krea2Turbo, 4096, 256) / 1e12;
        assert!((k1024 - 118.831).abs() < 0.05, "krea2 1024 TFLOP={k1024}");

        let m1024 = estimate_step_flops(MediaModel::MinimaxH3, 4096, 256) / 1e12;
        assert!((m1024 - 194.86).abs() < 0.05, "minimax 1024 TFLOP={m1024}");
    }
}
