//! Synthetic diffusion DiT block benchmark cells and TeaCache proxy probe.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use dubu_kernels::kernels::{Device, norm};
use dubu_models::models::diffusion::flux3_klein::{Flux3KleinConfig, GpuFlux3StreamBlock};
use dubu_models::models::diffusion::gpu_ops::{
    GpuGemmScratch, GpuLinear, GpuWeightFormat, add_inplace_gpu, bidirectional_attention_gpu,
    build_joint_2d_rope_tables, concat_rows_gpu, forward_shared_input, forward_swiglu_pair,
    layer_norm_dual_stream_modulate_gpu, residual_dual_stream_gated_add_gpu, rms_norm_modulate_gpu,
    rms_norm_rotary_tables_inplace_gpu, sigmoid_mul_chunked, split_gate_up_swiglu_gpu,
    split_rows_gpu,
};
use dubu_models::models::diffusion::krea2_turbo::{GpuKrea2DitBlock, Krea2TurboConfig};
use dubu_models::models::diffusion::minimax_h3::MiniMaxH3DitConfig;
use dubu_models::models::diffusion::minimax_h3_gpu::{
    GpuMiniMaxH3Block, GpuMiniMaxH3DitModel, MiniMaxH3GpuScratch,
};
use dubu_models::models::diffusion::teacache::{
    TeaCacheConfig, TeaCacheController, TeaCacheDecision,
};

use super::budget::{
    BenchFormat, MediaModel, checked_elems, checked_usize_add, checked_usize_mul,
    is_alloc_or_oom_error,
};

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

pub(super) struct BenchParams {
    pub(super) resolution: u32,
    pub(super) img_len: usize,
    pub(super) txt_len: usize,
    pub(super) steps: usize,
    pub(super) warmup: usize,
}

pub(super) struct CellOutcome {
    pub(super) s_per_step: f64,
    pub(super) weight_vram_bytes: u64,
    pub(super) cold_pool_blocks: usize,
    pub(super) fallback_reason: Option<String>,
}

pub(super) struct CellFailure {
    pub(super) error: String,
    pub(super) fallback_reason: Option<String>,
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

pub(super) fn run_cell_with_fallback(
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
pub(super) fn teacache_proxy(hidden_size: usize) -> (f64, f64) {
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
