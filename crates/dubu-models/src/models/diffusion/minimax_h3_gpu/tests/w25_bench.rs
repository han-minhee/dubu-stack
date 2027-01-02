use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum W25BenchFormat {
    Bf16,
    W8A8ConvRot,
    SvdQuant(usize),
}

impl W25BenchFormat {
    fn label(self) -> String {
        match self {
            Self::Bf16 => "BF16Packed".to_string(),
            Self::W8A8ConvRot => "W8A8Int8ConvRot(G=256)".to_string(),
            Self::SvdQuant(r) => format!("SVDQuantW4A4+FP16LowRank(r={r})"),
        }
    }

    fn rank(self) -> Option<usize> {
        match self {
            Self::SvdQuant(r) => Some(r),
            _ => None,
        }
    }
}

fn w25_dense_weight(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    let off = (seed as usize) % 97;
    (0..rows * cols)
        .map(|i| ((((i + off) % 97) as f32) - 48.0) * 0.001)
        .collect()
}

fn w25_synth_svd_result(
    rows: usize,
    cols: usize,
    rank: usize,
    seed: u64,
) -> dubu_core::core::media_quant::SvdQuantW4A4Result {
    use dubu_core::core::media_quant::validate_svdquant_rank;
    use half::f16;
    use rayon::prelude::*;
    validate_svdquant_rank(rank).unwrap();
    let packed_cols = cols.div_ceil(2);
    let mut packed_q = vec![0u8; rows * packed_cols];
    packed_q
        .par_chunks_mut(packed_cols)
        .enumerate()
        .for_each(|(r, row)| {
            let mut state = seed
                .wrapping_add((r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_add(0xA5A5_5A5A_1234_5678);
            for byte in row.iter_mut() {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let lo = (((state >> 40) % 15) as i8 - 7) as u8 & 0x0F;
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let hi = (((state >> 40) % 15) as i8 - 7) as u8 & 0x0F;
                *byte = lo | (hi << 4);
            }
        });
    let scales: Vec<f32> = (0..rows)
        .map(|r| 0.0012 + ((r % 29) as f32) * 0.00007)
        .collect();
    let l_f16: Vec<f16> = (0..rows * rank)
        .map(|i| f16::from_f32(((((i * 17 + 3) % 37) as f32) - 18.0) * 0.0008))
        .collect();
    let r_f16: Vec<f16> = (0..rank * cols)
        .map(|i| f16::from_f32(((((i * 13 + 5) % 41) as f32) - 20.0) * 0.0006))
        .collect();
    dubu_core::core::media_quant::SvdQuantW4A4Result {
        rows,
        cols,
        rank,
        packed_cols,
        packed_q,
        scales,
        l_f16,
        r_f16,
        psnr_db: 0.0,
        sqnr_db: 0.0,
        max_abs_err: 0.0,
    }
}

fn w25_make_lin(
    dev: &Device,
    rows: usize,
    cols: usize,
    fmt: W25BenchFormat,
    seed: u64,
) -> GpuLinear {
    match fmt {
        W25BenchFormat::Bf16 => {
            let w = w25_dense_weight(rows, cols, seed);
            GpuLinear::from_f32(dev, rows, cols, &w, None, GpuWeightFormat::Bf16Packed).unwrap()
        }
        W25BenchFormat::W8A8ConvRot => {
            let w = w25_dense_weight(rows, cols, seed);
            GpuLinear::from_f32(
                dev,
                rows,
                cols,
                &w,
                None,
                GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
            )
            .unwrap()
        }
        W25BenchFormat::SvdQuant(rank) => {
            let result = w25_synth_svd_result(rows, cols, rank, seed);
            GpuLinear::from_svdquant_w4a4(dev, &result, None).unwrap()
        }
    }
}

fn w25_make_f32_lin(dev: &Device, rows: usize, cols: usize, seed: u64) -> GpuLinear {
    let w = w25_dense_weight(rows, cols, seed);
    GpuLinear::from_f32(dev, rows, cols, &w, None, GpuWeightFormat::F32).unwrap()
}

fn w25_proxy_metrics(fmt: W25BenchFormat, seed: u64) -> (f64, f64) {
    use dubu_core::core::media_quant::{
        dequantize_w8a8_int8_convrot, distortion_metrics, quantize_svdquant_w4a4,
        quantize_w8a8_int8_convrot, reconstruct_svdquant_w4a4,
    };
    use half::bf16;
    let rows = 256usize;
    let cols = 512usize;
    let mut w = vec![0.0f32; rows * cols];
    let mut state = seed ^ 0x5356_4451_4246_3136;
    for r in 0..rows {
        let rf = (r as f32 * 0.07).sin();
        let rf2 = ((r % 13) as f32 - 6.0) * 0.05;
        for c in 0..cols {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
            let dense = (u - 0.5) * 0.6;
            let cf = (c as f32 * 0.013).cos();
            let cf2 = ((c % 11) as f32 - 5.0) * 0.04;
            w[r * cols + c] = dense + rf * cf * 1.8 + rf2 * cf2 * 0.7;
        }
    }
    let bf_ref: Vec<f32> = w.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    let recon = match fmt {
        W25BenchFormat::Bf16 => bf_ref.clone(),
        W25BenchFormat::W8A8ConvRot => {
            let (q, scales) = quantize_w8a8_int8_convrot(&w, rows, cols, 256).unwrap();
            dequantize_w8a8_int8_convrot(&q, &scales, rows, cols, 256).unwrap()
        }
        W25BenchFormat::SvdQuant(rank) => {
            let result = quantize_svdquant_w4a4(&w, rows, cols, rank).unwrap();
            reconstruct_svdquant_w4a4(&result).unwrap()
        }
    };
    let (psnr, sqnr, _) = distortion_metrics(&bf_ref, &recon).unwrap();
    (psnr, sqnr)
}

/// Live HIP W2-5 benchmark suite: BF16/W8A8/SVDQuant format comparison for
/// `flux-3-image-klein`, `krea-2-turbo`, `minimax-h3-image`; TaylorSeer vs TeaCache vs OFF
/// on 15-step Flux-3 and 8-step Krea-2 (plus 4-step auto-disable); and RadialAttention
/// block-skip density/speedup on 4/16/64-frame MiniMax-H3-video and MAGI-2 shapes.
/// Run on `gpu02` (`gfx1151`) with `--ignored --nocapture`.
#[test]
#[ignore]
fn gpu_w2_5_dit_benchmark() {
    use crate::models::diffusion::flux3_klein::{Flux3KleinConfig, GpuFlux3StreamBlock};
    use crate::models::diffusion::gpu_ops::{
        add_inplace_gpu, build_joint_2d_rope_tables, copy_gpu, forward_shared_input,
        forward_swiglu_pair, layer_norm_dual_stream_modulate_gpu,
        residual_dual_stream_gated_add_gpu, rms_norm_rotary_tables_inplace_gpu,
        sigmoid_mul_chunked, split_gate_up_swiglu_gpu, split_rows_gpu,
    };
    use crate::models::diffusion::krea2_turbo::{GpuKrea2DitBlock, Krea2TurboConfig};
    use crate::models::diffusion::magi2::Magi2Config;
    use crate::models::diffusion::minimax_h3::MiniMaxH3DitConfig;
    use crate::models::diffusion::radial_attn::plan_radial_block_schedule;
    use crate::models::diffusion::teacache::{
        TaylorSeerConfig, TeaCacheConfig, TeaCacheDecision, TeaCacheGpuState,
        resolve_taylorseer_cache,
    };
    use serde_json::json;
    use std::time::Instant;

    let dev = Arc::new(Device::init(dubu_kernels::kernels::BackendPreference::Auto).unwrap());
    let dref = dev.as_ref();
    println!(
        "=== W2-5 Live HIP DiT Benchmark on {} ({}) ===",
        dref.profile.name, dref.profile.backend_name
    );
    let emit = |value: serde_json::Value| {
        println!(
            "[W2_5_BENCH_JSON] {}",
            serde_json::to_string(&value).expect("serialize bench json")
        );
    };
    let formats = [
        W25BenchFormat::Bf16,
        W25BenchFormat::W8A8ConvRot,
        W25BenchFormat::SvdQuant(16),
        W25BenchFormat::SvdQuant(32),
        W25BenchFormat::SvdQuant(64),
    ];

    // ------------------------------------------------------------------
    // 1. Format comparison: Flux-3 Klein, Krea-2 Turbo, MiniMax H3 Image
    // ------------------------------------------------------------------
    // Flux-3 Klein (`5` dual + `28` single blocks, 1024x1024 M=4352, 42.919 TF/step).
    {
        let cfg = Flux3KleinConfig::f3_image_small();
        let d = cfg.hidden_size;
        let mlp = cfg.mlp_hidden;
        let img_len = 4096usize;
        let txt_len = 256usize;
        let total = img_len + txt_len;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for (fi, fmt) in formats.iter().copied().enumerate() {
            let seed = 0xF3_0000 + fi as u64;
            let make_blk = || GpuFlux3StreamBlock {
                q_proj: w25_make_lin(dref, d, d, fmt, seed + 1),
                k_proj: w25_make_lin(dref, d, d, fmt, seed + 2),
                v_proj: w25_make_lin(dref, d, d, fmt, seed + 3),
                attn_out: w25_make_lin(dref, d, d, fmt, seed + 4),
                mlp_in: w25_make_lin(dref, 2 * mlp, d, fmt, seed + 5),
                mlp_out: w25_make_lin(dref, d, mlp, fmt, seed + 6),
                query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            };
            let iblk = make_blk();
            let tblk = make_blk();
            let sblk = make_blk();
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
                build_joint_2d_rope_tables(txt_len, 64, 64, cfg.head_dim, cfg.rope_theta);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);
            let half = cfg.head_dim / 2;
            let t_cos = cos_g.slice_elems(0, txt_len * half);
            let t_sin = sin_g.slice_elems(0, txt_len * half);
            let i_cos = cos_g.slice_elems(txt_len * half, img_len * half);
            let i_sin = sin_g.slice_elems(txt_len * half, img_len * half);
            let run_dual = || {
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
            let run_single = || {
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
            run_dual();
            run_single();
            dref.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..2 {
                run_dual();
            }
            dref.sync().unwrap();
            let dual_per = t0.elapsed().as_secs_f64() / 2.0;
            let t0 = Instant::now();
            for _ in 0..4 {
                run_single();
            }
            dref.sync().unwrap();
            let single_per = t0.elapsed().as_secs_f64() / 4.0;
            let step_s =
                dual_per * (cfg.dual_depth as f64) + single_per * (cfg.single_depth as f64);
            let weight_bytes = (iblk.vram_bytes() + tblk.vram_bytes()) * (cfg.dual_depth as u64)
                + sblk.vram_bytes() * (cfg.single_depth as u64);
            let vram_gib = weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            let (psnr_db, sqnr_db) = w25_proxy_metrics(fmt, 0xF3);
            emit(json!({
                "bench": "dit_format_compare",
                "model": "flux-3-image-klein",
                "format": fmt.label(),
                "rank": fmt.rank(),
                "s_per_step": step_s,
                "effective_tflops": 42.919 / step_s.max(1e-9),
                "weight_vram_gib": vram_gib,
                "psnr_db": psnr_db,
                "sqnr_db": sqnr_db,
                "sequence_tokens": total,
            }));
            println!(
                "[BENCH] flux-3-image-klein {}: {:.3} s/step ({:.2} TFLOPS eff, {:.2} GiB, PSNR={:.2} dB SQNR={:.2} dB)",
                fmt.label(),
                step_s,
                42.919 / step_s.max(1e-9),
                vram_gib,
                psnr_db,
                sqnr_db
            );
        }
    }
    // Krea-2 Turbo (`28` blocks, M=4352, 118.831 TF/step).
    {
        let cfg = Krea2TurboConfig::krea2_turbo_bf16();
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let mlp = cfg.mlp_hidden;
        let seq = 4352usize;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for (fi, fmt) in formats.iter().copied().enumerate() {
            let seed = 0x6B_0000 + fi as u64;
            let blk = GpuKrea2DitBlock {
                prenorm: dref.create_f32(&vec![1.0; d]),
                postnorm: dref.create_f32(&vec![1.0; d]),
                mod_lin: dref.zeros_f32(6 * d),
                qnorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                knorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                wq: w25_make_lin(dref, d, d, fmt, seed + 1),
                wk: w25_make_lin(dref, kv_d, d, fmt, seed + 2),
                wv: w25_make_lin(dref, kv_d, d, fmt, seed + 3),
                wo: w25_make_lin(dref, d, d, fmt, seed + 4),
                attn_gate: w25_make_lin(dref, d, d, fmt, seed + 5),
                mlp_gate: w25_make_lin(dref, mlp, d, fmt, seed + 6),
                mlp_up: w25_make_lin(dref, mlp, d, fmt, seed + 7),
                mlp_down: w25_make_lin(dref, d, mlp, fmt, seed + 8),
            };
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
                build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
            let cos_g = dref.create_f32(&cos_h);
            let sin_g = dref.create_f32(&sin_h);
            let run_blk = || {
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
            run_blk();
            dref.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..2 {
                run_blk();
            }
            dref.sync().unwrap();
            let per_blk = t0.elapsed().as_secs_f64() / 2.0;
            let step_s = per_blk * (cfg.num_blocks as f64);
            let vram_gib =
                (blk.vram_bytes() * (cfg.num_blocks as u64)) as f64 / (1024.0 * 1024.0 * 1024.0);
            let (psnr_db, sqnr_db) = w25_proxy_metrics(fmt, 0x6B);
            emit(json!({
                "bench": "dit_format_compare",
                "model": "krea-2-turbo",
                "format": fmt.label(),
                "rank": fmt.rank(),
                "s_per_step": step_s,
                "effective_tflops": 118.831 / step_s.max(1e-9),
                "weight_vram_gib": vram_gib,
                "psnr_db": psnr_db,
                "sqnr_db": sqnr_db,
                "sequence_tokens": seq,
            }));
            println!(
                "[BENCH] krea-2-turbo {}: {:.3} s/step ({:.2} TFLOPS eff, {:.2} GiB, PSNR={:.2} dB SQNR={:.2} dB)",
                fmt.label(),
                step_s,
                118.831 / step_s.max(1e-9),
                vram_gib,
                psnr_db,
                sqnr_db
            );
        }
    }
    // MiniMax H3 Image (`50` blocks, M=4352, 194.86 TF/step).
    {
        let cfg = MiniMaxH3DitConfig::image_33b();
        let d = cfg.hidden_size;
        let attn_dim = cfg.num_heads * cfg.head_dim;
        let mlp = cfg.mlp_hidden;
        let seq = 4352usize;
        for (fi, fmt) in formats.iter().copied().enumerate() {
            let seed = 0x4D_0000 + fi as u64;
            let blk = GpuMiniMaxH3Block {
                norm1: dref.create_f32(&vec![1.0; d]),
                norm2: dref.create_f32(&vec![1.0; d]),
                q_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                k_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                qkv_proj: w25_make_lin(dref, 3 * attn_dim, d, fmt, seed + 1),
                out_proj: w25_make_lin(dref, d, attn_dim, fmt, seed + 2),
                mlp_fc1: w25_make_lin(dref, 2 * mlp, d, fmt, seed + 3),
                mlp_fc2: w25_make_lin(dref, d, mlp, fmt, seed + 4),
                adaln_proj: Some(w25_make_f32_lin(dref, 6 * d, cfg.adaln_embed_dim, seed + 5)),
            };
            let scratch = MiniMaxH3GpuScratch::new(dref, &cfg, seq);
            let hidden = dref.create_f32(&vec![0.05; seq * d]);
            let emb = dref.create_f32(&vec![0.1; cfg.adaln_embed_dim]);
            let inv_freq = dref.create_f32(&[0.01; 16]);
            let coords = dref.zeros_u32(seq * 3);
            let runner = GpuMiniMaxH3DitModel {
                device: dev.clone(),
                config: cfg.clone(),
                adaln_t_table: Vec::new(),
                condition_proj: w25_make_f32_lin(dref, d, cfg.condition_dim, 1),
                video_patch_proj: w25_make_f32_lin(dref, d, cfg.patch_in_dim, 2),
                rope_inv_freq: inv_freq,
                rope_inv_freq_len: 16,
                token_refiner_blocks: Vec::new(),
                token_refiner_final_norm: dref.create_f32(&vec![1.0; d]),
                blocks: vec![blk],
                final_norm: dref.create_f32(&vec![1.0; d]),
                final_adaln_proj: w25_make_f32_lin(dref, 2 * d, cfg.adaln_embed_dim, 3),
                final_video_out: w25_make_f32_lin(dref, cfg.video_out_dim, d, 4),
            };
            runner.run_block_gpu(
                &hidden,
                seq,
                &runner.blocks[0],
                Some(&coords),
                Some(&emb),
                &scratch,
            );
            dref.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..2 {
                runner.run_block_gpu(
                    &hidden,
                    seq,
                    &runner.blocks[0],
                    Some(&coords),
                    Some(&emb),
                    &scratch,
                );
            }
            dref.sync().unwrap();
            let per_blk = t0.elapsed().as_secs_f64() / 2.0;
            let step_s = per_blk * (cfg.num_layers as f64);
            let vram_gib = (runner.blocks[0].vram_bytes() * (cfg.num_layers as u64)) as f64
                / (1024.0 * 1024.0 * 1024.0);
            let (psnr_db, sqnr_db) = w25_proxy_metrics(fmt, 0x4D);
            emit(json!({
                "bench": "dit_format_compare",
                "model": "minimax-h3-image",
                "format": fmt.label(),
                "rank": fmt.rank(),
                "s_per_step": step_s,
                "effective_tflops": 194.86 / step_s.max(1e-9),
                "weight_vram_gib": vram_gib,
                "psnr_db": psnr_db,
                "sqnr_db": sqnr_db,
                "sequence_tokens": seq,
            }));
            println!(
                "[BENCH] minimax-h3-image {}: {:.3} s/step ({:.2} TFLOPS eff, {:.2} GiB, PSNR={:.2} dB SQNR={:.2} dB)",
                fmt.label(),
                step_s,
                194.86 / step_s.max(1e-9),
                vram_gib,
                psnr_db,
                sqnr_db
            );
        }
    }

    // ------------------------------------------------------------------
    // 2. TaylorSeer vs TeaCache vs OFF: 15-step Flux-3 (W8A8 proxy body)
    // ------------------------------------------------------------------
    {
        let cfg = Flux3KleinConfig::f3_image_small();
        let d = cfg.hidden_size;
        let mlp = cfg.mlp_hidden;
        let total = 4352usize;
        let txt_len = 256usize;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let fmt = W25BenchFormat::W8A8ConvRot;
        let make_blk = |seed: u64| GpuFlux3StreamBlock {
            q_proj: w25_make_lin(dref, d, d, fmt, seed + 1),
            k_proj: w25_make_lin(dref, d, d, fmt, seed + 2),
            v_proj: w25_make_lin(dref, d, d, fmt, seed + 3),
            attn_out: w25_make_lin(dref, d, d, fmt, seed + 4),
            mlp_in: w25_make_lin(dref, 2 * mlp, d, fmt, seed + 5),
            mlp_out: w25_make_lin(dref, d, mlp, fmt, seed + 6),
            query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
        };
        let single_pool = [make_blk(0xA1_0000), make_blk(0xA2_0000)];
        let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), 2 * mlp);
        let joint_init = dref.create_f32(&vec![0.05; total * d]);
        let joint = dref.create_f32(&vec![0.05; total * d]);
        let initial_joint = dref.empty_f32(total * d);
        let j_norm = dref.empty_f32(total * d);
        let jq = dref.empty_f32(total * d);
        let jk = dref.empty_f32(total * d);
        let jv = dref.empty_f32(total * d);
        let jq_n = dref.empty_f32(total * d);
        let jk_n = dref.empty_f32(total * d);
        let j_attn = dref.empty_f32(total * d);
        let j_proj = dref.empty_f32(total * d);
        let j_mlp_in = dref.empty_f32(total * 2 * mlp);
        let j_mlp_act = dref.empty_f32(total * mlp);
        let j_mlp_out = dref.empty_f32(total * d);
        let mod_z = dref.zeros_f32(d);
        let mod_g = dref.create_f32(&vec![0.1; d]);
        let (cos_h, sin_h) =
            build_joint_2d_rope_tables(txt_len, 64, 64, cfg.head_dim, cfg.rope_theta);
        let cos_g = dref.create_f32(&cos_h);
        let sin_g = dref.create_f32(&sin_h);
        let total_steps = 15usize;
        let sigmas = crate::models::diffusion::RectifiedFlowSchedule::new(total_steps, 3.0)
            .unwrap()
            .sigmas();
        let step_embs: Vec<Vec<f32>> = (0..total_steps)
            .map(|s| {
                let t = sigmas[s];
                (0..d)
                    .map(|c| {
                        let f = ((c % 64) as f32 + 1.0) * 0.05;
                        (t * 2.0 + f).sin() + 0.35 * (t * 0.9 - f).cos()
                    })
                    .collect()
            })
            .collect();
        let run_step_body = || {
            for bi in 0..14usize {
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
            }
        };
        run_step_body();
        dref.sync().unwrap();
        let mut off_s: Option<f64> = None;
        for mode in ["OFF", "TeaCache", "TaylorSeer"] {
            let mut cache_state = match mode {
                "TeaCache" => Some(TeaCacheGpuState::new(TeaCacheConfig::balanced())),
                "TaylorSeer" => {
                    let taylor_cfg = TaylorSeerConfig::new(2, total_steps);
                    let (enabled, resolved, cache_cfg) =
                        resolve_taylorseer_cache(taylor_cfg, total_steps);
                    assert!(enabled, "TaylorSeer must stay enabled for 15 steps");
                    Some(TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved))
                }
                _ => None,
            };
            copy_gpu(dref, &joint_init, &joint, total * d);
            let t0 = Instant::now();
            for (step_idx, emb) in step_embs.iter().enumerate() {
                let reuse = match cache_state.as_mut() {
                    None => false,
                    Some(st) => {
                        if mode == "TaylorSeer" {
                            st.set_step_coordinate(Some(-(sigmas[step_idx] as f64)));
                        }
                        st.decide(step_idx, total_steps, emb) == TeaCacheDecision::ReuseCached
                    }
                };
                if reuse {
                    if let Some(st) = cache_state.as_ref() {
                        st.apply_residual_gpu(dref, &joint, total * d).unwrap();
                    }
                } else {
                    copy_gpu(dref, &joint, &initial_joint, total * d);
                    run_step_body();
                    if let Some(st) = cache_state.as_mut() {
                        st.store_residual_gpu(dref, &joint, &initial_joint, total * d);
                    }
                }
            }
            dref.sync().unwrap();
            let elapsed = t0.elapsed().as_secs_f64();
            let off = *off_s.get_or_insert(elapsed);
            let (hits, misses, tstat) = match cache_state.as_ref() {
                Some(st) => (
                    st.stats().cache_hits,
                    st.stats().cache_misses,
                    (mode == "TaylorSeer").then(|| st.taylor_stats()),
                ),
                None => (0, 0, None),
            };
            emit(json!({
                "bench": "taylorseer_vs_teacache",
                "model": "flux-3-image-klein",
                "steps": total_steps,
                "mode": mode,
                "proxy_blocks": 14,
                "wall_seconds": elapsed,
                "speedup_vs_off": off / elapsed.max(1e-9),
                "cache_hits": hits,
                "cache_misses": misses,
                "taylor_enabled": tstat.map(|s| s.enabled),
                "taylor_auto_disabled": tstat.map(|s| s.auto_disabled),
                "forecast_checks": tstat.map_or(0, |s| s.forecast_checks),
                "forecast_guided_skips": tstat.map_or(0, |s| s.forecast_guided_skips),
                "full_evaluations": tstat.map_or(misses, |s| s.full_evaluations),
            }));
            println!(
                "[BENCH] flux-3 15-step {mode}: {:.3} s ({:.2}x vs OFF, hits={hits}, misses={misses})",
                elapsed,
                off / elapsed.max(1e-9)
            );
        }
    }

    // ------------------------------------------------------------------
    // 3. TaylorSeer vs TeaCache vs OFF: 8-step Krea-2 Turbo (W8A8 proxy body)
    // ------------------------------------------------------------------
    {
        let cfg = Krea2TurboConfig::krea2_turbo_bf16();
        let d = cfg.hidden_size;
        let kv_d = cfg.kv_dim();
        let mlp = cfg.mlp_hidden;
        let seq = 4352usize;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let fmt = W25BenchFormat::W8A8ConvRot;
        let blk = GpuKrea2DitBlock {
            prenorm: dref.create_f32(&vec![1.0; d]),
            postnorm: dref.create_f32(&vec![1.0; d]),
            mod_lin: dref.zeros_f32(6 * d),
            qnorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            knorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            wq: w25_make_lin(dref, d, d, fmt, 0xC1),
            wk: w25_make_lin(dref, kv_d, d, fmt, 0xC2),
            wv: w25_make_lin(dref, kv_d, d, fmt, 0xC3),
            wo: w25_make_lin(dref, d, d, fmt, 0xC4),
            attn_gate: w25_make_lin(dref, d, d, fmt, 0xC5),
            mlp_gate: w25_make_lin(dref, mlp, d, fmt, 0xC6),
            mlp_up: w25_make_lin(dref, mlp, d, fmt, 0xC7),
            mlp_down: w25_make_lin(dref, d, mlp, fmt, 0xC8),
        };
        let gemm = GpuGemmScratch::new(dref, seq, d.max(mlp), mlp.max(6 * d));
        let x_init = dref.create_f32(&vec![0.05; seq * d]);
        let x = dref.create_f32(&vec![0.05; seq * d]);
        let x_before = dref.empty_f32(seq * d);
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
        let (cos_h, sin_h) = build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
        let cos_g = dref.create_f32(&cos_h);
        let sin_g = dref.create_f32(&sin_h);
        let total_steps = 8usize;
        let sigmas = crate::models::diffusion::RectifiedFlowSchedule::new(total_steps, 3.0)
            .unwrap()
            .sigmas();
        let step_embs: Vec<Vec<f32>> = (0..total_steps)
            .map(|s| {
                let t = sigmas[s];
                (0..d)
                    .map(|c| {
                        let f = ((c % 64) as f32 + 1.0) * 0.05;
                        (t * 2.0 + f).sin() + 0.35 * (t * 0.9 - f).cos()
                    })
                    .collect()
            })
            .collect();
        let run_step_body = || {
            for _ in 0..7usize {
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
            }
        };
        run_step_body();
        dref.sync().unwrap();
        let mut off_s: Option<f64> = None;
        for mode in ["OFF", "TeaCache", "TaylorSeer"] {
            let mut cache_state = match mode {
                "TeaCache" => Some(TeaCacheGpuState::new(TeaCacheConfig::balanced())),
                "TaylorSeer" => {
                    let taylor_cfg = TaylorSeerConfig::new(2, total_steps);
                    let (enabled, resolved, cache_cfg) =
                        resolve_taylorseer_cache(taylor_cfg, total_steps);
                    assert!(enabled, "TaylorSeer must stay enabled for 8 steps");
                    Some(TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved))
                }
                _ => None,
            };
            copy_gpu(dref, &x_init, &x, seq * d);
            let t0 = Instant::now();
            for (step_idx, emb) in step_embs.iter().enumerate() {
                let reuse = match cache_state.as_mut() {
                    None => false,
                    Some(st) => {
                        if mode == "TaylorSeer" {
                            st.set_step_coordinate(Some(-(sigmas[step_idx] as f64)));
                        }
                        st.decide(step_idx, total_steps, emb) == TeaCacheDecision::ReuseCached
                    }
                };
                if reuse {
                    if let Some(st) = cache_state.as_ref() {
                        st.apply_residual_gpu(dref, &x, seq * d).unwrap();
                    }
                } else {
                    copy_gpu(dref, &x, &x_before, seq * d);
                    run_step_body();
                    if let Some(st) = cache_state.as_mut() {
                        st.store_residual_gpu(dref, &x, &x_before, seq * d);
                    }
                }
            }
            dref.sync().unwrap();
            let elapsed = t0.elapsed().as_secs_f64();
            let off = *off_s.get_or_insert(elapsed);
            let (hits, misses, tstat) = match cache_state.as_ref() {
                Some(st) => (
                    st.stats().cache_hits,
                    st.stats().cache_misses,
                    (mode == "TaylorSeer").then(|| st.taylor_stats()),
                ),
                None => (0, 0, None),
            };
            emit(json!({
                "bench": "taylorseer_vs_teacache",
                "model": "krea-2-turbo",
                "steps": total_steps,
                "mode": mode,
                "proxy_blocks": 7,
                "wall_seconds": elapsed,
                "speedup_vs_off": off / elapsed.max(1e-9),
                "cache_hits": hits,
                "cache_misses": misses,
                "taylor_enabled": tstat.map(|s| s.enabled),
                "taylor_auto_disabled": tstat.map(|s| s.auto_disabled),
                "forecast_checks": tstat.map_or(0, |s| s.forecast_checks),
                "forecast_guided_skips": tstat.map_or(0, |s| s.forecast_guided_skips),
                "full_evaluations": tstat.map_or(misses, |s| s.full_evaluations),
            }));
            println!(
                "[BENCH] krea-2 8-step {mode}: {:.3} s ({:.2}x vs OFF, hits={hits}, misses={misses})",
                elapsed,
                off / elapsed.max(1e-9)
            );
        }
        // 4-step distilled auto-disable confirmation.
        let (enabled, resolved, cache_cfg) =
            resolve_taylorseer_cache(TaylorSeerConfig::new(2, 15), 4);
        assert!(
            !enabled,
            "4-step distilled run must auto-disable TaylorSeer"
        );
        let mut state = TeaCacheGpuState::new_with_taylorseer(cache_cfg, resolved);
        let mut all_compute = true;
        for step in 0..4usize {
            state.set_step_coordinate(Some(step as f64));
            if state.decide(step, 4, &[0.1f32; 8]) != TeaCacheDecision::Compute {
                all_compute = false;
            }
        }
        let st = state.taylor_stats();
        assert!(st.auto_disabled && !st.enabled && st.forecast_guided_skips == 0);
        emit(json!({
            "bench": "taylorseer_auto_disable",
            "model": "krea-2-turbo-distilled-4step",
            "steps": 4,
            "enabled": st.enabled,
            "auto_disabled": st.auto_disabled,
            "all_steps_computed": all_compute,
            "forecast_checks": st.forecast_checks,
            "forecast_guided_skips": st.forecast_guided_skips,
        }));
    }

    // ------------------------------------------------------------------
    // 4. RadialAttention block-skip density/speedup on video frame counts
    // ------------------------------------------------------------------
    {
        let minimax_cfg = MiniMaxH3DitConfig::video_fl2va_33b();
        let magi2_cfg = Magi2Config::magi2_482b();
        for frames in [4usize, 16, 64] {
            let config = minimax_cfg
                .radial_attn_config_for_latent_video(frames, 64, 64, 64)
                .unwrap();
            let t0 = Instant::now();
            let plan = plan_radial_block_schedule(&config).unwrap();
            let plan_us = t0.elapsed().as_secs_f64() * 1e6;
            emit(json!({
                "bench": "radial_attention_schedule",
                "model": "minimax-h3-video",
                "frames": frames,
                "frame_tokens": plan.frame_tokens,
                "block_size": plan.block_size,
                "total_tokens": plan.total_tokens,
                "num_blocks": plan.num_blocks,
                "active_blocks": plan.active_blocks,
                "total_blocks": plan.total_blocks,
                "density": plan.density,
                "theoretical_speedup": plan.theoretical_speedup,
                "query_ranges": plan.query_active_ranges.len(),
                "plan_microseconds": plan_us,
            }));
            println!(
                "[BENCH] radial minimax-h3-video frames={frames} blocks={} active={} density={:.4} speedup={:.2}x",
                plan.num_blocks, plan.active_blocks, plan.density, plan.theoretical_speedup
            );

            let mconfig = magi2_cfg
                .radial_attn_config_for_latent_video(frames, 32, 32, 64)
                .unwrap();
            let t0 = Instant::now();
            let plan = plan_radial_block_schedule(&mconfig).unwrap();
            let plan_us = t0.elapsed().as_secs_f64() * 1e6;
            emit(json!({
                "bench": "radial_attention_schedule",
                "model": "magi-2",
                "frames": frames,
                "frame_tokens": plan.frame_tokens,
                "block_size": plan.block_size,
                "total_tokens": plan.total_tokens,
                "num_blocks": plan.num_blocks,
                "active_blocks": plan.active_blocks,
                "total_blocks": plan.total_blocks,
                "density": plan.density,
                "theoretical_speedup": plan.theoretical_speedup,
                "query_ranges": plan.query_active_ranges.len(),
                "plan_microseconds": plan_us,
            }));
            println!(
                "[BENCH] radial magi-2 frames={frames} blocks={} active={} density={:.4} speedup={:.2}x",
                plan.num_blocks, plan.active_blocks, plan.density, plan.theoretical_speedup
            );
        }

        // Measure actual GPU wall-clock RadialAttention vs dense attention latency.
        use crate::models::diffusion::gpu_ops::{
            GpuRadialSchedule, bidirectional_attention_gpu, radial_bidirectional_attention_gpu,
        };
        let n_heads = 8usize;
        let head_dim = 64usize;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        for frames in [4usize, 16] {
            let rcfg = minimax_cfg
                .radial_attn_config_for_latent_video(frames, 16, 16, 64)
                .unwrap();
            let sched = plan_radial_block_schedule(&rcfg).unwrap();
            let gpu_sched = GpuRadialSchedule::from_schedule(dref, &sched).unwrap();
            let seq = sched.total_tokens;
            let q = dref.create_f32(&vec![0.02; seq * n_heads * head_dim]);
            let k = dref.create_f32(&vec![0.02; seq * n_heads * head_dim]);
            let v = dref.create_f32(&vec![0.02; seq * n_heads * head_dim]);
            let out = dref.empty_f32(seq * n_heads * head_dim);
            // Warmup both paths
            bidirectional_attention_gpu(
                dref, &q, &k, &v, &out, seq, seq, n_heads, n_heads, head_dim, scale,
            );
            radial_bidirectional_attention_gpu(
                dref, &q, &k, &v, &out, seq, seq, 0, n_heads, n_heads, head_dim, scale, &gpu_sched,
            );
            dref.sync().unwrap();
            let t_dense = Instant::now();
            for _ in 0..3 {
                bidirectional_attention_gpu(
                    dref, &q, &k, &v, &out, seq, seq, n_heads, n_heads, head_dim, scale,
                );
            }
            dref.sync().unwrap();
            let dense_ms = t_dense.elapsed().as_secs_f64() * 1e3 / 3.0;

            let t_rad = Instant::now();
            for _ in 0..3 {
                radial_bidirectional_attention_gpu(
                    dref, &q, &k, &v, &out, seq, seq, 0, n_heads, n_heads, head_dim, scale,
                    &gpu_sched,
                );
            }
            dref.sync().unwrap();
            let rad_ms = t_rad.elapsed().as_secs_f64() * 1e3 / 3.0;
            emit(json!({
                "bench": "radial_attention_gpu_latency",
                "frames": frames,
                "seq_len": seq,
                "density": sched.density,
                "dense_ms": dense_ms,
                "radial_ms": rad_ms,
                "speedup": if rad_ms > 0.0 { dense_ms / rad_ms } else { 0.0 },
            }));
            println!(
                "[BENCH] radial_gpu frames={frames} seq={seq} density={:.4} dense={dense_ms:.3}ms radial={rad_ms:.3}ms speedup={:.2}x",
                sched.density,
                if rad_ms > 0.0 { dense_ms / rad_ms } else { 0.0 }
            );
        }
    }
}
