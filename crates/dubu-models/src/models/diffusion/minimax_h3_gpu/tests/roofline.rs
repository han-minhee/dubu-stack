use super::*;

/// Production-geometry GPU step-latency, VRAM, and TeaCache A/B benchmark against
/// `docs/media/peak-targets.md`. Run on `gpu02` (`gfx1151`) with `--ignored --nocapture`.
#[test]
#[ignore]
fn gpu_diffusion_roofline_benchmark() {
    use crate::models::diffusion::flux3_klein::{Flux3KleinConfig, GpuFlux3StreamBlock};
    use crate::models::diffusion::gpu_ops::{
        build_joint_2d_rope_tables, copy_gpu, forward_shared_input, forward_swiglu_pair,
        layer_norm_dual_stream_modulate_gpu, residual_dual_stream_gated_add_gpu,
        rms_norm_rotary_tables_inplace_gpu, sigmoid_mul_chunked, split_rows_gpu, sub_gpu,
    };
    use crate::models::diffusion::krea2_turbo::{GpuKrea2DitBlock, Krea2TurboConfig};
    use crate::models::diffusion::teacache::{
        TeaCacheConfig, TeaCacheController, TeaCacheDecision,
    };
    use std::time::Instant;

    let dev = Arc::new(Device::init(dubu_kernels::kernels::BackendPreference::Auto).unwrap());
    let dref = dev.as_ref();
    println!(
        "=== Native GPU Diffusion Wave 5 Benchmark on {} ({}) ===",
        dref.profile.name, dref.profile.backend_name
    );

    let make_gpu_lin = |rows: usize, cols: usize, fmt: GpuWeightFormat| -> GpuLinear {
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i % 97) as f32) - 48.0) * 0.001)
            .collect();
        GpuLinear::from_f32(dref, rows, cols, &w, None, fmt).unwrap()
    };

    let formats: [(&str, GpuWeightFormat); 3] = [
        ("BF16Packed", GpuWeightFormat::Bf16Packed),
        (
            "W8A8Int8ConvRot(G=256)",
            GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 },
        ),
        ("Fp8E4M3Scaled", GpuWeightFormat::Fp8E4M3Scaled),
    ];

    // ------------------------------------------------------------------
    // 1. Flux-3 Klein (`f3-image-small`, 1024x1024: M_img=4096, M_txt=256, M_all=4352)
    //    Roofline (`docs/media/peak-targets.md`): 42.919 TF/step -> physics 0.73 s, reachable 1.23-1.53 s
    // ------------------------------------------------------------------
    for (label, fmt) in formats {
        let cfg = Flux3KleinConfig::f3_image_small();
        let d = cfg.hidden_size; // 3072
        let mlp = cfg.mlp_hidden; // 9216
        let img_len = 4096usize;
        let txt_len = 256usize;
        let total = img_len + txt_len; // 4352
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();

        let make_f3_blk = || GpuFlux3StreamBlock {
            q_proj: make_gpu_lin(d, d, fmt),
            k_proj: make_gpu_lin(d, d, fmt),
            v_proj: make_gpu_lin(d, d, fmt),
            attn_out: make_gpu_lin(d, d, fmt),
            mlp_in: make_gpu_lin(2 * mlp, d, fmt),
            mlp_out: make_gpu_lin(d, mlp, fmt),
            query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
        };
        // Allocate 2 cold distinct blocks per stream (> 32 MiB MALL) to defeat LLC reuse.
        let dual_img: Vec<GpuFlux3StreamBlock> = (0..2).map(|_| make_f3_blk()).collect();
        let dual_txt: Vec<GpuFlux3StreamBlock> = (0..2).map(|_| make_f3_blk()).collect();
        let single_pool: Vec<GpuFlux3StreamBlock> = (0..4).map(|_| make_f3_blk()).collect();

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
            build_joint_2d_rope_tables(txt_len, 64, 64, cfg.head_dim, cfg.rope_theta);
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

        // Warmup
        run_dual(0);
        run_single(0);
        dref.sync().unwrap();

        // Timed full-step (5 dual + 28 single blocks)
        let t0 = Instant::now();
        for i in 0..cfg.dual_depth {
            run_dual(i);
        }
        for i in 0..cfg.single_depth {
            run_single(i);
        }
        dref.sync().unwrap();
        let step_s = t0.elapsed().as_secs_f64();
        let eff_tf = 42.919 / step_s;
        let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[BENCH] flux-3-image-klein {label} (1024x1024, M=4352, 5+28 blks): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 15-step={:.2} s)",
            step_s,
            eff_tf,
            vram_gib,
            step_s * 15.0
        );
    }

    // ------------------------------------------------------------------
    // 2. MiniMax H3 Image DiT (`50` blocks, hidden=5376, 56 heads x 128, mlp=14336, M=4352)
    //    Roofline (`docs/media/peak-targets.md`): 194.86 TF/step -> physics 3.30 s, reachable 5.57-6.96 s
    // ------------------------------------------------------------------
    for (label, fmt) in formats {
        let cfg = MiniMaxH3DitConfig::image_33b();
        let d = cfg.hidden_size; // 5376
        let attn_dim = cfg.num_heads * cfg.head_dim; // 7168
        let mlp = cfg.mlp_hidden; // 14336
        let seq = 4352usize;
        let scratch = MiniMaxH3GpuScratch::new(dref, &cfg, seq);
        let blocks: Vec<GpuMiniMaxH3Block> = (0..2)
            .map(|_| GpuMiniMaxH3Block {
                norm1: dref.create_f32(&vec![1.0; d]),
                norm2: dref.create_f32(&vec![1.0; d]),
                q_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                k_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                qkv_proj: make_gpu_lin(3 * attn_dim, d, fmt),
                out_proj: make_gpu_lin(d, attn_dim, fmt),
                mlp_fc1: make_gpu_lin(2 * mlp, d, fmt),
                mlp_fc2: make_gpu_lin(d, mlp, fmt),
                adaln_proj: Some(make_gpu_lin(
                    6 * d,
                    cfg.adaln_embed_dim,
                    GpuWeightFormat::F32,
                )),
            })
            .collect();
        let full_weight_bytes = blocks[0].vram_bytes() * (cfg.num_layers as u64);
        let hidden = dref.create_f32(&vec![0.05; seq * d]);
        let emb = dref.create_f32(&vec![0.1; cfg.adaln_embed_dim]);
        let inv_freq = dref.create_f32(&[0.01; 16]);
        let coords = dref.zeros_u32(seq * 3);
        let dummy_lin = || make_gpu_lin(32, 32, GpuWeightFormat::F32);
        let runner = GpuMiniMaxH3DitModel {
            device: dev.clone(),
            config: cfg.clone(),
            adaln_t_table: Vec::new(),
            condition_proj: dummy_lin(),
            video_patch_proj: dummy_lin(),
            rope_inv_freq: inv_freq,
            rope_inv_freq_len: 16,
            token_refiner_blocks: Vec::new(),
            token_refiner_final_norm: dref.create_f32(&vec![1.0; d]),
            blocks,
            final_norm: dref.create_f32(&vec![1.0; d]),
            final_adaln_proj: dummy_lin(),
            final_video_out: dummy_lin(),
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
        let sample_n = 6usize;
        let t0 = Instant::now();
        for i in 0..sample_n {
            runner.run_block_gpu(
                &hidden,
                seq,
                &runner.blocks[i % runner.blocks.len()],
                Some(&coords),
                Some(&emb),
                &scratch,
            );
        }
        dref.sync().unwrap();
        let per_blk = t0.elapsed().as_secs_f64() / (sample_n as f64);
        let step_s = per_blk * (cfg.num_layers as f64);
        let eff_tf = 194.86 / step_s;
        let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[BENCH] minimax-h3-image {label} (1024x1024, M=4352, {:.1} ms/blk x 50): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 6-step={:.2} s)",
            per_blk * 1000.0,
            step_s,
            eff_tf,
            vram_gib,
            step_s * 6.0
        );
    }

    // ------------------------------------------------------------------
    // 3. Krea-2 Turbo (`28` blocks, hidden=6144, GQA 48Q/12KV x 128, gated attn, SwiGLU 16384, M=4352)
    //    Roofline (`docs/media/peak-targets.md`): 118.831 TF/step -> physics 2.01 s, reachable 3.40-4.24 s
    // ------------------------------------------------------------------
    for (label, fmt) in formats {
        let cfg = Krea2TurboConfig::krea2_turbo_bf16();
        let d = cfg.hidden_size; // 6144
        let kv_d = cfg.kv_dim(); // 1536
        let mlp = cfg.mlp_hidden; // 16384
        let seq = 4352usize;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let blocks: Vec<GpuKrea2DitBlock> = (0..2)
            .map(|_| GpuKrea2DitBlock {
                prenorm: dref.create_f32(&vec![1.0; d]),
                postnorm: dref.create_f32(&vec![1.0; d]),
                mod_lin: dref.zeros_f32(6 * d),
                qnorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                knorm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                wq: make_gpu_lin(d, d, fmt),
                wk: make_gpu_lin(kv_d, d, fmt),
                wv: make_gpu_lin(kv_d, d, fmt),
                wo: make_gpu_lin(d, d, fmt),
                attn_gate: make_gpu_lin(d, d, fmt),
                mlp_gate: make_gpu_lin(mlp, d, fmt),
                mlp_up: make_gpu_lin(mlp, d, fmt),
                mlp_down: make_gpu_lin(d, mlp, fmt),
            })
            .collect();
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
        let (cos_h, sin_h) = build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
        let cos_g = dref.create_f32(&cos_h);
        let sin_g = dref.create_f32(&sin_h);

        let run_krea_blk = |bi: usize| {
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
        run_krea_blk(0);
        dref.sync().unwrap();
        let sample_n = 7usize;
        let t0 = Instant::now();
        for i in 0..sample_n {
            run_krea_blk(i);
        }
        dref.sync().unwrap();
        let per_blk = t0.elapsed().as_secs_f64() / (sample_n as f64);
        let step_s = per_blk * (cfg.num_blocks as f64);
        let eff_tf = 118.831 / step_s;
        let vram_gib = (full_weight_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
        println!(
            "[BENCH] krea-2-turbo {label} (1024x1024, M=4352, GQA 48/12, {:.1} ms/blk x 28): {:.3} s/step ({:.2} TFLOPS eff; weight_vram={:.2} GiB; 8-step={:.2} s)",
            per_blk * 1000.0,
            step_s,
            eff_tf,
            vram_gib,
            step_s * 8.0
        );
    }

    // ------------------------------------------------------------------
    // 4. Multi-step TeaCache GPU A/B on Flux-3 Klein Fp8E4M3Scaled (15-step schedule)
    //    Measures real GPU wall-clock speedup from GPU-resident residual reuse
    //    (`sub_gpu` + `add_inplace_gpu`) vs full 15-step compute.
    // ------------------------------------------------------------------
    {
        let cfg = Flux3KleinConfig::f3_image_small();
        let d = cfg.hidden_size; // 3072
        let mlp = cfg.mlp_hidden; // 9216
        let total = 4352usize;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let fmt = GpuWeightFormat::W8A8Int8ConvRot { group_size: 256 };
        let single_pool: Vec<GpuFlux3StreamBlock> = (0..2)
            .map(|_| GpuFlux3StreamBlock {
                q_proj: make_gpu_lin(d, d, fmt),
                k_proj: make_gpu_lin(d, d, fmt),
                v_proj: make_gpu_lin(d, d, fmt),
                attn_out: make_gpu_lin(d, d, fmt),
                mlp_in: make_gpu_lin(2 * mlp, d, fmt),
                mlp_out: make_gpu_lin(d, mlp, fmt),
                query_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
                key_norm: dref.create_f32(&vec![1.0; cfg.head_dim]),
            })
            .collect();
        let gemm = GpuGemmScratch::new(dref, total, d.max(mlp), 2 * mlp);
        let joint = dref.create_f32(&vec![0.05; total * d]);
        let initial_joint = dref.empty_f32(total * d);
        let cached_res = dref.zeros_f32(total * d);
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
        let (cos_h, sin_h) = build_joint_2d_rope_tables(256, 64, 64, cfg.head_dim, cfg.rope_theta);
        let cos_g = dref.create_f32(&cos_h);
        let sin_g = dref.create_f32(&sin_h);

        // Realistic slowly-varying timestep modulation embeddings across 15 denoising steps
        // (rel-L1 between consecutive steps ~0.07 in mid-trajectory, higher at step 0/14).
        let total_steps = 15usize;
        let step_embs: Vec<Vec<f32>> = (0..total_steps)
            .map(|s| {
                let t = 1.0 - (s as f32) / ((total_steps - 1) as f32);
                (0..d)
                    .map(|c| {
                        let f = ((c % 64) as f32 + 1.0) * 0.05;
                        (t * 2.0 + f).sin() + 0.35 * (t * 0.9 - f).cos()
                    })
                    .collect()
            })
            .collect();

        let run_step_body = || {
            // Representative 14 single-stream blocks (~half-depth proxy for fast multi-step A/B;
            // exact linear ratio applies to full 33-block model).
            for bi in 0..14usize {
                let sblk = &single_pool[bi % single_pool.len()];
                layer_norm_dual_stream_modulate_gpu(
                    dref, &joint, &mod_z, &mod_z, &mod_z, &mod_z, &j_norm, total, 256, d, 1e-6,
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
                    dref, &joint, &mod_g, &mod_g, &j_proj, total, 256, d,
                );
            }
        };

        // Warmup
        run_step_body();
        dref.sync().unwrap();

        let mut off_s = 0.0f64;
        for (tc_label, tc_cfg) in [
            ("OFF", TeaCacheConfig::disabled()),
            ("balanced(0.25)", TeaCacheConfig::balanced()),
            ("fast(0.40)", TeaCacheConfig::fast()),
        ] {
            let mut ctrl = TeaCacheController::new(tc_cfg);
            let t0 = Instant::now();
            for (step_idx, emb) in step_embs.iter().enumerate() {
                let dec = ctrl.decide(step_idx, total_steps, emb);
                if dec == TeaCacheDecision::ReuseCached {
                    add_inplace_gpu(dref, &joint, &cached_res, total * d);
                } else {
                    copy_gpu(dref, &joint, &initial_joint, total * d);
                    run_step_body();
                    sub_gpu(dref, &joint, &initial_joint, &cached_res, total * d);
                    ctrl.mark_residual_stored();
                }
            }
            dref.sync().unwrap();
            let elapsed = t0.elapsed().as_secs_f64();
            if tc_label == "OFF" {
                off_s = elapsed;
            }
            let st = ctrl.stats();
            println!(
                "[BENCH] TeaCache {tc_label} (15-step flux-3 W8A8ConvRot proxy): {:.3} s ({:.2}x vs OFF; computed={}, skipped={}, hit_rate={:.1}%)",
                elapsed,
                off_s / elapsed.max(1e-9),
                st.cache_misses,
                st.cache_hits,
                st.skip_ratio() * 100.0
            );
        }
    }
}
