use super::safetensors_io::{InputTensorEntry, read_single_safetensors_header};
use super::*;
use half::{bf16, f16};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

/// Reference dense `H_G = kron(H4, ...) / sqrt(G)` matching `comfy_kitchen.tensor.int8_utils`.
fn dense_regular_hadamard(size: usize) -> Vec<Vec<f32>> {
    let h4: Vec<Vec<f32>> = vec![
        vec![1.0, 1.0, 1.0, -1.0],
        vec![1.0, 1.0, -1.0, 1.0],
        vec![1.0, -1.0, 1.0, 1.0],
        vec![-1.0, 1.0, 1.0, 1.0],
    ];
    let mut h = h4.clone();
    let mut cur = 4usize;
    while cur < size {
        let next = cur * 4;
        let mut out = vec![vec![0.0f32; next]; next];
        for i in 0..cur {
            for j in 0..cur {
                for a in 0..4 {
                    for b in 0..4 {
                        out[i * 4 + a][j * 4 + b] = h[i][j] * h4[a][b];
                    }
                }
            }
        }
        h = out;
        cur = next;
    }
    let inv = 1.0 / (size as f32).sqrt();
    for row in &mut h {
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
    h
}

fn lcg_gaussianish(n: usize, seed: u64) -> Vec<f32> {
    let mut st = seed;
    let mut next_u = || -> f32 {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((st >> 40) as f32) / ((1u32 << 24) as f32)) - 0.5
    };
    (0..n)
        .map(|_| (next_u() + next_u() + next_u() + next_u()) * 0.5)
        .collect()
}

#[test]
fn regular_hadamard_butterfly_matches_dense_comfy_kitchen_matrix() {
    for g in [4usize, 16, 64, 256] {
        let h = dense_regular_hadamard(g);
        let x = lcg_gaussianish(g, 0xCAFE_0000 + g as u64);
        let mut y_fast = x.clone();
        apply_regular_hadamard_block_inplace(&mut y_fast).unwrap();

        let mut y_dense = vec![0.0f32; g];
        for (col, dst) in y_dense.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (row, &xv) in x.iter().enumerate() {
                acc += xv * h[row][col];
            }
            *dst = acc;
        }
        for i in 0..g {
            assert!(
                (y_fast[i] - y_dense[i]).abs() < 1e-4,
                "G={g} idx={i}: fast={} dense={}",
                y_fast[i],
                y_dense[i]
            );
        }
        // Self-inverse check: H_G @ H_G = I
        apply_regular_hadamard_block_inplace(&mut y_fast).unwrap();
        for i in 0..g {
            assert!(
                (y_fast[i] - x[i]).abs() < 1e-4,
                "G={g} roundtrip idx={i}: {} vs {}",
                y_fast[i],
                x[i]
            );
        }
    }
}

#[test]
fn w8a8_int8_convrot_preserves_high_psnr_and_tames_outliers() {
    let (rows, cols) = (256usize, 512usize);
    let mut weights = lcg_gaussianish(rows * cols, 42);
    // Inject heavy DiT channel outliers (25x normal magnitude)
    for r in 0..rows {
        weights[r * cols + 7] = if r % 2 == 0 { 12.5 } else { -12.5 };
    }
    let (q, scales) = quantize_w8a8_int8_convrot(&weights, rows, cols, 256).unwrap();
    let recon = dequantize_w8a8_int8_convrot(&q, &scales, rows, cols, 256).unwrap();
    let (psnr, sqnr, max_err) = distortion_metrics(&weights, &recon).unwrap();
    assert!(
        psnr > 42.0,
        "expected PSNR > 42 dB with convrot, got {psnr:.2}"
    );
    assert!(
        sqnr > 34.0,
        "expected SQNR > 34 dB with convrot, got {sqnr:.2}"
    );
    assert!(max_err < 0.15, "max_err too high: {max_err}");
}

#[test]
fn fp8_e4m3fn_encoding_and_quantization_roundtrip() {
    assert_eq!(f32_to_fp8_e4m3fn(0.0), 0x00);
    assert_eq!(f32_to_fp8_e4m3fn(-0.0), 0x80);
    assert_eq!(f32_to_fp8_e4m3fn(1.0), 0x38);
    assert_eq!(f32_to_fp8_e4m3fn(-1.0), 0xB8);
    assert_eq!(f32_to_fp8_e4m3fn(448.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(1000.0), 0x7E);
    assert_eq!(f32_to_fp8_e4m3fn(-1000.0), 0xFE);
    assert!((fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn(3.5)) - 3.5).abs() < 1e-6);

    let weights = lcg_gaussianish(256 * 256, 77);
    let (q, scale) = quantize_fp8_e4m3_scaled(&weights);
    let recon = dequantize_fp8_e4m3_scaled(&q, scale);
    let (psnr, sqnr, _) = distortion_metrics(&weights, &recon).unwrap();
    assert!(psnr > 32.0, "FP8 PSNR too low: {psnr:.2}");
    assert!(sqnr > 24.0, "FP8 SQNR too low: {sqnr:.2}");
}

#[test]
fn selective_policy_quantizes_dit_linears_and_preserves_sensitive_layers() {
    let cfg = MediaQuantConfig::default();
    assert!(should_quantize_media_tensor(
        "blocks.0.self_attn.q.weight",
        "BF16",
        &[3072, 3072],
        &cfg
    ));
    assert!(should_quantize_media_tensor(
        "blocks.0.ffn.0.weight",
        "F16",
        &[14336, 3072],
        &cfg
    ));
    // Norms, biases, embeddings, time/final/conv/1D must stay unquantized
    assert!(!should_quantize_media_tensor(
        "blocks.0.norm1.weight",
        "BF16",
        &[3072],
        &cfg
    ));
    assert!(!should_quantize_media_tensor(
        "blocks.0.self_attn.q.bias",
        "BF16",
        &[3072],
        &cfg
    ));
    assert!(!should_quantize_media_tensor(
        "time_embedding.0.weight",
        "BF16",
        &[3072, 256],
        &cfg
    ));
    assert!(!should_quantize_media_tensor(
        "final_layer.linear.weight",
        "BF16",
        &[512, 3072],
        &cfg
    ));
    assert!(!should_quantize_media_tensor(
        "patch_embedding.weight",
        "BF16",
        &[3072, 48, 1, 2, 2],
        &cfg
    ));
}

#[test]
fn streaming_safetensors_roundtrip_emits_comfy_quant_and_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("mini_dit_bf16.safetensors");
    let out_int8 = tmp.path().join("mini_dit_int8_convrot.safetensors");
    let out_fp8 = tmp.path().join("mini_dit_fp8_e4m3fn_scaled.safetensors");

    let linear_f32 = lcg_gaussianish(256 * 512, 99);
    let linear_bf16: Vec<u8> = linear_f32
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let norm_bf16: Vec<u8> = vec![1.0f32; 256]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let time_bf16: Vec<u8> = vec![0.25f32; 256 * 256]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();

    let off0 = 0usize;
    let off1 = linear_bf16.len();
    let off2 = off1 + norm_bf16.len();
    let off3 = off2 + time_bf16.len();
    let hdr = serde_json::to_vec(&json!({
        "__metadata__": { "format": "pt" },
        "blocks.0.attn.to_q.weight": { "dtype": "BF16", "shape": [256, 512], "data_offsets": [off0, off1] },
        "blocks.0.norm1.weight": { "dtype": "BF16", "shape": [256], "data_offsets": [off1, off2] },
        "time_embed.0.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [off2, off3] }
    }))
    .unwrap();
    let mut raw_file = Vec::new();
    raw_file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw_file.extend_from_slice(&hdr);
    raw_file.extend_from_slice(&linear_bf16);
    raw_file.extend_from_slice(&norm_bf16);
    raw_file.extend_from_slice(&time_bf16);
    std::fs::write(&in_path, &raw_file).unwrap();

    // 1) W8A8 INT8 ConvRot
    let cfg_int8 = MediaQuantConfig::default();
    let plan = analyze_media_safetensors(&in_path, &cfg_int8).unwrap();
    assert_eq!(plan.quantized_tensors, 1);
    assert_eq!(plan.preserved_tensors, 2);

    let rep = quantize_media_safetensors(&in_path, &out_int8, &cfg_int8).unwrap();
    assert_eq!(rep.quantized_tensors, 1);
    assert_eq!(rep.preserved_tensors, 2);
    assert_eq!(rep.output_sha256.len(), 64);
    assert!(
        rep.aggregate_psnr_db > 45.0,
        "psnr={}",
        rep.aggregate_psnr_db
    );
    assert!(out_int8.with_extension("receipt.json").is_file());

    // Inspect emitted safetensors header matches ComfyUI `int8_tensorwise` + `convrot` contract
    let (base, meta, entries) = read_single_safetensors_header(&out_int8).unwrap();
    assert_eq!(
        meta.get("dubu.quant_recipe").map(String::as_str),
        Some("media-speed")
    );
    assert_eq!(
        meta.get("dubu.quant_format").map(String::as_str),
        Some("w8a8-int8-convrot")
    );
    let w = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight")
        .unwrap();
    assert_eq!(w.dtype, "I8");
    assert_eq!(w.shape, vec![256, 512]);
    let ws = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
        .unwrap();
    assert_eq!(ws.dtype, "F32");
    assert_eq!(ws.shape, vec![256, 1]);
    let cq = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.comfy_quant")
        .unwrap();
    assert_eq!(cq.dtype, "U8");
    let mut f = File::open(&out_int8).unwrap();
    f.seek(SeekFrom::Start(base + cq.start as u64)).unwrap();
    let mut cq_bytes = vec![0u8; cq.end - cq.start];
    f.read_exact(&mut cq_bytes).unwrap();
    let cq_val: Value = serde_json::from_slice(&cq_bytes).unwrap();
    assert_eq!(cq_val["format"], "int8_tensorwise");
    assert_eq!(cq_val["convrot"], true);
    assert_eq!(cq_val["convrot_groupsize"], 256);

    // 2) FP8 E4M3FN Scaled
    let cfg_fp8 = MediaQuantConfig {
        format: MediaQuantFormat::Fp8E4M3Scaled,
        ..MediaQuantConfig::default()
    };
    let rep_fp8 = quantize_media_safetensors(&in_path, &out_fp8, &cfg_fp8).unwrap();
    assert_eq!(rep_fp8.quantized_tensors, 1);
    assert!(rep_fp8.aggregate_psnr_db > 32.0);
    let (_, _, entries_fp8) = read_single_safetensors_header(&out_fp8).unwrap();
    let w_fp8 = entries_fp8
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight")
        .unwrap();
    assert_eq!(w_fp8.dtype, "F8_E4M3");
    let ws_fp8 = entries_fp8
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
        .unwrap();
    assert_eq!(ws_fp8.dtype, "F32");
    assert!(ws_fp8.shape.is_empty());
}

#[test]
fn magi2_moe_expert_policy_skip_list_and_3d_roundtrip() {
    let cfg = MediaQuantConfig::default();
    // 3D MoE experts and DiT linears must be quantized
    assert!(should_quantize_media_tensor(
        "block.layers.2.mlp.moe_mlp.W_gate_up",
        "BF16",
        &[4, 512, 256],
        &cfg
    ));
    assert!(should_quantize_media_tensor(
        "block.layers.2.mlp.moe_mlp.W_down",
        "BF16",
        &[4, 256, 512],
        &cfg
    ));
    assert!(should_quantize_media_tensor(
        "block.layers.0.attention.linear_qkv.weight",
        "BF16",
        &[1024, 512],
        &cfg
    ));
    // Skip-list: mHC, router, expert_bias, sinks, norms, linear_g, pre/post adapters
    for skip in [
        "block.layers.2.mhc_attn.proj.weight",
        "block.layers.2.mhc_mlp.bias",
        "block.layers.2.mlp.moe_mlp.router.weight",
        "block.layers.2.mlp.moe_mlp.router.expert_bias",
        "block.layers.2.attention.sinks",
        "block.layers.2.attention.linear_g.weight",
        "block.layers.2.attention.q_norm.weight",
        "block.layers.2.attention.k_norm.weight",
        "block.layers.2.mlp.pre_norm.weight",
        "pre_adapter.video_embedder.weight",
        "pre_adapter.audio_embedder.weight",
        "pre_adapter.text_embedder.weight",
        "post_adapter.final_linear_video.weight",
        "post_adapter.final_linear_audio.weight",
        "block.layers.2.mlp.moe_mlp.gate",
    ] {
        assert!(
            !should_quantize_media_tensor(skip, "F32", &[512, 512], &cfg),
            "MAGI-2 tensor must stay unquantized: {skip}"
        );
    }

    // Streaming roundtrip on synthetic 3D W_gate_up + W_down + skipped router/mHC
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("magi2_mini.safetensors");
    let out_i8 = tmp.path().join("magi2_mini_int8.safetensors");
    let out_fp8 = tmp.path().join("magi2_mini_fp8.safetensors");

    let e_gu = lcg_gaussianish(2 * 256 * 256, 101);
    let e_dn = lcg_gaussianish(2 * 256 * 256, 202);
    let mhc = lcg_gaussianish(256 * 256, 303);
    let router = lcg_gaussianish(256 * 256, 404);
    let to_bf16 = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|&x| bf16::from_f32(x).to_le_bytes())
            .collect()
    };
    let b_gu = to_bf16(&e_gu);
    let b_dn = to_bf16(&e_dn);
    let b_mhc = to_bf16(&mhc);
    let b_rt = to_bf16(&router);
    let o1 = b_gu.len();
    let o2 = o1 + b_dn.len();
    let o3 = o2 + b_mhc.len();
    let o4 = o3 + b_rt.len();
    let hdr = serde_json::to_vec(&json!({
        "block.layers.2.mlp.moe_mlp.W_gate_up": { "dtype": "BF16", "shape": [2, 256, 256], "data_offsets": [0, o1] },
        "block.layers.2.mlp.moe_mlp.W_down": { "dtype": "BF16", "shape": [2, 256, 256], "data_offsets": [o1, o2] },
        "block.layers.2.mhc_attn.proj.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [o2, o3] },
        "block.layers.2.mlp.moe_mlp.router.weight": { "dtype": "BF16", "shape": [256, 256], "data_offsets": [o3, o4] }
    }))
    .unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr);
    raw.extend_from_slice(&b_gu);
    raw.extend_from_slice(&b_dn);
    raw.extend_from_slice(&b_mhc);
    raw.extend_from_slice(&b_rt);
    std::fs::write(&in_path, &raw).unwrap();

    let rep_i8 = quantize_media_safetensors(&in_path, &out_i8, &cfg).unwrap();
    assert_eq!(rep_i8.quantized_tensors, 2);
    assert_eq!(rep_i8.preserved_tensors, 2);
    assert!(rep_i8.aggregate_psnr_db > 45.0);
    let (_, _, entries_i8) = read_single_safetensors_header(&out_i8).unwrap();
    let w_gu = entries_i8
        .iter()
        .find(|e| e.name == "block.layers.2.mlp.moe_mlp.W_gate_up")
        .unwrap();
    assert_eq!(w_gu.dtype, "I8");
    assert_eq!(w_gu.shape, vec![2, 256, 256]);
    let ws_gu = entries_i8
        .iter()
        .find(|e| e.name == "block.layers.2.mlp.moe_mlp.W_gate_up.weight_scale")
        .unwrap();
    assert_eq!(ws_gu.dtype, "F32");
    assert_eq!(ws_gu.shape, vec![2, 256, 1]);

    let cfg_fp8 = MediaQuantConfig {
        format: MediaQuantFormat::Fp8E4M3Scaled,
        ..MediaQuantConfig::default()
    };
    let rep_fp8 = quantize_media_safetensors(&in_path, &out_fp8, &cfg_fp8).unwrap();
    assert_eq!(rep_fp8.quantized_tensors, 2);
    assert_eq!(rep_fp8.preserved_tensors, 2);
    assert!(rep_fp8.aggregate_psnr_db > 32.0);
}

#[test]
fn svdquant_parse_rank_validation_and_ids() {
    for rank in [16usize, 32, 64] {
        let fmt = MediaQuantFormat::parse(&format!("svdquant-w4a4-r{rank}")).unwrap();
        assert_eq!(fmt, MediaQuantFormat::SvdQuantW4A4 { rank });
        assert_eq!(fmt, MediaQuantFormat::svdquant_w4a4(rank).unwrap());
        assert_eq!(fmt.id(), format!("svdquant-w4a4-r{rank}"));
        assert_eq!(fmt.filename_suffix(), format!("svdquant_w4a4_r{rank}"));
    }
    assert!(MediaQuantFormat::parse("svdquant-w4a4-r8").is_err());
    assert!(MediaQuantFormat::parse("svdquant-w4a4-r128").is_err());
    assert!(MediaQuantFormat::parse("svdquant-w4a4").is_err());
    assert!(MediaQuantFormat::parse("SVDQUANT-W4A4-R64").is_ok());
    assert!(MediaQuantFormat::svdquant_w4a4(0).is_err());
    assert!(MediaQuantFormat::svdquant_w4a4(24).is_err());
    assert!(validate_svdquant_rank(32).is_ok());
    assert!(validate_svdquant_rank(48).is_err());
}

#[test]
fn w4_symmetric_packing_handles_odd_cols_and_zero_rows() {
    let rows = 3usize;
    let cols = 7usize;
    let mut mat = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            mat[r * cols + c] = ((r * cols + c) as f32 - 7.0) * 0.4;
        }
    }
    // Row 1 is all zero to exercise zero-division-safe scaling.
    for c in 0..cols {
        mat[cols + c] = 0.0;
    }
    let (packed, scales) = quantize_w4_symmetric_per_row(&mat, rows, cols).unwrap();
    assert_eq!(packed.len(), rows * cols.div_ceil(2));
    assert_eq!(scales.len(), rows);
    assert!(scales.iter().all(|s| s.is_finite() && *s > 0.0));
    // Odd column count pads the high nibble of each row's final byte with zero.
    for r in 0..rows {
        assert_eq!(packed[(r + 1) * cols.div_ceil(2) - 1] & 0xF0, 0);
    }
    assert_eq!(scales[1], 1e-12);
    let recon = dequantize_w4_symmetric_per_row(&packed, &scales, rows, cols).unwrap();
    assert!(recon[cols..2 * cols].iter().all(|&v| v == 0.0));
    let (_, _, max_err) = distortion_metrics(&mat, &recon).unwrap();
    assert!(max_err < 0.4, "max_err={max_err}");

    // All-zero matrix stays zero and finite.
    let zeros = vec![0.0f32; 4 * 5];
    let (zp, zs) = quantize_w4_symmetric_per_row(&zeros, 4, 5).unwrap();
    assert!(zp.iter().all(|&b| b == 0));
    assert!(zs.iter().all(|&s| s == 1e-12));
    let zr = dequantize_w4_symmetric_per_row(&zp, &zs, 4, 5).unwrap();
    assert!(zr.iter().all(|&v| v == 0.0));
}

fn hadamard_basis(n: usize) -> Vec<f32> {
    debug_assert!(n.is_power_of_two());
    let inv = 1.0 / (n as f32).sqrt();
    let mut out = vec![0.0f32; n * n];
    for i in 0..n {
        for j in 0..n {
            let sign = if (i & j).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            out[i * n + j] = sign * inv;
        }
    }
    out
}

#[test]
fn svdquant_beats_naive_w4_and_improves_with_rank_on_outliers() {
    let n = 64usize;
    let had = hadamard_basis(n);
    let base = lcg_gaussianish(n * n, 0x5D_A4);
    let mut w: Vec<f32> = base.iter().map(|&v| v * 0.1).collect();
    // Dense rank-48 exponentially decaying spike stack (an outlier-spiked spectrum).
    for k in 0..48usize {
        let amp = 20.0f32 * 0.85f32.powi(k as i32);
        let u = &had[k * n..(k + 1) * n];
        for i in 0..n {
            let ui = u[i];
            let row = &mut w[i * n..(i + 1) * n];
            for (j, cell) in row.iter_mut().enumerate() {
                *cell += amp * ui * u[j];
            }
        }
    }

    // Naive W4 without the low-rank branch.
    let (naive_q, naive_scales) = quantize_w4_symmetric_per_row(&w, n, n).unwrap();
    let naive_recon = dequantize_w4_symmetric_per_row(&naive_q, &naive_scales, n, n).unwrap();
    let (naive_psnr, _naive_sqnr, _) = distortion_metrics(&w, &naive_recon).unwrap();

    let r16 = quantize_svdquant_w4a4(&w, n, n, 16).unwrap();
    let r32 = quantize_svdquant_w4a4(&w, n, n, 32).unwrap();
    let r64 = quantize_svdquant_w4a4(&w, n, n, 64).unwrap();
    for (result, rank) in [(&r16, 16), (&r32, 32), (&r64, 64)] {
        assert_eq!(result.rows, n);
        assert_eq!(result.cols, n);
        assert_eq!(result.rank, rank);
        assert_eq!(result.packed_cols, n / 2);
        assert_eq!(result.packed_q.len(), n * result.packed_cols);
        assert_eq!(result.scales.len(), n);
        assert_eq!(result.l_f16.len(), n * rank);
        assert_eq!(result.r_f16.len(), rank * n);
        let recon = reconstruct_svdquant_w4a4(result).unwrap();
        let (psnr, sqnr, max_err) = distortion_metrics(&w, &recon).unwrap();
        assert!((psnr - result.psnr_db).abs() < 1e-9);
        assert!((sqnr - result.sqnr_db).abs() < 1e-9);
        assert!((max_err - result.max_abs_err).abs() < 1e-9);
    }
    assert!(
        r64.psnr_db >= r32.psnr_db && r32.psnr_db >= r16.psnr_db,
        "PSNR must be monotonic with rank: r16={:.2}, r32={:.2}, r64={:.2}",
        r16.psnr_db,
        r32.psnr_db,
        r64.psnr_db
    );
    assert!(
        r16.psnr_db > naive_psnr + 3.0,
        "SVDQuant r16 ({:.2} dB) must beat naive W4 ({naive_psnr:.2} dB)",
        r16.psnr_db
    );
    assert!(r16.sqnr_db > 10.0 && r64.sqnr_db > r16.sqnr_db);

    // Determinism: identical inputs reproduce identical packed/f16 factors.
    let repeat = quantize_svdquant_w4a4(&w, n, n, 16).unwrap();
    assert_eq!(repeat.packed_q, r16.packed_q);
    assert_eq!(repeat.scales, r16.scales);
    assert_eq!(repeat.l_f16, r16.l_f16);
    assert_eq!(repeat.r_f16, r16.r_f16);
}

#[test]
fn svdquant_guards_invalid_inputs_odd_dims_and_zero_matrices() {
    let small = lcg_gaussianish(8 * 17, 17);
    assert!(quantize_svdquant_w4a4(&small, 8, 17, 8).is_err());
    assert!(quantize_svdquant_w4a4(&small, 8, 17, 128).is_err());
    assert!(quantize_svdquant_w4a4(&small, 8, 16, 16).is_err());

    // Odd in_dim packing.
    let odd = quantize_svdquant_w4a4(&small, 8, 17, 16).unwrap();
    assert_eq!(odd.packed_cols, 9);
    assert_eq!(odd.packed_q.len(), 8 * 9);
    for r in 0..8 {
        assert_eq!(odd.packed_q[(r + 1) * 9 - 1] & 0xF0, 0);
    }
    let odd_recon = reconstruct_svdquant_w4a4(&odd).unwrap();
    assert_eq!(odd_recon.len(), 8 * 17);
    assert!(odd_recon.iter().all(|v| v.is_finite()));

    // NaN / Inf rejection.
    let mut nan_w = small.clone();
    nan_w[3] = f32::NAN;
    assert!(quantize_svdquant_w4a4(&nan_w, 8, 17, 16).is_err());
    let mut inf_w = small.clone();
    inf_w[5] = f32::INFINITY;
    assert!(quantize_svdquant_w4a4(&inf_w, 8, 17, 16).is_err());

    // All-zero matrix is safe and reports perfect reconstruction.
    let zeros = vec![0.0f32; 8 * 17];
    let z = quantize_svdquant_w4a4(&zeros, 8, 17, 16).unwrap();
    assert!(z.psnr_db >= 120.0);
    assert!(z.sqnr_db >= 120.0);
    assert_eq!(z.max_abs_err, 0.0);
    assert!(z.packed_q.iter().all(|&b| b == 0));
    assert!(z.scales.iter().all(|s| s.is_finite() && *s > 0.0));
    assert!(
        reconstruct_svdquant_w4a4(&z)
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );

    // Rank larger than the matrix rank zero-pads extra factor slots.
    let tiny = lcg_gaussianish(4 * 4, 7);
    let padded = quantize_svdquant_w4a4(&tiny, 4, 4, 16).unwrap();
    for i in 0..4 {
        for a in 4..16 {
            assert_eq!(padded.l_f16[i * 16 + a], f16::from_f32(0.0));
        }
    }
    for (idx, &v) in padded.r_f16.iter().enumerate() {
        if idx / 4 >= 4 {
            assert_eq!(v, f16::from_f32(0.0));
        }
    }
}

#[test]
fn svdquant_entrypoints_reject_invalid_direct_rank_before_output() {
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("invalid_rank_input.safetensors");
    let out_path = tmp.path().join("invalid_rank_output.safetensors");
    let payload = vec![0u8; 16 * 16 * 4];
    let hdr = serde_json::to_vec(&json!({
        "__metadata__": { "format": "pt" },
        "blocks.0.attn.to_q.weight": {
            "dtype": "F32",
            "shape": [16, 16],
            "data_offsets": [0, payload.len()]
        }
    }))
    .unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hdr);
    raw.extend_from_slice(&payload);
    std::fs::write(&in_path, &raw).unwrap();

    let cfg = MediaQuantConfig {
        format: MediaQuantFormat::SvdQuantW4A4 { rank: 8 },
        min_elements: 16,
        min_dim: 16,
        write_receipt: true,
    };
    assert!(analyze_media_safetensors(&in_path, &cfg).is_err());
    let err = quantize_media_safetensors(&in_path, &out_path, &cfg).unwrap_err();
    assert!(
        err.to_string().contains("invalid SVDQuant rank"),
        "unexpected error: {err}"
    );
    assert!(!out_path.exists());
    assert!(!out_path.with_extension("receipt.json").exists());
    assert!(!out_path.with_extension("safetensors.tmp").exists());
}

#[test]
fn svdquant_reconstruction_rejects_non_finite_factors_and_overflow() {
    let w = lcg_gaussianish(8 * 16, 99);
    let base = quantize_svdquant_w4a4(&w, 8, 16, 16).unwrap();
    assert!(
        reconstruct_svdquant_w4a4(&base)
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
    );

    let mut nan_l = base.clone();
    nan_l.l_f16[0] = f16::from_f32(f32::NAN);
    assert!(reconstruct_svdquant_w4a4(&nan_l).is_err());
    let mut inf_l = base.clone();
    inf_l.l_f16[3] = f16::from_f32(f32::INFINITY);
    assert!(reconstruct_svdquant_w4a4(&inf_l).is_err());
    let mut nan_r = base.clone();
    nan_r.r_f16[1] = f16::from_f32(f32::NAN);
    assert!(reconstruct_svdquant_w4a4(&nan_r).is_err());
    let mut inf_r = base.clone();
    inf_r.r_f16[2] = f16::from_f32(f32::INFINITY);
    assert!(reconstruct_svdquant_w4a4(&inf_r).is_err());
    let mut nan_scale = base.clone();
    nan_scale.scales[0] = f32::NAN;
    assert!(reconstruct_svdquant_w4a4(&nan_scale).is_err());
    let mut inf_scale = base.clone();
    inf_scale.scales[0] = f32::INFINITY;
    assert!(reconstruct_svdquant_w4a4(&inf_scale).is_err());

    let mut overflow = base.clone();
    for b in overflow.packed_q[..overflow.packed_cols].iter_mut() {
        *b = 0x77;
    }
    overflow.scales[0] = f32::MAX;
    assert!(overflow.scales[0].is_finite());
    assert!(reconstruct_svdquant_w4a4(&overflow).is_err());
}

#[test]
fn svdquant_safetensors_roundtrip_emits_metadata_and_receipt() {
    let tmp = tempfile::tempdir().unwrap();
    let in_path = tmp.path().join("mini_dit_bf16.safetensors");
    let out_path = tmp.path().join("mini_dit_svdquant.safetensors");

    let linear_f32 = lcg_gaussianish(128 * 256, 5150);
    let linear_bf16: Vec<u8> = linear_f32
        .iter()
        .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let norm_bf16: Vec<u8> = vec![1.0f32; 128]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();
    let time_bf16: Vec<u8> = vec![0.25f32; 128 * 128]
        .into_iter()
        .flat_map(|v| bf16::from_f32(v).to_le_bytes())
        .collect();

    let off0 = 0usize;
    let off1 = linear_bf16.len();
    let off2 = off1 + norm_bf16.len();
    let off3 = off2 + time_bf16.len();
    let hdr = serde_json::to_vec(&json!({
        "__metadata__": { "format": "pt" },
        "blocks.0.attn.to_q.weight": { "dtype": "BF16", "shape": [128, 256], "data_offsets": [off0, off1] },
        "blocks.0.norm1.weight": { "dtype": "BF16", "shape": [128], "data_offsets": [off1, off2] },
        "time_embed.0.weight": { "dtype": "BF16", "shape": [128, 128], "data_offsets": [off2, off3] }
    }))
    .unwrap();
    let mut raw_file = Vec::new();
    raw_file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    raw_file.extend_from_slice(&hdr);
    raw_file.extend_from_slice(&linear_bf16);
    raw_file.extend_from_slice(&norm_bf16);
    raw_file.extend_from_slice(&time_bf16);
    std::fs::write(&in_path, &raw_file).unwrap();

    let cfg = MediaQuantConfig {
        format: MediaQuantFormat::svdquant_w4a4(16).unwrap(),
        min_elements: 16_384,
        min_dim: 128,
        write_receipt: true,
    };
    let plan = analyze_media_safetensors(&in_path, &cfg).unwrap();
    assert_eq!(plan.quantized_tensors, 1);
    assert_eq!(plan.preserved_tensors, 2);
    assert!(plan.estimated_output_payload_bytes > 0);
    assert_eq!(plan.format, "svdquant-w4a4-r16");

    let rep = quantize_media_safetensors(&in_path, &out_path, &cfg).unwrap();
    assert_eq!(rep.format, "svdquant-w4a4-r16");
    assert_eq!(rep.quantized_tensors, 1);
    assert_eq!(rep.preserved_tensors, 2);
    assert_eq!(rep.output_sha256.len(), 64);
    assert!(
        rep.aggregate_psnr_db > 20.0,
        "psnr={}",
        rep.aggregate_psnr_db
    );
    assert!(rep.aggregate_sqnr_db.is_finite());
    assert_eq!(rep.sample_tensors.len(), 1);
    assert_eq!(rep.sample_tensors[0].dst_format, "svdquant-w4a4-r16");
    assert_eq!(rep.sample_tensors[0].group_size, Some(16));

    let receipt_path = out_path.with_extension("receipt.json");
    assert!(receipt_path.is_file());
    let receipt_val: Value =
        serde_json::from_slice(&std::fs::read(&receipt_path).unwrap()).unwrap();
    let disk_bytes = std::fs::read(&out_path).unwrap();
    let disk_sha256 = hex::encode(Sha256::digest(&disk_bytes));
    assert_eq!(disk_sha256, rep.output_sha256);
    assert_eq!(disk_sha256, receipt_val["output_sha256"].as_str().unwrap());
    assert_eq!(disk_bytes.len() as u64, rep.output_bytes);
    assert_eq!(receipt_val["format"], "svdquant-w4a4-r16");
    assert!(
        (receipt_val["aggregate_psnr_db"].as_f64().unwrap() - rep.aggregate_psnr_db).abs() < 1e-9
    );
    assert!(
        (receipt_val["aggregate_sqnr_db"].as_f64().unwrap() - rep.aggregate_sqnr_db).abs() < 1e-9
    );

    let (base, meta, entries) = read_single_safetensors_header(&out_path).unwrap();
    assert_eq!(
        meta.get("dubu.quant_format").map(String::as_str),
        Some("svdquant-w4a4-r16")
    );
    assert_eq!(
        meta.get("dubu.svdquant_rank").map(String::as_str),
        Some("16")
    );
    let w = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight")
        .unwrap();
    assert_eq!(w.dtype, "U8");
    assert_eq!(w.shape, vec![128, 128]);
    let ws = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.weight_scale")
        .unwrap();
    assert_eq!(ws.dtype, "F32");
    assert_eq!(ws.shape, vec![128, 1]);
    let svd_l = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.svd_l")
        .unwrap();
    assert_eq!(svd_l.dtype, "F16");
    assert_eq!(svd_l.shape, vec![128, 16]);
    let svd_r = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.svd_r")
        .unwrap();
    assert_eq!(svd_r.dtype, "F16");
    assert_eq!(svd_r.shape, vec![16, 256]);
    let cq = entries
        .iter()
        .find(|e| e.name == "blocks.0.attn.to_q.comfy_quant")
        .unwrap();
    assert_eq!(cq.dtype, "U8");
    let mut f = File::open(&out_path).unwrap();
    f.seek(SeekFrom::Start(base + cq.start as u64)).unwrap();
    let mut cq_bytes = vec![0u8; cq.end - cq.start];
    f.read_exact(&mut cq_bytes).unwrap();
    let cq_val: Value = serde_json::from_slice(&cq_bytes).unwrap();
    assert_eq!(cq_val["format"], "svdquant_w4a4");
    assert_eq!(cq_val["rank"], 16);
    assert_eq!(cq_val["weight_bits"], 4);
    assert_eq!(cq_val["symmetric"], true);
    assert_eq!(cq_val["low_rank_dtype"], "f16");
    // Packed low-rank factors decode as finite FP16 values.
    assert_eq!(svd_l.end - svd_l.start, 128 * 16 * 2);
    assert_eq!(svd_r.end - svd_r.start, 16 * 256 * 2);

    let read_entry = |e: &InputTensorEntry| -> Vec<u8> {
        let mut f = File::open(&out_path).unwrap();
        f.seek(SeekFrom::Start(base + e.start as u64)).unwrap();
        let mut buf = vec![0u8; e.end - e.start];
        f.read_exact(&mut buf).unwrap();
        buf
    };
    let packed_q = read_entry(w);
    let scale_bytes = read_entry(ws);
    let l_bytes = read_entry(svd_l);
    let r_bytes = read_entry(svd_r);
    assert_eq!(packed_q.len(), 128 * 128);
    assert_eq!(scale_bytes.len(), 128 * 4);
    assert_eq!(l_bytes.len(), 128 * 16 * 2);
    assert_eq!(r_bytes.len(), 16 * 256 * 2);
    let scales: Vec<f32> = scale_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let l_f16: Vec<f16> = l_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c))
        .collect();
    let r_f16: Vec<f16> = r_bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| f16::from_le_bytes(*c))
        .collect();
    let disk_result = SvdQuantW4A4Result {
        rows: 128,
        cols: 256,
        rank: 16,
        packed_cols: 128,
        packed_q,
        scales,
        l_f16,
        r_f16,
        psnr_db: 0.0,
        sqnr_db: 0.0,
        max_abs_err: 0.0,
    };
    let reconstructed = reconstruct_svdquant_w4a4(&disk_result).unwrap();
    assert_eq!(reconstructed.len(), 128 * 256);
    assert!(reconstructed.iter().all(|v| v.is_finite()));
    let reference: Vec<f32> = linear_bf16
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| bf16::from_le_bytes(*c).to_f32())
        .collect();
    let (psnr_db, sqnr_db, max_abs_err) = distortion_metrics(&reference, &reconstructed).unwrap();
    assert!(psnr_db.is_finite() && sqnr_db.is_finite());
    assert!(
        (receipt_val["aggregate_psnr_db"].as_f64().unwrap() - psnr_db).abs() < 1e-9,
        "receipt PSNR mismatch: {} vs {psnr_db}",
        receipt_val["aggregate_psnr_db"]
    );
    assert!(
        (receipt_val["aggregate_sqnr_db"].as_f64().unwrap() - sqnr_db).abs() < 1e-9,
        "receipt SQNR mismatch: {} vs {sqnr_db}",
        receipt_val["aggregate_sqnr_db"]
    );
    assert_eq!(
        receipt_val["max_abs_err"].as_f64().unwrap() as f32,
        max_abs_err
    );
    let sample = &receipt_val["sample_tensors"][0];
    assert!((sample["psnr_db"].as_f64().unwrap() - psnr_db).abs() < 1e-9);
    assert!((sample["sqnr_db"].as_f64().unwrap() - sqnr_db).abs() < 1e-9);
}

#[test]
fn svdquant_lora_compat_composes_without_double_counting_scales() {
    let rows = 16usize;
    let cols = 32usize;
    let base_rank = 16usize;
    let lora_rank = 4usize;
    let lora_scale = 0.75f32;
    let w = lcg_gaussianish(rows * cols, 4242);
    let result = quantize_svdquant_w4a4(&w, rows, cols, base_rank).unwrap();
    let base_recon = reconstruct_svdquant_w4a4(&result).unwrap();

    let l_f16: Vec<f16> = (0..rows * lora_rank)
        .map(|i| f16::from_f32(((i % 13) as f32 - 6.0) * 0.03))
        .collect();
    let r_f16: Vec<f16> = (0..lora_rank * cols)
        .map(|i| f16::from_f32(((i % 17) as f32 - 8.0) * 0.02))
        .collect();
    let lora = SvdQuantLoraDelta::new(
        rows,
        cols,
        lora_rank,
        l_f16.clone(),
        r_f16.clone(),
        lora_scale,
    )
    .unwrap();

    let composed = reconstruct_svdquant_w4a4_with_lora(&result, Some(&lora)).unwrap();
    assert_eq!(composed.len(), rows * cols);
    assert!(composed.iter().all(|v| v.is_finite()));
    // Each element is exactly base + scale * L * R; base W4 row scales do not touch LoRA.
    for i in 0..rows {
        for j in 0..cols {
            let mut delta = 0.0f64;
            for a in 0..lora_rank {
                let lv = f64::from(l_f16[i * lora_rank + a].to_f32());
                let rv = f64::from(r_f16[a * cols + j].to_f32());
                delta += lv * rv * f64::from(lora_scale);
            }
            let idx = i * cols + j;
            let expected = f64::from(base_recon[idx]) + delta;
            assert!(
                (f64::from(composed[idx]) - expected).abs() < 1e-4,
                "LoRA composition mismatch at {idx}: {expected} vs {}",
                composed[idx]
            );
        }
    }

    let report = svdquant_lora_compat_check(&result, Some(&lora)).unwrap();
    assert!(report.finite);
    assert_eq!(report.base_rank, base_rank);
    assert_eq!(report.lora_rank, Some(lora_rank));
    assert_eq!(report.effective_low_rank_rank, base_rank + lora_rank);
    assert!((report.lora_scale - lora_scale).abs() < 1e-6);
    assert!(report.composition_max_abs_diff < 1e-6);
    assert!(report.lora_delta_bytes > 0);

    let no_lora = svdquant_lora_compat_check(&result, None).unwrap();
    assert!(no_lora.finite);
    assert_eq!(no_lora.lora_rank, None);
    assert_eq!(no_lora.effective_low_rank_rank, base_rank);
    assert_eq!(no_lora.lora_delta_bytes, 0);

    // Rank metadata and finite-value guards.
    let mut bad_rank = result.clone();
    bad_rank.rank = 8;
    assert!(svdquant_lora_compat_check(&bad_rank, None).is_err());
    let bad_dims = SvdQuantLoraDelta {
        rows: rows - 1,
        ..lora.clone()
    };
    assert!(svdquant_lora_compat_check(&result, Some(&bad_dims)).is_err());
    let mut bad_scale = lora.clone();
    bad_scale.scale = f32::NAN;
    assert!(svdquant_lora_compat_check(&result, Some(&bad_scale)).is_err());
    let mut nan_lora = lora.clone();
    nan_lora.l_f16[0] = f16::from_f32(f32::NAN);
    assert!(svdquant_lora_compat_check(&result, Some(&nan_lora)).is_err());
    let mut inf_lora = lora.clone();
    inf_lora.r_f16[0] = f16::from_f32(f32::INFINITY);
    assert!(svdquant_lora_compat_check(&result, Some(&inf_lora)).is_err());
    assert!(
        SvdQuantLoraDelta::new(
            rows,
            cols,
            lora_rank,
            l_f16.clone(),
            r_f16.clone(),
            f32::INFINITY
        )
        .is_err()
    );
    assert!(
        SvdQuantLoraDelta::new(rows, cols, 0, vec![], r_f16, lora_scale).is_err(),
        "zero LoRA rank must be rejected"
    );
}

#[test]
fn parse_and_validate_comfy_quant_enforces_schema() {
    let int8_ok = parse_and_validate_comfy_quant(
        br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"schema_version":1}"#,
        "blk.0.attn.q.comfy_quant",
    )
    .unwrap();
    assert_eq!(int8_ok.format, "int8_tensorwise");
    assert!(int8_ok.convrot);
    assert_eq!(int8_ok.convrot_groupsize, Some(256));
    assert_eq!(int8_ok.schema_version, Some(1));
    assert_eq!(int8_ok.rank, None);

    for g in [16usize, 64, 256] {
        let raw =
            format!(r#"{{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":{g}}}"#);
        assert!(parse_and_validate_comfy_quant(raw.as_bytes(), "k").is_ok());
    }
    assert!(
        parse_and_validate_comfy_quant(br#"{"format":"int8_tensorwise","convrot":true}"#, "k")
            .is_ok()
    );
    assert!(parse_and_validate_comfy_quant(br#"{"format":"float8_e4m3fn"}"#, "k").is_ok());
    for r in [16usize, 32, 64] {
        let raw = format!(
            r#"{{"format":"svdquant_w4a4","rank":{r},"weight_bits":4,"symmetric":true,"low_rank_dtype":"f16"}}"#
        );
        let parsed = parse_and_validate_comfy_quant(raw.as_bytes(), "k").unwrap();
        assert_eq!(parsed.rank, Some(r));
    }

    // Invalid format, schema_version, convrot_groupsize, rank, and JSON syntax.
    assert!(parse_and_validate_comfy_quant(br#"{"format":"nf4_unknown"}"#, "k").is_err());
    assert!(
        parse_and_validate_comfy_quant(br#"{"format":"int8_tensorwise","schema_version":2}"#, "k")
            .is_err()
    );
    assert!(
        parse_and_validate_comfy_quant(
            br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128}"#,
            "k"
        )
        .is_err()
    );
    assert!(
        parse_and_validate_comfy_quant(br#"{"format":"svdquant_w4a4","rank":8}"#, "k").is_err()
    );
    assert!(parse_and_validate_comfy_quant(b"{not-json", "k").is_err());

    // MediaQuantFormat::tier mapping.
    assert_eq!(
        MediaQuantFormat::W8A8Int8ConvRot { group_size: 256 }.tier(),
        crate::core::dtype::QuantFormatTier::Production
    );
    assert_eq!(
        MediaQuantFormat::Fp8E4M3Scaled.tier(),
        crate::core::dtype::QuantFormatTier::Production
    );
    assert_eq!(
        MediaQuantFormat::SvdQuantW4A4 { rank: 32 }.tier(),
        crate::core::dtype::QuantFormatTier::Experimental
    );
}

#[test]
fn w8a8_int8_convrot_with_lora_preserves_linearity_and_snr() {
    let rows = 32usize;
    let cols = 256usize;
    let rank = 8usize;
    let group_size = 64usize;
    let scale = 0.35f32;

    let w = lcg_gaussianish(rows * cols, 777);
    let lora_b = lcg_gaussianish(rows * rank, 888);
    let lora_a = lcg_gaussianish(rank * cols, 999);

    let mut delta_w = vec![0.0f32; rows * cols];
    apply_lora_delta_f32(&mut delta_w, rows, cols, &lora_b, &lora_a, rank, scale).unwrap();
    let mut w_plus_dw = w.clone();
    apply_lora_delta_f32(&mut w_plus_dw, rows, cols, &lora_b, &lora_a, rank, scale).unwrap();

    // Verify linearity of H_G: (W + ΔW) H_G == W H_G + ΔW H_G.
    for r in 0..rows {
        let mut lhs = w_plus_dw[r * cols..(r + 1) * cols].to_vec();
        let mut w_rot = w[r * cols..(r + 1) * cols].to_vec();
        let mut dw_rot = delta_w[r * cols..(r + 1) * cols].to_vec();
        for grp in lhs.chunks_exact_mut(group_size) {
            apply_regular_hadamard_block_inplace(grp).unwrap();
        }
        for grp in w_rot.chunks_exact_mut(group_size) {
            apply_regular_hadamard_block_inplace(grp).unwrap();
        }
        for grp in dw_rot.chunks_exact_mut(group_size) {
            apply_regular_hadamard_block_inplace(grp).unwrap();
        }
        for c in 0..cols {
            let rhs = w_rot[c] + dw_rot[c];
            assert!(
                (lhs[c] - rhs).abs() < 1e-5,
                "H_G linearity mismatch at ({r},{c}): {} vs {rhs}",
                lhs[c]
            );
        }
    }

    let (q_i8, scales) = quantize_w8a8_int8_convrot_with_lora(
        &w, rows, cols, group_size, &lora_b, &lora_a, rank, scale,
    )
    .unwrap();
    let recon = dequantize_w8a8_int8_convrot(&q_i8, &scales, rows, cols, group_size).unwrap();
    let (psnr_db, sqnr_db, max_abs_err) = distortion_metrics(&w_plus_dw, &recon).unwrap();
    assert!(
        sqnr_db >= 40.0,
        "W8A8 ConvRot+LoRA SQNR too low: {sqnr_db:.2} dB (psnr={psnr_db:.2}, max_err={max_abs_err})"
    );
    assert!(
        psnr_db >= 48.0,
        "W8A8 ConvRot+LoRA PSNR too low: {psnr_db:.2} dB (sqnr={sqnr_db:.2}, max_err={max_abs_err})"
    );

    // Shape validation guards.
    let mut short_w = vec![0.0f32; rows * cols - 1];
    assert!(apply_lora_delta_f32(&mut short_w, rows, cols, &lora_b, &lora_a, rank, scale).is_err());
    let mut ok_w = w.clone();
    assert!(apply_lora_delta_f32(&mut ok_w, rows, cols, &lora_b, &lora_a, 0, scale).is_err());
    assert!(apply_lora_delta_f32(&mut ok_w, rows, cols, &lora_b, &lora_a, rank, f32::NAN).is_err());
    assert!(
        apply_lora_delta_f32(&mut ok_w, rows, cols, &lora_b[1..], &lora_a, rank, scale).is_err()
    );
    assert!(
        apply_lora_delta_f32(&mut ok_w, rows, cols, &lora_b, &lora_a[1..], rank, scale).is_err()
    );
}
