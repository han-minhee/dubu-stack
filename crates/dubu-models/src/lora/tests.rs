use super::adapter::{MappedTarget, map_hf_lora_key_to_gguf};
use super::*;
use crate::scratch::WeightMatrix;
use dubu_core::{DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes};
use dubu_kernels::Device;
use half::f16;

use dubu_kernels::BackendPreference;

#[test]
fn hf_lora_key_mapping_covers_qwen4_and_moe() {
    assert_eq!(
        map_hf_lora_key_to_gguf("base_model.model.model.layers.3.self_attn.q_proj"),
        Some(MappedTarget::Matrix("blk.3.attn_q.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.layers.0.linear_attn.in_proj_qkvz"),
        Some(MappedTarget::Matrix("blk.0.attn_qkv_gate.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.layers.5.linear_attn.out_proj"),
        Some(MappedTarget::Matrix("blk.5.ssm_out.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.layers.2.mlp.shared_expert.down_proj"),
        Some(MappedTarget::Matrix("blk.2.ffn_down_shexp.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.layers.1.mlp.experts.42.gate_proj"),
        Some(MappedTarget::ExpertSlice(
            "blk.1.ffn_gate_exps.weight".into(),
            42
        ))
    );
}

#[test]
fn synthetic_gguf_and_peft_safetensors_roundtrip() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let dir = std::env::temp_dir().join("dubu_lora_loader_test");
    let _ = std::fs::create_dir_all(&dir);

    // 1. PEFT safetensors directory roundtrip
    let r = 8usize;
    let in_dim = 64usize;
    let out_dim = 128usize;
    let alpha = 16.0f32;
    std::fs::write(
        dir.join("adapter_config.json"),
        serde_json::json!({
            "r": r,
            "lora_alpha": alpha,
            "use_rslora": false,
            "use_dora": false
        })
        .to_string(),
    )
    .unwrap();

    let a_vals: Vec<f32> = (0..r * in_dim)
        .map(|i| (i as f32 * 0.01).sin() * 0.1)
        .collect();
    let b_vals: Vec<f32> = (0..out_dim * r)
        .map(|i| (i as f32 * 0.02).cos() * 0.1)
        .collect();
    let mut raw_data = Vec::new();
    for &v in &a_vals {
        raw_data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    let b_start = raw_data.len();
    for &v in &b_vals {
        raw_data.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    let hdr_str = serde_json::json!({
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": {
            "dtype": "F16",
            "shape": [r, in_dim],
            "data_offsets": [0, b_start]
        },
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": {
            "dtype": "F16",
            "shape": [out_dim, r],
            "data_offsets": [b_start, raw_data.len()]
        }
    })
    .to_string();
    let mut st_bytes = Vec::new();
    st_bytes.extend_from_slice(&(hdr_str.len() as u64).to_le_bytes());
    st_bytes.extend_from_slice(hdr_str.as_bytes());
    st_bytes.extend_from_slice(&raw_data);
    std::fs::write(dir.join("adapter_model.safetensors"), st_bytes).unwrap();

    let peft = LoraAdapter::load(&dev, &dir, None, 1.0, LoraExecMode::Auto, None).unwrap();
    let q_pair = peft.pairs.get("blk.0.attn_q.weight").unwrap();
    assert_eq!(q_pair.r, 8);
    assert_eq!(q_pair.in_dim, 64);
    assert_eq!(q_pair.out_dim, 128);
    assert!((q_pair.base_scale - 2.0).abs() < 1e-6);

    // 2. MergedQ8 & MergedBf16 shadow merge parity on Q8_0SoA
    let mut raw_q8 = Vec::new();
    let mut base_f32 = vec![0.0f32; out_dim * in_dim];
    for row in 0..out_dim {
        let vf: Vec<f32> = (0..in_dim)
            .map(|c| (((row * 17 + c * 11) % 97) as f32 - 48.0) * 0.02)
            .collect();
        let rb = quantize_q8_0_row(&vf).unwrap();
        dequantize_row(
            DType::Q8_0,
            &rb,
            &mut base_f32[row * in_dim..(row + 1) * in_dim],
        )
        .unwrap();
        raw_q8.extend_from_slice(&rb);
    }
    let rep = repack_q8_0_bytes(&raw_q8, out_dim, in_dim, false).unwrap();
    let base_mat = WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_vec_u8(rep.qs),
        scales: dev.create_u32_from_vec_u8(rep.scales),
        rows: out_dim,
        cols: in_dim,
        qs_row_stride_u32: rep.qs_row_stride_u32,
        scales_per_row_u32: rep.scales_per_row_u32,
    };
    let merged_q8 = merge_weight_matrix_q8_0(&dev, &base_mat, q_pair, 1.0).unwrap();
    let merged_bf16 = merge_weight_matrix_bf16(&dev, &base_mat, q_pair, 1.0).unwrap();
    assert!(matches!(merged_q8, WeightMatrix::Q8_0SoA { .. }));
    assert!(matches!(merged_bf16, WeightMatrix::Bf16Packed { .. }));

    let x = dev.create_f32(
        &(0..in_dim)
            .map(|i| (i as f32 * 0.05).sin())
            .collect::<Vec<_>>(),
    );
    let y_unmerged = dev.empty_f32(out_dim);
    base_mat.linear(&dev, &x, &y_unmerged, &dev.empty_f32(1024), 1);
    q_pair.apply_single(
        &dev,
        &x,
        &y_unmerged,
        &dev.empty_f32(64),
        1,
        out_dim,
        LoraExecMode::Auto,
        1.0,
    );
    let y_mq8 = dev.empty_f32(out_dim);
    merged_q8.linear(&dev, &x, &y_mq8, &dev.empty_f32(1024), 1);
    let y_mbf = dev.empty_f32(out_dim);
    merged_bf16.linear(&dev, &x, &y_mbf, &dev.empty_f32(1024), 1);

    let hu = dev.read_f32(&y_unmerged).unwrap();
    let hq = dev.read_f32(&y_mq8).unwrap();
    let hb = dev.read_f32(&y_mbf).unwrap();
    let d_q8 = hu
        .iter()
        .zip(hq.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let d_bf = hu
        .iter()
        .zip(hb.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(d_q8 < 5e-2, "MergedQ8 diff={d_q8}");
    assert!(d_bf < 5e-2, "MergedBf16 diff={d_bf}");

    let _ = std::fs::remove_dir_all(&dir);
}
