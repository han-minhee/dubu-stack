use super::adapter::{MappedTarget, map_hf_lora_key_to_gguf};
use super::*;
use crate::models::scratch::WeightMatrix;
use dubu_core::core::{DType, dequantize_row, quantize_q8_0_row, repack_q8_0_bytes};
use dubu_kernels::kernels::Device;
use half::f16;

use dubu_kernels::kernels::BackendPreference;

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

#[test]
fn host_lora_roundtrip_and_arch_key_mapping() {
    use crate::models::config::{FrontierConfig, ModelArch, ModelConfig, NemoChonkConfig};

    let dir = std::env::temp_dir().join(format!("dubu_host_lora_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut cfg = ModelConfig {
        arch: ModelArch::NemoChonk,
        n_layers: 2,
        hidden_size: 32,
        intermediate_size: 64,
        expert_intermediate_size: 32,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 8,
        vocab_size: 64,
        max_context_len: 128,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_neox: true,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 0,
        n_experts_used: 0,
        frontier: FrontierConfig::default(),
    };
    cfg.frontier.nemochonk = NemoChonkConfig {
        is_gdp: vec![true, false],
        ..NemoChonkConfig::default()
    };

    assert_eq!(
        map_gguf_lora_key_to_hf_for_arch("blk.0.attn_output.weight", ModelArch::NemoChonk, &cfg)
            .as_deref(),
        Some("base_model.model.model.language_model.layers.0.self_attn.out_proj")
    );
    assert_eq!(
        map_gguf_lora_key_to_hf_for_arch("blk.1.attn_output.weight", ModelArch::NemoChonk, &cfg)
            .as_deref(),
        Some("base_model.model.model.language_model.layers.1.self_attn.o_proj")
    );
    assert_eq!(
        map_gguf_lora_key_to_hf_for_arch("blk.1.ffn_down_shexp.weight", ModelArch::NemoChonk, &cfg)
            .as_deref(),
        Some("base_model.model.model.language_model.layers.1.mlp.shared_experts.down_proj")
    );
    assert_eq!(
        map_gguf_lora_key_to_hf_for_arch("blk.1.ffn_latent_up.weight", ModelArch::NemoChonk, &cfg)
            .as_deref(),
        Some("base_model.model.model.language_model.layers.1.mlp.fc2_latent_proj")
    );
    assert_eq!(
        map_gguf_lora_key_to_hf_for_arch("blk.1.ffn_down.weight", ModelArch::MuseGlimmer, &cfg)
            .as_deref(),
        Some("base_model.model.model.language_model.layers.1.mlp.down_proj")
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.language_model.layers.0.self_attn.out_proj"),
        Some(MappedTarget::Matrix("blk.0.attn_output.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.language_model.layers.0.mlp.shared_experts.down_proj"),
        Some(MappedTarget::Matrix("blk.0.ffn_down_shexp.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.language_model.layers.0.mlp.fc2_latent_proj"),
        Some(MappedTarget::Matrix("blk.0.ffn_latent_up.weight".into()))
    );
    assert_eq!(
        map_hf_lora_key_to_gguf("model.language_model.layers.0.mlp.routed_expert_up_proj"),
        Some(MappedTarget::Matrix("blk.0.ffn_latent_up.weight".into()))
    );

    // Mixed-rank GGUF save/load must preserve exact effective delta scale * B @ A.
    let in_dim = 16usize;
    let out_dim = 12usize;
    let p0 = HostLoraPair {
        target: "blk.0.attn_output.weight".into(),
        r: 2,
        in_dim,
        out_dim,
        alpha: 4.0,
        use_rslora: false,
        a_f32: (0..2 * in_dim)
            .map(|i| (i as f32 * 0.13).sin() * 0.25)
            .collect(),
        b_f32: (0..out_dim * 2)
            .map(|i| (i as f32 * 0.17).cos() * 0.25)
            .collect(),
    };
    let p1 = HostLoraPair {
        target: "blk.1.ffn_latent_up.weight".into(),
        r: 4,
        in_dim,
        out_dim,
        alpha: 4.0,
        use_rslora: false,
        a_f32: (0..4 * in_dim)
            .map(|i| (i as f32 * 0.11).cos() * 0.2)
            .collect(),
        b_f32: (0..out_dim * 4)
            .map(|i| (i as f32 * 0.19).sin() * 0.2)
            .collect(),
    };
    let p2 = HostLoraPair {
        target: "blk.0.ffn_down.weight".into(),
        r: 1,
        in_dim,
        out_dim,
        alpha: 2.0,
        use_rslora: false,
        a_f32: (0..in_dim).map(|i| (i as f32 * 0.23).sin() * 0.3).collect(),
        b_f32: (0..out_dim)
            .map(|i| (i as f32 * 0.29).cos() * 0.3)
            .collect(),
    };
    let gguf_path = dir.join("mixed.gguf");
    save_lora_gguf(
        &[p0.clone(), p1.clone(), p2.clone()],
        LoraDtype::F32,
        &gguf_path,
    )
    .unwrap();
    let loaded_gguf = load_lora_host_f32(&gguf_path).unwrap();
    assert_eq!(loaded_gguf.len(), 3);
    for orig in [&p0, &p1, &p2] {
        let got = &loaded_gguf[&orig.target];
        assert_eq!((got.r, got.in_dim, got.out_dim), (orig.r, in_dim, out_dim));
        let mut max_err = 0.0f32;
        for row in 0..out_dim {
            for col in 0..in_dim {
                let mut e_orig = 0.0f32;
                let mut e_got = 0.0f32;
                for k in 0..orig.r {
                    e_orig += orig.b_f32[row * orig.r + k] * orig.a_f32[k * in_dim + col];
                    e_got += got.b_f32[row * got.r + k] * got.a_f32[k * in_dim + col];
                }
                max_err =
                    max_err.max((e_orig * orig.base_scale() - e_got * got.base_scale()).abs());
            }
        }
        assert!(max_err < 1e-5, "GGUF roundtrip delta err={max_err}");
    }

    // PEFT save/load roundtrip for NemoChonk and MuseGlimmer.
    let peft_nc = dir.join("peft_nc");
    save_lora_peft(
        &[p0.clone(), p1.clone()],
        ModelArch::NemoChonk,
        &cfg,
        LoraDtype::F32,
        &peft_nc,
    )
    .unwrap();
    let loaded_nc = load_lora_host_f32(&peft_nc).unwrap();
    assert!(loaded_nc.contains_key("blk.0.attn_output.weight"));
    assert!(loaded_nc.contains_key("blk.1.ffn_latent_up.weight"));

    let peft_mg = dir.join("peft_mg");
    let mg_pair = HostLoraPair {
        target: "blk.1.ffn_down.weight".into(),
        ..p0.clone()
    };
    save_lora_peft(
        &[mg_pair],
        ModelArch::MuseGlimmer,
        &cfg,
        LoraDtype::F32,
        &peft_mg,
    )
    .unwrap();
    let loaded_mg = load_lora_host_f32(&peft_mg).unwrap();
    assert!(loaded_mg.contains_key("blk.1.ffn_down.weight"));

    let _ = std::fs::remove_dir_all(&dir);
}
