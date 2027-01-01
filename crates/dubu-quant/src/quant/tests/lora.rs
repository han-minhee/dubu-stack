use super::super::*;
use super::GUARD_TEST_LOCK;
use dubu_core::core::ShardFile;
use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_models::models::{HostLoraPair, LoadOptions, LoraDtype, TransformerModel, save_lora_gguf};

#[test]
fn run_quantize_with_lora_folds_delta_into_shard() {
    let _serial = GUARD_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let n_layers = 1usize;
    let hidden = 32usize;
    let inter = 64usize;
    let n_heads = 2usize;
    let n_kv_heads = 2usize;
    let head_dim = 16usize;
    let vocab = 24usize;

    let dir = std::env::temp_dir().join(format!("dubu_quantize_lora_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let gen_f32 = |seed: f32, rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| ((i as f32) * seed + 0.17).sin() * 0.12)
            .collect()
    };
    let to_bytes = |v: &[f32]| -> Vec<u8> { bytemuck::cast_slice(v).to_vec() };

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
    w.add_kv("qwen3.block_count", GgufValue::U32(n_layers as u32));
    w.add_kv("qwen3.embedding_length", GgufValue::U32(hidden as u32));
    w.add_kv("qwen3.feed_forward_length", GgufValue::U32(inter as u32));
    w.add_kv("qwen3.attention.head_count", GgufValue::U32(n_heads as u32));
    w.add_kv(
        "qwen3.attention.head_count_kv",
        GgufValue::U32(n_kv_heads as u32),
    );
    w.add_kv(
        "qwen3.attention.key_length",
        GgufValue::U32(head_dim as u32),
    );
    w.add_kv(
        "qwen3.attention.layer_norm_rms_epsilon",
        GgufValue::F32(1e-6),
    );
    w.add_kv("qwen3.rope.freq_base", GgufValue::F32(10_000.0));

    let emb = to_bytes(&gen_f32(0.03, vocab, hidden));
    let out_w = to_bytes(&gen_f32(0.02, vocab, hidden));
    let on = to_bytes(&vec![1.0f32; hidden]);
    let an = to_bytes(&vec![1.0f32; hidden]);
    let q = to_bytes(&gen_f32(0.04, n_heads * head_dim, hidden));
    let k = to_bytes(&gen_f32(0.05, n_kv_heads * head_dim, hidden));
    let v = to_bytes(&gen_f32(0.06, n_kv_heads * head_dim, hidden));
    let qn = to_bytes(&vec![1.0f32; head_dim]);
    let kn = to_bytes(&vec![1.0f32; head_dim]);
    let o_base = gen_f32(0.07, hidden, n_heads * head_dim);
    let o_b = to_bytes(&o_base);
    let fnm = to_bytes(&vec![1.0f32; hidden]);
    let gate = to_bytes(&gen_f32(0.08, inter, hidden));
    let up = to_bytes(&gen_f32(0.09, inter, hidden));
    let down = to_bytes(&gen_f32(0.10, hidden, inter));

    w.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::F32,
        &emb,
    );
    w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::F32, &out_w);
    w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &on);
    w.add_tensor("blk.0.attn_norm.weight", vec![hidden], GgmlType::F32, &an);
    w.add_tensor(
        "blk.0.attn_q.weight",
        vec![hidden, n_heads * head_dim],
        GgmlType::F32,
        &q,
    );
    w.add_tensor(
        "blk.0.attn_k.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::F32,
        &k,
    );
    w.add_tensor(
        "blk.0.attn_v.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::F32,
        &v,
    );
    w.add_tensor(
        "blk.0.attn_q_norm.weight",
        vec![head_dim],
        GgmlType::F32,
        &qn,
    );
    w.add_tensor(
        "blk.0.attn_k_norm.weight",
        vec![head_dim],
        GgmlType::F32,
        &kn,
    );
    w.add_tensor(
        "blk.0.attn_output.weight",
        vec![n_heads * head_dim, hidden],
        GgmlType::F32,
        &o_b,
    );
    w.add_tensor("blk.0.ffn_norm.weight", vec![hidden], GgmlType::F32, &fnm);
    w.add_tensor(
        "blk.0.ffn_gate.weight",
        vec![hidden, inter],
        GgmlType::F32,
        &gate,
    );
    w.add_tensor(
        "blk.0.ffn_up.weight",
        vec![hidden, inter],
        GgmlType::F32,
        &up,
    );
    w.add_tensor(
        "blk.0.ffn_down.weight",
        vec![inter, hidden],
        GgmlType::F32,
        &down,
    );
    let gguf_path = dir.join("model.gguf");
    w.write_to(&gguf_path).unwrap();

    let r = 2usize;
    let alpha = 4.0f32;
    let pair = HostLoraPair {
        target: "blk.0.attn_output.weight".into(),
        r,
        in_dim: hidden,
        out_dim: hidden,
        alpha,
        use_rslora: false,
        a_f32: (0..r * hidden)
            .map(|i| ((i as f32) * 0.21).sin() * 0.3)
            .collect(),
        b_f32: (0..hidden * r)
            .map(|i| ((i as f32) * 0.19).cos() * 0.3)
            .collect(),
    };
    let lora_path = dir.join("adapter.gguf");
    save_lora_gguf(std::slice::from_ref(&pair), LoraDtype::F32, &lora_path).unwrap();

    let out_base = dir.join("out_base");
    let out_lora = dir.join("out_lora");
    for (out, lora) in [(&out_base, None), (&out_lora, Some(lora_path.clone()))] {
        run_quantize(QuantizeOptions {
            input: gguf_path.clone(),
            imatrix: None,
            tp: 1,
            recipe: "budget".into(),
            output_dir: out.clone(),
            threads: 0,
            analyze: false,
            budget_gb: Some(20.0),
            workload: "general".into(),
            ctx: Some(64),
            batch: 1,
            d_over_n: None,
            block_ldlq: false,
            e2e_qp: false,
            gsq: false,
            empirical: false,
            hessians: None,
            sensitivity: None,
            lora,
        })
        .unwrap();
    }

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let sh_base = ShardFile::open(out_base.join("model.dubu")).unwrap();
    let sh_lora = ShardFile::open(out_lora.join("model.dubu")).unwrap();
    let m_base =
        TransformerModel::from_uma_shard_dist(dev.clone(), &sh_base, &LoadOptions::default(), None)
            .unwrap();
    let m_lora =
        TransformerModel::from_uma_shard_dist(dev, &sh_lora, &LoadOptions::default(), None)
            .unwrap();
    let (_, _, w_base) = m_base
        .dequantize_heretic_target("blk.0.attn_output.weight")
        .unwrap();
    let (_, _, w_lora) = m_lora
        .dequantize_heretic_target("blk.0.attn_output.weight")
        .unwrap();

    let scale = pair.base_scale();
    let mut max_err = 0.0f32;
    let mut max_delta = 0.0f32;
    for row in 0..hidden {
        for col in 0..hidden {
            let mut d = 0.0f32;
            for kk in 0..r {
                d += pair.b_f32[row * r + kk] * pair.a_f32[kk * hidden + col];
            }
            let expected_delta = scale * d;
            max_delta = max_delta.max(expected_delta.abs());
            let actual_delta = w_lora[row * hidden + col] - w_base[row * hidden + col];
            max_err = max_err.max((actual_delta - expected_delta).abs());
        }
    }
    assert!(
        max_delta > 0.05,
        "expected non-trivial delta, got {max_delta}"
    );
    assert!(max_err < 0.03, "quantize --lora delta err={max_err}");

    let _ = std::fs::remove_dir_all(&dir);
}
