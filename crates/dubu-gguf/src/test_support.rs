use std::path::{Path, PathBuf};

use dubu_core::quantize_q4_k_row;

use crate::{GgmlType, GgufValue, GgufWriter};

pub struct TempGgufGuard(pub PathBuf);

impl Drop for TempGgufGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let cache = self.0.with_file_name(format!(
            "{}.dubu-cache",
            self.0.file_name().unwrap_or_default().to_string_lossy()
        ));
        let _ = std::fs::remove_file(cache);
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn write_synthetic_minimax_gguf(
    path: &Path,
    h: usize,
    vocab: usize,
    nkv: usize,
    hd: usize,
    perturb: f32,
    gpt2_tokens: bool,
) {
    let nh = 2usize;
    let dense_inter = 8usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "minimax-m3");
    w.add_u32("minimax-m3.block_count", 1);
    w.add_u32("minimax-m3.embedding_length", h as u32);
    w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
    w.add_u32("minimax-m3.leading_dense_block_count", 1);
    w.add_u32("minimax-m3.attention.head_count", nh as u32);
    w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
    w.add_u32("minimax-m3.attention.key_length", hd as u32);
    w.add_u32("minimax-m3.rope.dimension_count", (hd / 2) as u32);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            let s = if gpt2_tokens {
                match i {
                    0 => "<bos>".to_owned(),
                    1 => "\u{0120}".to_owned(),
                    x if x == vocab - 1 => "<eos>".to_owned(),
                    _ => ((b'a' + (i as u8 - 2)) as char).to_string(),
                }
            } else if i == 0 {
                "<bos>".into()
            } else if i == vocab - 1 {
                "<eos>".into()
            } else {
                format!("t{i}")
            };
            GgufValue::String(s)
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                 name: &str,
                 cols: usize,
                 rows: usize,
                 seed: usize,
                 delta: f32| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + seed * 7) % 13) as f32 - 6.0) * 0.03 + delta)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1, 0.0);
    add_m(&mut tensors, "output.weight", h, vocab, 2, perturb);
    add_v(&mut tensors, "output_norm.weight", h);
    add_v(&mut tensors, "blk.0.attn_norm.weight", h);
    add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3, 0.0);
    add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4, 0.0);
    add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5, 0.0);
    add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6, 0.0);
    add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
    add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
    add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_m(
        &mut tensors,
        "blk.0.ffn_gate.weight",
        h,
        dense_inter,
        7,
        0.0,
    );
    add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8, 0.0);
    add_m(
        &mut tensors,
        "blk.0.ffn_down.weight",
        dense_inter,
        h,
        9,
        perturb,
    );

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }
    w.write_to(path).unwrap();
}

pub fn write_synthetic_qwen3_gguf(
    prefix: &str,
    tag: &str,
    n_layers: usize,
    vocab: usize,
) -> TempGgufGuard {
    let hidden = 256usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;

    let mk = |seed: f32, r: usize, c: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for row in 0..r {
            let vals: Vec<f32> = (0..c)
                .map(|col| ((row * c + col) as f32 * seed).sin() * 0.1)
                .collect();
            out.extend_from_slice(&quantize_q4_k_row(&vals).unwrap());
        }
        out
    };
    let mv = |len: usize| -> Vec<u8> { f32_bytes(&vec![1.0f32; len]) };

    let eos_id = (vocab - 1) as u32;
    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            if i == 0 {
                GgufValue::String("<|im_start|>".into())
            } else if i as u32 == eos_id {
                GgufValue::String("<|im_end|>".into())
            } else {
                GgufValue::String(format!("t{i}"))
            }
        })
        .collect();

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
    w.add_kv("tokenizer.ggml.model", GgufValue::String("gpt2".into()));
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(tokens));
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_id));

    let emb = mk(0.02, vocab, hidden);
    let out_w = mk(0.03, vocab, hidden);
    let out_n = mv(hidden);
    w.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::Q4_K,
        &emb,
    );
    w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
    w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_n);

    let mut layer_tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
    for l in 0..n_layers {
        let s = 1.0 + l as f32 * 0.13;
        layer_tensors.push((
            format!("blk.{l}.attn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            mv(hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_q.weight"),
            vec![hidden, n_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.011 * s, n_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_k.weight"),
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.012 * s, n_kv_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_v.weight"),
            vec![hidden, n_kv_heads * head_dim],
            GgmlType::Q4_K,
            mk(0.013 * s, n_kv_heads * head_dim, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_q_norm.weight"),
            vec![head_dim],
            GgmlType::F32,
            mv(head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_k_norm.weight"),
            vec![head_dim],
            GgmlType::F32,
            mv(head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.attn_output.weight"),
            vec![n_heads * head_dim, hidden],
            GgmlType::Q4_K,
            mk(0.014 * s, hidden, n_heads * head_dim),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_norm.weight"),
            vec![hidden],
            GgmlType::F32,
            mv(hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_gate.weight"),
            vec![hidden, inter],
            GgmlType::Q4_K,
            mk(0.015 * s, inter, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_up.weight"),
            vec![hidden, inter],
            GgmlType::Q4_K,
            mk(0.016 * s, inter, hidden),
        ));
        layer_tensors.push((
            format!("blk.{l}.ffn_down.weight"),
            vec![inter, hidden],
            GgmlType::Q4_K,
            mk(0.017 * s, hidden, inter),
        ));
    }
    for (name, dims, dtype, bytes) in &layer_tensors {
        w.add_tensor(name, dims.clone(), *dtype, bytes);
    }

    let path = std::env::temp_dir().join(format!("{prefix}_{tag}_{}.gguf", std::process::id()));
    w.write_to(&path).unwrap();
    TempGgufGuard(path)
}
