use super::*;
use crate::state::is_fatal_device_error;
use dubu_core::core::quantize_q4_k_row;
use dubu_core::gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_engine::engine::LoraDtype;
use dubu_kernels::kernels::{BackendPreference, Device};
use dubu_kv::kv::KvDType;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

mod compat_endpoints;
mod endpoints;
mod parsing;
mod policy;
mod protocol_webui;
mod responses_ws;

pub(super) fn write_tiny_qwen3_gguf(path: &std::path::Path) {
    let hidden = 256usize;
    let inter = 512usize;
    let n_heads = 4usize;
    let n_kv_heads = 2usize;
    let head_dim = 64usize;
    let vocab = 32usize;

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
    let mv = |len: usize| -> Vec<u8> { bytemuck::cast_slice(&vec![1.0f32; len]).to_vec() };

    let emb = mk(0.02, vocab, hidden);
    let out_w = mk(0.03, vocab, hidden);
    let out_n = mv(hidden);
    let an = mv(hidden);
    let q = mk(0.011, n_heads * head_dim, hidden);
    let k = mk(0.012, n_kv_heads * head_dim, hidden);
    let v = mk(0.013, n_kv_heads * head_dim, hidden);
    let qn = mv(head_dim);
    let kn = mv(head_dim);
    let o = mk(0.014, hidden, n_heads * head_dim);
    let fnm = mv(hidden);
    let fg = mk(0.015, inter, hidden);
    let fu = mk(0.016, inter, hidden);
    let fd = mk(0.017, hidden, inter);

    let tokens: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            if i == 0 {
                GgufValue::String("<|im_start|>".into())
            } else if i == 1 {
                GgufValue::String("<|im_end|>".into())
            } else {
                GgufValue::String(format!("t{i}"))
            }
        })
        .collect();

    let mut w = GgufWriter::new();
    w.add_kv("general.architecture", GgufValue::String("qwen3".into()));
    w.add_kv("qwen3.block_count", GgufValue::U32(1));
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
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(1));

    w.add_tensor(
        "token_embd.weight",
        vec![hidden, vocab],
        GgmlType::Q4_K,
        &emb,
    );
    w.add_tensor("output.weight", vec![hidden, vocab], GgmlType::Q4_K, &out_w);
    w.add_tensor("output_norm.weight", vec![hidden], GgmlType::F32, &out_n);
    w.add_tensor("blk.0.attn_norm.weight", vec![hidden], GgmlType::F32, &an);
    w.add_tensor(
        "blk.0.attn_q.weight",
        vec![hidden, n_heads * head_dim],
        GgmlType::Q4_K,
        &q,
    );
    w.add_tensor(
        "blk.0.attn_k.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::Q4_K,
        &k,
    );
    w.add_tensor(
        "blk.0.attn_v.weight",
        vec![hidden, n_kv_heads * head_dim],
        GgmlType::Q4_K,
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
        GgmlType::Q4_K,
        &o,
    );
    w.add_tensor("blk.0.ffn_norm.weight", vec![hidden], GgmlType::F32, &fnm);
    w.add_tensor(
        "blk.0.ffn_gate.weight",
        vec![hidden, inter],
        GgmlType::Q4_K,
        &fg,
    );
    w.add_tensor(
        "blk.0.ffn_up.weight",
        vec![hidden, inter],
        GgmlType::Q4_K,
        &fu,
    );
    w.add_tensor(
        "blk.0.ffn_down.weight",
        vec![inter, hidden],
        GgmlType::Q4_K,
        &fd,
    );
    w.write_to(path).unwrap();
}

pub(super) async fn http_req(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> String {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await.unwrap();
    resp
}
