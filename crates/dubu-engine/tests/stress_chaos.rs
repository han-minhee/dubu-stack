use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use dubu_core::quantize_q4_k_row;
use dubu_dist::inproc::create_inproc_world;
use dubu_dist::{ParallelMode, WireDType};
use dubu_engine::{
    BatcherConfig, ContinuousBatcher, Engine, EngineConfig, GenerateParams, KvCompactionMode,
    KvCompactionParams, LcgRng, LoraDtype, LoraExecMode, sample_top_k_p, sample_top_k_p_pairs,
};
use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::BackendPreference;
use dubu_kv::KvDType;
use dubu_models::{LoraTargetPreset, generate_synthetic_lora_gguf};
use tokio::sync::mpsc;

struct TempFileGuard(std::path::PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
        let cache = self.0.with_file_name(format!(
            "{}.dubu-cache",
            self.0.file_name().unwrap_or_default().to_string_lossy()
        ));
        let _ = std::fs::remove_file(cache);
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn write_synthetic_minimax_gguf(tag: &str, h: usize, vocab: usize) -> std::path::PathBuf {
    let nh = 2usize;
    let nkv = 2usize;
    let hd = 32usize;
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
    w.add_u32("minimax-m3.rope.dimension_count", 16);
    w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
    w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == vocab - 1 {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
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
                 seed: usize| {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i + seed * 7) % 13) as f32 - 6.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
    add_m(&mut tensors, "output.weight", h, vocab, 2);
    add_v(&mut tensors, "output_norm.weight", h);
    add_v(&mut tensors, "blk.0.attn_norm.weight", h);
    add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
    add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
    add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
    add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
    add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
    add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
    add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_m(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
    add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
    add_m(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_chaos_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

#[test]
fn sampling_handles_nan_inf_overflow_and_empty_inputs() {
    let mut rng = LcgRng::new(42);
    assert_eq!(
        sample_top_k_p_pairs(&mut Vec::new(), 1.0, 0, 1.0, &mut rng),
        0
    );

    // NaN must NEVER beat finite logits.
    for _ in 0..16 {
        let tok = sample_top_k_p(&[1.0, 5.0, f32::NAN, 2.0], 0.8, 4, 0.9, &mut rng);
        assert_ne!(tok, 2, "NaN logit was selected");
    }

    // Huge logit with tiny temperature must not overflow to Inf - Inf = NaN.
    let tok_big = sample_top_k_p(&[1e35, 1.0], 1e-5, 2, 0.9, &mut rng);
    assert_eq!(tok_big, 0);

    // +Inf wins cleanly.
    let tok_inf = sample_top_k_p(&[1.0, f32::INFINITY, f32::NAN], 0.7, 0, 1.0, &mut rng);
    assert_eq!(tok_inf, 1);

    // Non-finite temperature / top_p never panic or pick NaN.
    let tok_nan_t = sample_top_k_p(&[1.0, 2.0, f32::NAN], f32::NAN, 0, f32::NAN, &mut rng);
    assert_ne!(tok_nan_t, 2);
}

#[test]
fn batch_greedy_error_does_not_leak_kv_blocks() {
    let path = write_synthetic_minimax_gguf("batch_leak", 32, 16);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        max_context_len: 64,
        max_batch: 4,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &path, cfg).unwrap());

    // Error in generate_batch_greedy (bad token id / prompt > max_context_len) must leave 0 KV blocks used.
    assert!(
        engine
            .generate_batch_greedy(&[vec![1, 2], vec![999]], 4)
            .is_err()
    );
    assert_eq!(engine.kv_used_blocks(), 0);
    assert!(engine.generate_batch_greedy(&[vec![1; 128]], 4).is_err());
    assert_eq!(engine.kv_used_blocks(), 0);

    // Mid-decode error (forward_decode_batch_gpu unsupported on MiniMaxM3) must also free all prefill-allocated KV blocks.
    assert!(
        engine
            .generate_batch_greedy(&[vec![1, 2], vec![3, 4]], 2)
            .is_err()
    );
    assert_eq!(engine.kv_used_blocks(), 0);

    // Healthy batched greedy with max_tokens=1 succeeds cleanly and returns KV used to 0.
    let (res, _) = engine
        .generate_batch_greedy(&[vec![1, 2], vec![3, 4]], 1)
        .unwrap();
    assert_eq!(res.len(), 2);
    assert_eq!(engine.kv_used_blocks(), 0);

    let _ = std::fs::remove_file(&path);
}

#[test]
fn distributed_tp2_non_greedy_sampling_completes_without_deadlock() {
    let path = write_synthetic_minimax_gguf("tp2_nongreedy", 32, 16);
    let comms = create_inproc_world(2, WireDType::F32);
    let p0 = path.clone();
    let p1 = path.clone();
    let c0 = comms[0].clone();
    let c1 = comms[1].clone();

    let h1 = std::thread::spawn(move || {
        let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            max_context_len: 64,
            max_batch: 4,
            ..EngineConfig::default()
        };
        let eng =
            Engine::load_with_comm(dev, &p1, cfg, Some(c1), ParallelMode::TensorParallel, None)
                .unwrap();
        eng.run_worker_loop().unwrap();
    });

    let t0 = Instant::now();
    let dev0 = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg0 = EngineConfig {
        max_context_len: 64,
        max_batch: 4,
        ..EngineConfig::default()
    };
    let eng0 = Engine::load_with_comm(
        dev0,
        &p0,
        cfg0,
        Some(c0),
        ParallelMode::TensorParallel,
        None,
    )
    .unwrap();

    // Historically deadlocked on rank 0 taking sample_gumbel/filter_top_candidates shortcuts while workers waited in read_logits!
    let (ids, _stats) = eng0
        .generate_tokens(
            &[1, 2, 3],
            &GenerateParams {
                max_tokens: 3,
                temperature: 0.7,
                top_k: 0,
                top_p: 1.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap();
    assert!(!ids.is_empty());
    eng0.shutdown_workers().unwrap();
    h1.join().unwrap();
    assert!(t0.elapsed() < Duration::from_secs(15));

    let _ = std::fs::remove_file(&path);
}

fn write_synthetic_qwen3_gguf(tag: &str, vocab: usize) -> TempFileGuard {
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
    w.add_kv("tokenizer.ggml.eos_token_id", GgufValue::U32(eos_id));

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

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_qwen3_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    TempFileGuard(path)
}

fn write_synthetic_qwen4_gguf(tag: &str, vocab: usize) -> TempFileGuard {
    let h = 16usize;
    let n_layers = 2usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 16usize;
    let rot_dim = 8usize;
    let hc = 2usize;
    let hc_rank = 4usize;
    let dk = 8usize;
    let dv = 8usize;
    let nkh = 2usize;
    let nvh = 2usize;
    let d_conv = 3usize;
    let conv_ch = dk * nkh * 2 + dv * nvh;
    let val_dim = dv * nvh;
    let idx_h = 2usize;
    let idx_d = 8usize;
    let n_experts = 4usize;
    let n_used = 2usize;
    let e_inter = 12usize;
    let s_inter = 8usize;
    let eos_id = (vocab - 1) as u32;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "qwen4exp");
    w.add_u32("qwen4exp.block_count", n_layers as u32);
    w.add_u32("qwen4exp.embedding_length", h as u32);
    w.add_u32("qwen4exp.feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_feed_forward_length", e_inter as u32);
    w.add_u32("qwen4exp.expert_shared_feed_forward_length", s_inter as u32);
    w.add_u32("qwen4exp.expert_count", n_experts as u32);
    w.add_u32("qwen4exp.expert_used_count", n_used as u32);
    w.add_u32("qwen4exp.attention.head_count", nh as u32);
    w.add_u32("qwen4exp.attention.head_count_kv", nkv as u32);
    w.add_u32("qwen4exp.attention.key_length", hd as u32);
    w.add_u32("qwen4exp.rope.dimension_count", rot_dim as u32);
    w.add_f32("qwen4exp.rope.freq_base", 10_000.0);
    w.add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_u32("qwen4exp.dsv4.hc_mult", hc as u32);
    w.add_u32("qwen4exp.full_attention_interval", 2);
    w.add_u32("qwen4exp.ssm.conv_kernel", d_conv as u32);
    w.add_u32("qwen4exp.ssm.group_count", nkh as u32);
    w.add_u32("qwen4exp.ssm.time_step_rank", nvh as u32);
    w.add_u32("qwen4exp.ssm.state_size", dk as u32);
    w.add_u32("qwen4exp.attention.indexer.head_count", idx_h as u32);
    w.add_u32("qwen4exp.attention.indexer.key_length", idx_d as u32);
    w.add_u32("qwen4exp.attention.indexer.kpool", 2);
    w.add_u32("qwen4exp.attention.indexer.top_k", 4);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i as u32 == eos_id {
                "<eos>".into()
            } else {
                format!("t{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", eos_id);

    let mut seed = 1usize;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_mat = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   seed: &mut usize,
                   name: &str,
                   cols: usize,
                   rows: usize| {
        *seed += 1;
        let s = *seed;
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + s * 13) % 19) as f32 - 9.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_3d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                  seed: &mut usize,
                  name: &str,
                  cols: usize,
                  rows: usize,
                  slices: usize| {
        *seed += 1;
        let s = *seed;
        let data: Vec<f32> = (0..slices * rows * cols)
            .map(|i| (((i * 11 + s * 5) % 17) as f32 - 8.0) * 0.03)
            .collect();
        ts.push((name.to_owned(), vec![cols, rows, slices], f32_bytes(&data)));
    };
    let add_vec = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };

    add_mat(&mut tensors, &mut seed, "token_embd.weight", h, vocab);
    add_mat(&mut tensors, &mut seed, "output.weight", h, vocab);
    add_vec(&mut tensors, "hc_head_norm.weight", h);
    add_mat(
        &mut tensors,
        &mut seed,
        "hc_head_down.weight",
        hc * h,
        hc_rank,
    );
    add_mat(&mut tensors, &mut seed, "hc_head_up.weight", hc_rank, hc);

    for l in 0..n_layers {
        for pfx in [format!("blk.{l}.hc_attn"), format!("blk.{l}.hc_ffn")] {
            add_vec(&mut tensors, &format!("{pfx}_norm.weight"), h);
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_down.weight"),
                hc * h,
                hc_rank,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_up.weight"),
                hc_rank,
                hc,
            );
            add_mat(
                &mut tensors,
                &mut seed,
                &format!("{pfx}_inject.weight"),
                hc * h,
                hc,
            );
        }
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_inp.weight"),
            h,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_exps.weight"),
            h,
            e_inter,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_up_exps.weight"),
            h,
            e_inter,
            n_experts,
        );
        add_3d(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_down_exps.weight"),
            e_inter,
            h,
            n_experts,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_shexp.weight"),
            h,
            s_inter,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_up_shexp.weight"),
            h,
            s_inter,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_down_shexp.weight"),
            s_inter,
            h,
        );
        add_mat(
            &mut tensors,
            &mut seed,
            &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
            h,
            1,
        );
    }

    add_mat(&mut tensors, &mut seed, "blk.0.attn_qkv.weight", h, conv_ch);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.0.attn_gate.weight",
        h,
        val_dim,
    );
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_beta.weight", h, nvh);
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_alpha.weight", h, nvh);
    add_vec(&mut tensors, "blk.0.ssm_dt.bias", nvh);
    add_vec(&mut tensors, "blk.0.ssm_a", nvh);
    add_vec(&mut tensors, "blk.0.ssm_conv1d.weight", d_conv * conv_ch);
    add_vec(&mut tensors, "blk.0.ssm_norm.weight", dv);
    add_mat(&mut tensors, &mut seed, "blk.0.ssm_out.weight", val_dim, h);

    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_q.weight",
        h,
        2 * nh * hd,
    );
    add_mat(&mut tensors, &mut seed, "blk.1.attn_k.weight", h, nkv * hd);
    add_mat(&mut tensors, &mut seed, "blk.1.attn_v.weight", h, nkv * hd);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_output.weight",
        nh * hd,
        h,
    );
    add_vec(&mut tensors, "blk.1.attn_q_norm.weight", hd);
    add_vec(&mut tensors, "blk.1.attn_k_norm.weight", hd);
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_indexer_q.weight",
        h,
        idx_h * idx_d,
    );
    add_mat(
        &mut tensors,
        &mut seed,
        "blk.1.attn_indexer_k.weight",
        h,
        idx_d,
    );
    add_vec(&mut tensors, "blk.1.attn_indexer_q_norm.weight", idx_d);
    add_vec(&mut tensors, "blk.1.attn_indexer_k_norm.weight", idx_d);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_engine_qwen4_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    TempFileGuard(path)
}

#[test]
fn continuous_batcher_high_concurrency_burst_and_kv_pressure_deferral() {
    let model = write_synthetic_qwen3_gguf("kv_pressure", 64);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    // 64 tokens / 16 block_size = 4 physical KV blocks total.
    let cfg = EngineConfig {
        load_options: dubu_models::LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..dubu_models::LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model.0, cfg).unwrap());
    let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));

    // Each prompt is 20 tokens (2 KV blocks), so at most 2 fit simultaneously in 4 blocks.
    let prompts: Vec<Vec<u32>> = (0..6)
        .map(|k| (0..20).map(|i| 1 + ((k * 7 + i) % 30) as u32).collect())
        .collect();
    let expected: Vec<Vec<u32>> = prompts
        .iter()
        .map(|p| {
            engine
                .generate_tokens_isolated(
                    p,
                    &GenerateParams {
                        max_tokens: 12,
                        temperature: 0.0,
                        ..GenerateParams::default()
                    },
                    None,
                )
                .unwrap()
                .0
        })
        .collect();

    let mut rxs = Vec::with_capacity(24);
    for idx in 0..24 {
        let p = prompts[idx % prompts.len()].clone();
        let exp = expected[idx % prompts.len()].clone();
        let rx = batcher.submit_tokens(
            p,
            GenerateParams {
                max_tokens: 12,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
            None,
        );
        rxs.push((rx, exp));
    }
    for (rx, exp) in rxs {
        let (toks, _stats) = rx
            .blocking_recv()
            .unwrap()
            .expect("KV deferral must prevent OutOfBlocks failures under burst");
        assert_eq!(toks, exp);
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_errors, 0);
    assert_eq!(stats.total_completed, 24);
    assert!(
        stats.peak_active_slots >= 2,
        "expected concurrent batched slots, got stats={stats:?}"
    );
    assert!(
        stats.total_kv_deferrals > 0,
        "expected KV admission deferrals on 4-block pool, got stats={stats:?}"
    );
    drop(batcher);
    assert_eq!(engine.kv_available_blocks(), engine.kv_max_blocks());
}

#[test]
fn continuous_batcher_prefix_cache_reuse_matches_isolated_and_accelerates_prefill() {
    for (name, path_guard) in [
        ("qwen3", write_synthetic_qwen3_gguf("prefix_q3", 64)),
        ("qwen4", write_synthetic_qwen4_gguf("prefix_q4", 64)),
    ] {
        let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: dubu_models::LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..dubu_models::LoadOptions::default()
            },
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            max_batch: 8,
            ..EngineConfig::default()
        };
        let engine = Arc::new(Engine::load(dev, &path_guard.0, cfg).unwrap());
        let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));

        let shared_prefix: Vec<u32> = (1..=32).collect();
        let mut seed_prompt = shared_prefix.clone();
        seed_prompt.extend([40, 41, 42, 43]);

        let params = GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        };
        let (seed_toks, _seed_stats) = batcher
            .generate_tokens_blocking(seed_prompt, params.clone(), None, None)
            .unwrap();
        assert_eq!(seed_toks.len(), 4);

        let mut followups = Vec::new();
        for i in 0..8u32 {
            let mut p = shared_prefix.clone();
            p.extend([45 + i, 46 + i, 47 + i, 48 + i]);
            let exp = engine
                .generate_tokens_isolated(&p, &params, None)
                .unwrap()
                .0;
            followups.push((p, exp));
        }

        let mut handles = Vec::new();
        for (p, exp) in followups {
            let b = Arc::clone(&batcher);
            let gp = params.clone();
            handles.push(std::thread::spawn(move || {
                let (toks, stats) = b.generate_tokens_blocking(p, gp, None, None).unwrap();
                (toks, stats, exp)
            }));
        }
        for h in handles {
            let (toks, stats, exp) = h.join().unwrap();
            assert_eq!(
                toks, exp,
                "{name}: prefix-cached output diverged from isolated"
            );
            assert!(
                stats.prefix_reused_tokens >= 32,
                "{name}: expected >= 32 reused tokens, got {}",
                stats.prefix_reused_tokens
            );
        }

        let bstats = batcher.stats();
        assert!(
            bstats.total_prefix_reused_tokens >= 32 * 8,
            "{name}: stats={bstats:?}"
        );
        drop(batcher);
    }
}

#[test]
fn continuous_batcher_cancellation_storm_and_stream_drop_leaks_zero_kv_blocks() {
    let model = write_synthetic_qwen3_gguf("cancel_storm", 64);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: dubu_models::LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..dubu_models::LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model.0, cfg).unwrap());
    let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));

    let mut handles = Vec::new();
    for idx in 0..40usize {
        let b = Arc::clone(&batcher);
        handles.push(std::thread::spawn(move || {
            let prompt: Vec<u32> = (1..=12).map(|x| ((x + idx) % 50 + 1) as u32).collect();
            let params = GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                ..GenerateParams::default()
            };
            match idx % 3 {
                0 => {
                    let cancel = Arc::new(AtomicBool::new(true));
                    let (toks, _) = b
                        .generate_tokens_blocking(prompt, params, None, Some(cancel))
                        .unwrap();
                    assert!(toks.len() <= 6);
                }
                1 => {
                    let (stx, mut srx) = mpsc::unbounded_channel();
                    let rx = b.submit_tokens(prompt, params, Some(stx), None);
                    let _ = srx.blocking_recv();
                    drop(srx);
                    let _ = rx.blocking_recv();
                }
                _ => {
                    let (toks, stats) = b
                        .generate_tokens_blocking(prompt, params, None, None)
                        .unwrap();
                    assert_eq!(toks.len(), 6);
                    assert_eq!(stats.generated_tokens, 6);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_errors, 0);
    assert!(
        stats.total_cancelled > 0,
        "expected cancelled requests in stats={stats:?}"
    );
    drop(batcher);
    assert_eq!(engine.kv_available_blocks(), engine.kv_max_blocks());
}

#[test]
fn continuous_batcher_dynamic_lora_hot_swap_and_unload_under_load() {
    let model = write_synthetic_qwen4_gguf("lora_hotswap", 32);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: dubu_models::LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..dubu_models::LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model.0, cfg).unwrap());
    let pid = std::process::id();
    let lora_a = TempFileGuard(std::env::temp_dir().join(format!("dubu_stress_lora_a_{pid}.gguf")));
    let lora_b = TempFileGuard(std::env::temp_dir().join(format!("dubu_stress_lora_b_{pid}.gguf")));
    generate_synthetic_lora_gguf(
        Some(&model.0),
        Some(&engine.model.config),
        &lora_a.0,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::AttnDnShared,
        0.2,
        11,
        None,
    )
    .unwrap();
    generate_synthetic_lora_gguf(
        Some(&model.0),
        Some(&engine.model.config),
        &lora_b.0,
        4,
        8.0,
        LoraDtype::Bf16,
        LoraTargetPreset::Attn,
        0.2,
        22,
        None,
    )
    .unwrap();

    engine
        .load_lora_runtime(
            &lora_a.0,
            Some("a".into()),
            1.0,
            LoraExecMode::FusedWave32,
            Some(LoraDtype::Bf16),
        )
        .unwrap();
    engine
        .load_lora_runtime(
            &lora_b.0,
            Some("b".into()),
            1.0,
            LoraExecMode::FusedWave32,
            Some(LoraDtype::Bf16),
        )
        .unwrap();

    let batcher = Arc::new(ContinuousBatcher::new(Arc::clone(&engine), 8));
    let done = Arc::new(AtomicBool::new(false));
    let done_swap = Arc::clone(&done);
    let eng_swap = Arc::clone(&engine);
    let lora_b_path = lora_b.0.clone();
    let swapper = std::thread::spawn(move || {
        for _ in 0..8 {
            if done_swap.load(Ordering::Relaxed) {
                break;
            }
            let _ = eng_swap.unload_lora_runtime("b");
            std::thread::sleep(Duration::from_millis(5));
            let _ = eng_swap.load_lora_runtime(
                &lora_b_path,
                Some("b".into()),
                1.0,
                LoraExecMode::FusedWave32,
                Some(LoraDtype::Bf16),
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    });

    let mut handles = Vec::new();
    for i in 0..18usize {
        let b = Arc::clone(&batcher);
        let adapter = match i % 3 {
            0 => None,
            1 => Some("a".to_owned()),
            _ => Some("b".to_owned()),
        };
        handles.push(std::thread::spawn(move || {
            let params = GenerateParams {
                max_tokens: 6,
                temperature: 0.0,
                lora_adapter: adapter.clone(),
                ..GenerateParams::default()
            };
            let res = b.generate_tokens_blocking(vec![1, 2, 3, 4], params, None, None);
            if adapter.as_deref() != Some("b") {
                let (toks, _) = res.expect("base and stable adapter 'a' must succeed");
                assert_eq!(toks.len(), 6);
            } else {
                // Adapter 'b' may succeed or fail cleanly when unloaded mid-flight.
                if let Ok((toks, _)) = res {
                    assert_eq!(toks.len(), 6);
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    done.store(true, Ordering::Relaxed);
    swapper.join().unwrap();
    drop(batcher);
    assert_eq!(engine.kv_available_blocks(), engine.kv_max_blocks());
}

#[test]
fn continuous_batcher_chunked_prefill_interleaves_without_starving_active_decode() {
    let model = write_synthetic_qwen3_gguf("chunked_prefill", 64);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: dubu_models::LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..dubu_models::LoadOptions::default()
        },
        max_context_len: 128,
        kv_dtype: KvDType::F16,
        max_batch: 4,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model.0, cfg).unwrap());
    let batcher = Arc::new(ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 64,
            prefill_chunk_size: 8,
        },
    ));

    let decode_prompt: Vec<u32> = vec![2, 3, 4, 5];
    let long_prompt_1: Vec<u32> = (1..=48).map(|i| 1 + (i % 50) as u32).collect();
    let long_prompt_2: Vec<u32> = (1..=48).map(|i| 1 + ((i + 13) % 50) as u32).collect();

    let exp_dec = engine
        .generate_tokens_isolated(
            &decode_prompt,
            &GenerateParams {
                max_tokens: 16,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap()
        .0;
    let exp_l1 = engine
        .generate_tokens_isolated(
            &long_prompt_1,
            &GenerateParams {
                max_tokens: 4,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap()
        .0;
    let exp_l2 = engine
        .generate_tokens_isolated(
            &long_prompt_2,
            &GenerateParams {
                max_tokens: 4,
                temperature: 0.0,
                ..GenerateParams::default()
            },
            None,
        )
        .unwrap()
        .0;

    let rx_dec = batcher.submit_tokens(
        decode_prompt,
        GenerateParams {
            max_tokens: 16,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    let rx_l1 = batcher.submit_tokens(
        long_prompt_1,
        GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );
    let rx_l2 = batcher.submit_tokens(
        long_prompt_2,
        GenerateParams {
            max_tokens: 4,
            temperature: 0.0,
            ..GenerateParams::default()
        },
        None,
        None,
    );

    assert_eq!(rx_dec.blocking_recv().unwrap().unwrap().0, exp_dec);
    assert_eq!(rx_l1.blocking_recv().unwrap().unwrap().0, exp_l1);
    assert_eq!(rx_l2.blocking_recv().unwrap().unwrap().0, exp_l2);
    drop(batcher);
    assert_eq!(engine.kv_available_blocks(), engine.kv_max_blocks());
}

#[test]
fn kv_compaction_sustained_over_context_stress() {
    let model = write_synthetic_qwen3_gguf("kv_compact_stress", 64);
    let dev = dubu_kernels::UmaDevice::init(BackendPreference::Auto).unwrap();
    let cfg = EngineConfig {
        load_options: dubu_models::LoadOptions {
            repack_soa: true,
            use_cache: false,
            ..dubu_models::LoadOptions::default()
        },
        max_context_len: 64,
        kv_dtype: KvDType::F16,
        max_batch: 8,
        ..EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model.0, cfg).unwrap());
    let over_ctx: Vec<u32> = (0..80).map(|i| 1 + (i % 50) as u32).collect();

    for mode in [
        KvCompactionMode::SinkSliding,
        KvCompactionMode::AttentionMatching,
    ] {
        let params = GenerateParams {
            max_tokens: 6,
            temperature: 0.0,
            kv_compaction: KvCompactionParams {
                mode,
                sink_tokens: 8,
                recent_tokens: 16,
                target_tokens: 40,
                trigger_tokens: 56,
            },
            ..GenerateParams::default()
        };
        let (toks, stats) = engine.generate_tokens(&over_ctx, &params, None).unwrap();
        assert_eq!(toks.len(), 6);
        assert!(
            stats.kv_compactions >= 1 && stats.kv_tokens_evicted > 0,
            "mode={mode:?} stats={stats:?}"
        );
    }
    assert_eq!(engine.kv_available_blocks(), engine.kv_max_blocks());
}
