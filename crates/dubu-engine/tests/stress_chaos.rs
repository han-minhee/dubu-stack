use std::sync::Arc;
use std::time::{Duration, Instant};

use dubu_dist::inproc::create_inproc_world;
use dubu_dist::{ParallelMode, WireDType};
use dubu_engine::{
    Engine, EngineConfig, GenerateParams, LcgRng, sample_top_k_p, sample_top_k_p_pairs,
};
use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
use dubu_kernels::BackendPreference;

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
