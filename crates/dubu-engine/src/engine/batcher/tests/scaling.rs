use super::*;

#[test]
fn latency_histogram_estimates_quantiles() {
    let h = AtomicLatencyHistogram::new();
    h.observe_ms(3.0);
    h.observe_ms(12.0);
    h.observe_ms(80.0);
    h.observe_ms(400.0);
    let snap = h.snapshot();
    assert_eq!(snap.count, 4);
    assert!(snap.sum_ms > 490.0 && snap.sum_ms < 500.0);
    assert_eq!(snap.quantile_ms(0.5), 25.0);
    assert_eq!(snap.quantile_ms(1.0), 500.0);
}

fn write_synthetic_standard_batch64_gguf(tag: &str) -> PathBuf {
    let h = 16usize;
    let inter = 32usize;
    let nh = 2usize;
    let nkv = 2usize;
    let hd = 8usize;
    let vocab = 48usize;
    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 1);
    w.add_u32("llama.embedding_length", h as u32);
    w.add_u32("llama.feed_forward_length", inter as u32);
    w.add_u32("llama.attention.head_count", nh as u32);
    w.add_u32("llama.attention.head_count_kv", nkv as u32);
    w.add_u32("llama.attention.key_length", hd as u32);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);
    w.add_f32("llama.rope.freq_base", 10_000.0);

    let toks: Vec<GgufValue> = (0..vocab)
        .map(|i| {
            GgufValue::String(if i == 0 {
                "<bos>".into()
            } else if i == vocab - 1 {
                "<eos>".into()
            } else {
                format!("tok{i}")
            })
        })
        .collect();
    w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
    w.add_str("tokenizer.ggml.model", "gpt2");
    w.add_u32("tokenizer.ggml.bos_token_id", 0);
    w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

    let make_mat = |seed: usize, rows: usize, cols: usize| -> Vec<u8> {
        let data: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 7 + seed * 13) % 23) as f32 - 11.0) * 0.04)
            .collect();
        f32_bytes(&data)
    };
    let ones = |len: usize| -> Vec<u8> { f32_bytes(&vec![1.0f32; len]) };

    let tensors: Vec<(&str, Vec<usize>, Vec<u8>)> = vec![
        ("token_embd.weight", vec![h, vocab], make_mat(1, vocab, h)),
        ("output.weight", vec![h, vocab], make_mat(2, vocab, h)),
        ("output_norm.weight", vec![h], ones(h)),
        ("blk.0.attn_norm.weight", vec![h], ones(h)),
        (
            "blk.0.attn_q.weight",
            vec![h, nh * hd],
            make_mat(3, nh * hd, h),
        ),
        (
            "blk.0.attn_k.weight",
            vec![h, nkv * hd],
            make_mat(4, nkv * hd, h),
        ),
        (
            "blk.0.attn_v.weight",
            vec![h, nkv * hd],
            make_mat(5, nkv * hd, h),
        ),
        (
            "blk.0.attn_output.weight",
            vec![nh * hd, h],
            make_mat(6, h, nh * hd),
        ),
        ("blk.0.ffn_norm.weight", vec![h], ones(h)),
        (
            "blk.0.ffn_gate.weight",
            vec![h, inter],
            make_mat(7, inter, h),
        ),
        ("blk.0.ffn_up.weight", vec![h, inter], make_mat(8, inter, h)),
        (
            "blk.0.ffn_down.weight",
            vec![inter, h],
            make_mat(9, h, inter),
        ),
    ];
    for (name, dims, bytes) in &tensors {
        w.add_tensor(*name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_batch64_std_{tag}_{}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

#[test]
fn continuous_batcher_scales_to_batch64_and_matches_single_slot_greedy() {
    let model_path = write_synthetic_standard_batch64_gguf("b64");
    let dev = dubu_kernels::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: dubu_kv::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 64,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    assert!(engine.model.supports_decode_batch());

    let greedy = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let mut prompts = Vec::with_capacity(64);
    for i in 0..64usize {
        prompts.push(vec![
            1 + (i % 10) as u32,
            11 + (i % 12) as u32,
            23 + (i % 8) as u32,
        ]);
    }
    let mut expected = Vec::with_capacity(8);
    for p in &prompts[..8] {
        let (toks, _) = engine.generate_tokens(p, &greedy, None).unwrap();
        expected.push(toks);
    }

    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 256,
            prefill_chunk_size: 512,
        },
    );
    let expected_max = engine.max_batch().min(64);
    assert_eq!(batcher.max_batch(), expected_max);
    assert!(
        batcher.max_batch() > dubu_models::models::MAX_SPEC_VERIFY_K,
        "continuous batcher must exceed old MAX_SPEC_VERIFY_K=16 cap, got {}",
        batcher.max_batch()
    );

    // Directly exercise B=64 decode batch logits + argmax on an explicit 64-slot scratch
    // (even on CPU backends where Engine::load caps default prefill batch to 32).
    {
        let mut kv = engine
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch64 =
            dubu_models::models::ExecutionScratch::new(&engine.model.dev, &engine.model.config, 64);
        let mut seqs64: Vec<SequenceKv> = (0..64)
            .map(|_| kv.new_sequence(&engine.model.dev))
            .collect();
        let toks64: Vec<u32> = (0..64).map(|i| 1 + (i % 10) as u32).collect();
        let mut seq_refs: Vec<&mut SequenceKv> = seqs64.iter_mut().collect();
        let out64 = engine
            .model
            .forward_decode_batch_gpu(&toks64, &mut kv, &mut seq_refs, &mut scratch64)
            .expect("B=64 forward_decode_batch_gpu");
        assert_eq!(out64.len(), 64);
        assert_eq!(out64[0], out64[10]);
        for s in &mut seqs64 {
            kv.free_sequence(s);
        }
    }

    let rxs: Vec<_> = prompts
        .iter()
        .map(|p| batcher.submit_tokens(p.clone(), greedy.clone(), None, None))
        .collect();
    for (i, rx) in rxs.into_iter().enumerate() {
        let (toks, _stats) = rx.blocking_recv().unwrap().unwrap();
        assert_eq!(toks.len(), 4, "slot {i} expected 4 tokens");
        if i < expected.len() {
            assert_eq!(toks, expected[i], "slot {i} greedy mismatch vs B=1");
        }
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_completed, 64);
    assert_eq!(stats.total_errors, 0);
    assert!(
        stats.peak_active_slots >= expected_max / 2,
        "expected high concurrency >= {}, got peak_active_slots={}",
        expected_max / 2,
        stats.peak_active_slots
    );
    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn continuous_batcher_sampled_batch_modes_succeed_up_to_batch32() {
    let model_path = write_synthetic_standard_batch64_gguf("sampled32");
    let dev = dubu_kernels::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: dubu_kv::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 64,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 512,
        },
    );

    let greedy_p = vec![2u32, 5, 9, 14];
    let greedy_params = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (greedy_ref, _) = engine
        .generate_tokens(&greedy_p, &greedy_params, None)
        .unwrap();

    // Batch 1: pure GPU Gumbel-max (temp > 0, top_k=0, top_p=1.0) mixed with greedy slots.
    let mut rxs = Vec::with_capacity(32);
    for i in 0..32usize {
        let params = if i % 4 == 0 {
            greedy_params.clone()
        } else if i % 4 == 1 {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.8,
                top_k: 0,
                top_p: 1.0,
                seed: 100 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        } else if i % 4 == 2 {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.8,
                top_k: 8,
                top_p: 0.9,
                seed: 200 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        } else {
            GenerateParams {
                max_tokens: 4,
                temperature: 0.7,
                top_k: 12,
                top_p: 0.95,
                logprobs: true,
                top_logprobs: 2,
                seed: 300 + i as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            }
        };
        let prompt = if i % 4 == 0 {
            greedy_p.clone()
        } else {
            vec![1 + (i % 15) as u32, 16 + (i % 10) as u32, 3]
        };
        rxs.push((
            i,
            batcher.submit_tokens_detailed(prompt, params, None, None),
        ));
    }

    for (i, rx) in rxs {
        let out = rx.blocking_recv().unwrap().unwrap();
        assert!(
            !out.tokens.is_empty() && out.tokens.len() <= 4,
            "slot {i} expected 1..=4 tokens, got {}",
            out.tokens.len()
        );
        if i % 4 == 0 {
            assert_eq!(
                out.tokens, greedy_ref,
                "mixed-batch greedy slot {i} drifted"
            );
        }
        if i % 4 == 3 {
            assert_eq!(
                out.token_logprobs.len(),
                out.tokens.len(),
                "slot {i} missing logprobs"
            );
        }
    }

    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
    let _ = std::fs::remove_file(&model_path);
}

#[test]
fn continuous_batcher_concurrent_burst_reuses_shared_prefix_lazily() {
    let model_path = write_synthetic_standard_batch64_gguf("prefix_burst");
    let dev = dubu_kernels::kernels::Device::init(BackendPreference::Auto).unwrap();
    let cfg = crate::engine::EngineConfig {
        max_context_len: 2048,
        kv_dtype: dubu_kv::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_batch: 32,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 32,
            max_queue_depth: 128,
            prefill_chunk_size: 40,
        },
    );

    // 32-token shared system prefix (2 full 16-token KV blocks) + 6 unique suffix tokens.
    let shared_prefix: Vec<u32> = (1..=32).collect();
    let params = GenerateParams {
        max_tokens: 3,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let mut rxs = Vec::with_capacity(16);
    for i in 0..16usize {
        let mut p = shared_prefix.clone();
        for k in 0..6u32 {
            p.push(33 + ((i as u32 + k) % 10));
        }
        rxs.push(batcher.submit_tokens(p, params.clone(), None, None));
    }

    let mut total_reused = 0usize;
    for rx in rxs {
        let (toks, stats) = rx.blocking_recv().unwrap().unwrap();
        assert_eq!(toks.len(), 3);
        total_reused += stats.prefix_reused_tokens;
    }

    let stats = batcher.stats();
    assert_eq!(stats.total_completed, 16);
    assert!(
        total_reused >= 32 * 10,
        "expected concurrent burst lazy prefix reuse >= 320 tokens, got {total_reused} (metrics={})",
        stats.total_prefix_reused_tokens
    );
    drop(batcher);
    // Only the 2 committed shared prefix blocks (32 tokens / block_size 16) remain cached;
    // all per-sequence active KV blocks were released cleanly.
    assert_eq!(engine.kv_used_blocks(), 2);
    let _ = std::fs::remove_file(&model_path);
}
