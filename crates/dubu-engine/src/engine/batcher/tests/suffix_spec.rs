use super::*;

/// One-step deterministic token cycle for the batcher suffix-spec host fixture.
fn suffix_cycle_next(t: u32) -> Option<u32> {
    Some(match t {
        0 => 1,
        1 => 2,
        2 => 3,
        3 => 4,
        4 => 5,
        5 => 6,
        6 => 7,
        7 => 8,
        8 => 9,
        9 => 11,
        10 => 12,
        11 => 5,
        12 => 13,
        13 => 14,
        14 => 10,
        _ => return None,
    })
}

/// Synthetic single-layer dense Llama whose greedy argmax is the deterministic cycle
/// above (`5->6->7->8->9->11->5`, plus filler cycles). Attention/FFN weights are zero so
/// the residual stream equals the last token embedding; `output` selects `next(token)`.
fn write_synthetic_suffix_cycle_llama(tag: &str) -> PathBuf {
    let h = 16usize;
    let vocab = 16usize;
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 8usize;
    let dense_inter = 16usize;

    let mut w = GgufWriter::new();
    w.add_str("general.architecture", "llama");
    w.add_u32("llama.block_count", 1);
    w.add_u32("llama.embedding_length", h as u32);
    w.add_u32("llama.feed_forward_length", dense_inter as u32);
    w.add_u32("llama.attention.head_count", nh as u32);
    w.add_u32("llama.attention.head_count_kv", nkv as u32);
    w.add_u32("llama.attention.key_length", hd as u32);
    w.add_u32("llama.rope.dimension_count", hd as u32);
    w.add_f32("llama.rope.freq_base", 10_000.0);
    w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);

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

    let mut embed = vec![0.0f32; vocab * h];
    for t in 0..vocab {
        embed[t * h + t] = 1.0;
    }
    let mut output = vec![0.0f32; vocab * h];
    for t in 0..vocab as u32 {
        if let Some(next) = suffix_cycle_next(t) {
            output[next as usize * h + t as usize] = 1.0;
        }
    }

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let add_mat = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                   name: &str,
                   cols: usize,
                   rows: usize,
                   data: Vec<f32>| {
        ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
    };
    let add_ones = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
        ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
    };
    let add_zeros =
        |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, cols: usize, rows: usize| {
            ts.push((
                name.to_owned(),
                vec![cols, rows],
                f32_bytes(&vec![0.0f32; rows * cols]),
            ));
        };

    add_mat(&mut tensors, "token_embd.weight", h, vocab, embed);
    add_mat(&mut tensors, "output.weight", h, vocab, output);
    add_ones(&mut tensors, "output_norm.weight", h);
    add_ones(&mut tensors, "blk.0.attn_norm.weight", h);
    add_zeros(&mut tensors, "blk.0.attn_q.weight", h, nh * hd);
    add_zeros(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd);
    add_zeros(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd);
    add_zeros(&mut tensors, "blk.0.attn_output.weight", nh * hd, h);
    add_ones(&mut tensors, "blk.0.ffn_norm.weight", h);
    add_zeros(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter);
    add_zeros(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter);
    add_zeros(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h);

    for (name, dims, bytes) in &tensors {
        w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
    }

    let path = std::env::temp_dir().join(format!(
        "dubu_batcher_suffix_cycle_{}_{tag}.gguf",
        std::process::id()
    ));
    w.write_to(&path).unwrap();
    path
}

fn load_suffix_cycle_engine(tag: &str) -> Option<Arc<Engine>> {
    let model_path = write_synthetic_suffix_cycle_llama(tag);
    #[cfg(feature = "cpu")]
    let dev = dubu_kernels::kernels::Device::init(BackendPreference::Cpu)
        .expect("dubu cpu feature requires the CPU backend");
    #[cfg(not(feature = "cpu"))]
    let dev = match dubu_kernels::kernels::Device::init(BackendPreference::Auto) {
        Ok(dev) => dev,
        Err(err) => {
            let _ = std::fs::remove_file(model_path);
            eprintln!("skipping suffix batcher test ({tag}): no compute device ({err})");
            return None;
        }
    };
    let cfg = crate::engine::EngineConfig {
        kv_dtype: dubu_kv::kv::KvDType::F16,
        kv_dtype_explicit: true,
        max_context_len: 64,
        max_batch: 4,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, &model_path, cfg).unwrap());
    let _ = std::fs::remove_file(model_path);
    Some(engine)
}

fn suffix_batcher_opts(enable_suffix_spec: bool) -> BatcherScheduleOptions {
    BatcherScheduleOptions {
        max_prefill_tokens_per_step: 8,
        lpm_queue_threshold: 16,
        aging_boost_ms: 1000,
        enable_suffix_spec,
        suffix_max_draft: 5,
        enable_compaction_before_preempt: true,
    }
}

#[test]
fn continuous_batcher_suffix_spec_overlap_fix_and_greedy_parity() {
    let Some(engine) = load_suffix_cycle_engine("overlap") else {
        return;
    };
    // After prefill generates 8, the batcher context is the repeated-4-gram case from the
    // 2735f5f regression: proposal must stop at [9, 11], not overlap the tail as [9, 11, 5].
    let prompt = vec![5u32, 6, 7, 8, 9, 11, 5, 6, 7];
    let greedy = |max_tokens| GenerateParams {
        max_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };

    let (baseline, _) = engine.generate_tokens(&prompt, &greedy(5), None).unwrap();
    assert_eq!(baseline, vec![8, 9, 11, 5, 6]);

    // Default batcher options (enable_suffix_spec = false): unchanged plain decode.
    let default_batcher = ContinuousBatcher::new(Arc::clone(&engine), 4);
    let (default_toks, default_stats) = default_batcher
        .generate_tokens_blocking(prompt.clone(), greedy(5), None, None)
        .unwrap();
    assert_eq!(default_toks, baseline);
    assert_eq!(default_stats.draft_proposed_tokens, 0);
    let default_metrics = default_batcher.stats();
    assert_eq!(default_metrics.total_suffix_draft_proposed, 0);
    assert_eq!(default_metrics.total_suffix_draft_accepted, 0);
    drop(default_batcher);

    // Enabled suffix spec on batcher: overlap fix caps the proposal at 2 tokens and greedy
    // output stays identical to plain decode.
    let suffix_batcher = ContinuousBatcher::with_options(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 32,
            prefill_chunk_size: 4,
        },
        suffix_batcher_opts(true),
    );
    let (spec_toks, spec_stats) = suffix_batcher
        .generate_tokens_blocking(prompt.clone(), greedy(5), None, None)
        .unwrap();
    assert_eq!(spec_toks, baseline);
    assert_eq!(spec_stats.draft_proposed_tokens, 2);
    assert_eq!(spec_stats.draft_accepted_tokens, 2);
    let spec_metrics = suffix_batcher.stats();
    assert_eq!(spec_metrics.total_suffix_draft_proposed, 2);
    assert_eq!(spec_metrics.total_suffix_draft_accepted, 2);
    drop(suffix_batcher);

    // `strategy=suffix` reaches the same batcher suffix path even with default schedule opts.
    let suffix_req_batcher = ContinuousBatcher::new(Arc::clone(&engine), 4);
    let (strategy_toks, strategy_stats) = suffix_req_batcher
        .generate_tokens_blocking(
            prompt,
            GenerateParams {
                speculative: SpeculativeConfig {
                    strategy: DraftStrategyKind::Suffix,
                    ..SpeculativeConfig::default()
                },
                ..greedy(5)
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(strategy_toks, baseline);
    assert_eq!(strategy_stats.draft_proposed_tokens, 2);
    assert_eq!(strategy_stats.draft_accepted_tokens, 2);
    drop(suffix_req_batcher);

    assert_eq!(engine.kv_used_blocks(), 0);
}

#[test]
fn continuous_batcher_suffix_spec_rollback_preserves_greedy_output() {
    let Some(engine) = load_suffix_cycle_engine("rollback") else {
        return;
    };
    let batcher = ContinuousBatcher::with_options(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 4,
            max_queue_depth: 32,
            prefill_chunk_size: 8,
        },
        suffix_batcher_opts(true),
    );

    // Seed the global suffix corpus with `7,8,9,11,12,5,...`. The second request's context
    // becomes `[4,5,6,7,8,9]`, so the corpus drafts `[11, 12]`; the target after 9 is
    // `[11, 5, ...]`, exercising partial acceptance (1/2) and KV rollback.
    let seed = vec![1u32, 2, 3, 7, 8, 9, 11, 12, 5, 6];
    let (seed_toks, _) = batcher
        .generate_tokens_blocking(
            seed,
            GenerateParams {
                max_tokens: 2,
                temperature: 0.0,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        )
        .unwrap();
    assert_eq!(seed_toks, vec![7, 8]);

    let prompt = vec![4u32, 5, 6, 7, 8];
    let params = GenerateParams {
        max_tokens: 4,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (baseline, baseline_stats) = engine.generate_tokens(&prompt, &params, None).unwrap();
    assert_eq!(baseline, vec![9, 11, 5, 6]);
    assert_eq!(baseline_stats.draft_proposed_tokens, 0);

    let (toks, stats) = batcher
        .generate_tokens_blocking(prompt, params, None, None)
        .unwrap();
    assert_eq!(toks, baseline, "rollback must preserve exact greedy output");
    assert_eq!(stats.draft_proposed_tokens, 2);
    assert_eq!(stats.draft_accepted_tokens, 1);

    let metrics = batcher.stats();
    assert_eq!(metrics.total_suffix_draft_proposed, 2);
    assert_eq!(metrics.total_suffix_draft_accepted, 1);
    drop(batcher);
    assert_eq!(engine.kv_used_blocks(), 0);
}
