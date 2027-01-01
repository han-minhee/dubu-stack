use super::*;

#[test]
#[ignore = "live GPU continuous-batcher B=1..=64 scaling, sampling, and prefix-reuse benchmark"]
fn bench_continuous_batcher_gpu_scaling_b1_to_b64() {
    let model_path = std::env::var("DUBU_BENCH_MODEL").unwrap_or_else(|_| {
        "/home/minhee/work/dubu-pareto-20261228/models/gemma-4-31b-20gb/model.dubu".to_owned()
    });
    let max_ctx: usize = std::env::var("DUBU_BENCH_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(16384);
    let gen_tokens: usize = std::env::var("DUBU_BENCH_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let dev =
        dubu_kernels::kernels::Device::init(BackendPreference::Auto).expect("init GPU device");
    eprintln!(
        "BATCH64_BENCH device={} backend={} model={} ctx={} gen={}",
        dev.profile.name, dev.profile.backend_name, model_path, max_ctx, gen_tokens
    );
    assert_ne!(
        dev.profile.backend_name, "cpu",
        "live GPU scaling benchmark must not silently run on CPU"
    );

    let cfg = crate::engine::EngineConfig {
        max_context_len: max_ctx,
        kv_dtype: dubu_kv::kv::KvDType::Q8,
        max_batch: 128,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, PathBuf::from(&model_path), cfg).expect("load model"));
    assert!(engine.model.supports_decode_batch());

    let shared_prompt_text = "<start_of_turn>user\n\
        You are a concise systems engineer analyzing GPU memory bandwidth, continuous batching, \
        paged KV caches, prefix caching, quantized matrix-vector multiplication, and serving \
        tail latency across modern unified-memory and discrete accelerators. Consider a serving \
        engine handling concurrent multi-turn conversations that share a long system instruction \
        followed by short per-user questions. Explain the three highest-leverage bottlenecks \
        affecting prefill time-to-first-token, inter-token latency under high concurrency, and \
        memory footprint per active sequence, and recommend one concrete kernel or scheduling \
        improvement for each bottleneck.<end_of_turn>\n<start_of_turn>model\n";
    let base_prompt = engine.tokenizer.encode(shared_prompt_text, true);
    let shared_prefix_len = (base_prompt.len() * 4 / 5).max(16);

    // 1. Warmup + greedy single-slot reference (with identical warm prefix cache state).
    let greedy_params = GenerateParams {
        max_tokens: gen_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (cold_ref_toks, _) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("B=1 greedy cold warmup");
    let (ref_toks, ref_st) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("B=1 greedy warm ref");
    let cold_vs_warm_match = cold_ref_toks
        .iter()
        .zip(&ref_toks)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "BATCH64_REF prompt_len={} warm_reused={} cold_vs_warm_prefix_match={}/{}",
        base_prompt.len(),
        ref_st.prefix_reused_tokens,
        cold_vs_warm_match,
        gen_tokens
    );

    // 2. Scaling sweep B = 1, 4, 8, 16, 32, 64 for greedy, Gumbel-max (temp=0.7), and top-k/p.
    let mut b4_greedy_slot0: Option<Vec<u32>> = None;
    for &(label, temp, top_k, top_p) in &[
        ("greedy", 0.0f32, 0usize, 1.0f32),
        ("gumbel_t07", 0.7f32, 0usize, 1.0f32),
        ("topkp_t07", 0.7f32, 40usize, 0.95f32),
    ] {
        for &b in &[1usize, 4, 8, 16, 32, 64] {
            let batcher = ContinuousBatcher::with_config(
                Arc::clone(&engine),
                BatcherConfig {
                    max_batch: 64,
                    max_queue_depth: 256,
                    prefill_chunk_size: 512,
                },
            );
            assert_eq!(batcher.max_batch(), 64);

            let t0 = Instant::now();
            let mut rxs = Vec::with_capacity(b);
            for slot in 0..b {
                let mut p = base_prompt.clone();
                if slot > 0 {
                    // ~80% shared prefix + distinct per-slot user question
                    p.truncate(shared_prefix_len);
                    let suffix = engine.tokenizer.encode(
                        &format!(
                            " Focus on request #{slot} (metric {} and tail latency).<end_of_turn>\n<start_of_turn>model\n",
                            slot * 7
                        ),
                        false,
                    );
                    p.extend_from_slice(&suffix);
                }
                let params = GenerateParams {
                    max_tokens: gen_tokens,
                    temperature: temp,
                    top_k,
                    top_p,
                    seed: 1000 + slot as u64,
                    stop_tokens: vec![],
                    ..GenerateParams::default()
                };
                rxs.push((slot, batcher.submit_tokens(p, params, None, None)));
            }
            let mut total_gen = 0usize;
            let mut total_reused = 0usize;
            let mut sum_ttft = 0.0f64;
            let mut sum_tpot = 0.0f64;
            let mut slot0_toks = Vec::new();
            for (slot, rx) in rxs {
                let (toks, st) = rx.blocking_recv().expect("recv").expect("gen ok");
                total_gen += toks.len();
                total_reused += st.prefix_reused_tokens;
                sum_ttft += st.ttft_ms;
                sum_tpot += st.tpot_ms;
                if slot == 0 {
                    slot0_toks = toks;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let st = batcher.stats();
            let agg_tok_s = (total_gen as f64) / wall_s.max(1e-6);
            let mean_ttft = sum_ttft / (b as f64);
            let mean_tpot = sum_tpot / (b as f64);
            let decode_step_ms = if st.total_decode_steps > 0 {
                st.itl_histogram.sum_ms / (st.itl_histogram.count.max(1) as f64)
            } else {
                0.0
            };
            let match_ref = if label == "greedy" {
                slot0_toks
                    .iter()
                    .zip(&ref_toks)
                    .take_while(|(a, b)| a == b)
                    .count()
            } else {
                gen_tokens
            };
            if label == "greedy" && b == 4 {
                b4_greedy_slot0 = Some(slot0_toks.clone());
            }
            let match_b4 = if label == "greedy" {
                b4_greedy_slot0
                    .as_ref()
                    .map(|b4| {
                        slot0_toks
                            .iter()
                            .zip(b4)
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap_or(match_ref)
            } else {
                gen_tokens
            };
            eprintln!(
                "BATCH64_ROW mode={:<10} B={:2} peak={:2} wall={:6.2}s agg={:7.1} tok/s per_slot={:5.2} tok/s ttft_mean={:6.1}ms tpot_mean={:5.1}ms itl_mean={:5.1}ms reused={:5} match_ref={}/{} match_b4={}/{}",
                label,
                b,
                st.peak_active_slots,
                wall_s,
                agg_tok_s,
                agg_tok_s / (b as f64),
                mean_ttft,
                mean_tpot,
                decode_step_ms,
                total_reused,
                match_ref,
                gen_tokens,
                match_b4,
                gen_tokens
            );
            if label == "greedy" && b == 1 {
                assert_eq!(
                    slot0_toks, ref_toks,
                    "greedy B=1 slot 0 must match warm B=1 ref exactly"
                );
            }
            assert_eq!(st.peak_active_slots, b, "expected peak_active_slots == {b}");
            assert_eq!(st.total_errors, 0);
            drop(batcher);
        }
    }

    // 3. Cold concurrent shared-prefix burst (B=16, never-seen-before prefix) to verify
    // progressive per-chunk commit + lazy prefix re-check on live GPU.
    let cold_text = "<start_of_turn>user\n\
        Cold burst verification: analyze paged KV block allocation, radix tree eviction policies, \
        chunked prefill scheduling, batched Gumbel-max sampling, and top-k/top-p candidate \
        filtering across concurrent inference slots sharing a common system prompt with distinct \
        trailing user queries. Compare the latency impact of lazy prefix reuse versus cold \
        independent prefill when sixteen requests arrive simultaneously on a unified memory GPU \
        with block size sixteen and quantized KV cache.";
    let cold_prefix = engine.tokenizer.encode(cold_text, true);
    let cold_aligned = (cold_prefix.len() / 16) * 16;

    let cold_batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 256,
        },
    );
    let t_cold = Instant::now();
    let mut cold_rxs = Vec::with_capacity(16);
    for slot in 0..16usize {
        let mut p = cold_prefix.clone();
        let suffix = engine.tokenizer.encode(
            &format!(
                " ColdQuery #{slot}: summarize concisely.<end_of_turn>\n<start_of_turn>model\n"
            ),
            false,
        );
        p.extend_from_slice(&suffix);
        cold_rxs.push(cold_batcher.submit_tokens(
            p,
            GenerateParams {
                max_tokens: 16,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                seed: 7000 + slot as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        ));
    }
    let mut cold_reused = 0usize;
    let mut cold_prompt = 0usize;
    let mut cold_gen = 0usize;
    for rx in cold_rxs {
        let (toks, st) = rx.blocking_recv().expect("recv").expect("cold ok");
        cold_reused += st.prefix_reused_tokens;
        cold_prompt += st.prompt_tokens;
        cold_gen += toks.len();
    }
    let cold_wall = t_cold.elapsed().as_secs_f64();
    let hit_pct = 100.0 * (cold_reused as f64) / (cold_prompt.max(1) as f64);
    eprintln!(
        "BATCH64_COLD_BURST B=16 wall={:.2}s gen={} reused={}/{} ({:.1}%)",
        cold_wall, cold_gen, cold_reused, cold_prompt, hit_pct
    );
    assert!(
        cold_reused >= cold_aligned * 10,
        "expected strong lazy prefix reuse on cold concurrent burst, got {cold_reused}/{cold_prompt}"
    );
}

#[test]
#[ignore = "live GPU Qwen4-35B-A3B continuous-batcher B=1..=64 scaling, sampling, and long-prefix reuse benchmark"]
fn bench_qwen4_batcher_gpu_scaling_b1_to_b64() {
    let model_path = std::env::var("DUBU_BENCH_MODEL")
        .unwrap_or_else(|_| "/home/minhee/work/dubu-qwen4-b1-20261229/model/model.dubu".to_owned());
    let max_ctx: usize = std::env::var("DUBU_BENCH_CTX")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    let gen_tokens: usize = std::env::var("DUBU_BENCH_GEN_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);

    let dev =
        dubu_kernels::kernels::Device::init(BackendPreference::Auto).expect("init GPU device");
    eprintln!(
        "QWEN4_B64_BENCH device={} backend={} model={} ctx={} gen={}",
        dev.profile.name, dev.profile.backend_name, model_path, max_ctx, gen_tokens
    );
    assert_ne!(
        dev.profile.backend_name, "cpu",
        "live GPU scaling benchmark must not silently run on CPU"
    );

    let cfg = crate::engine::EngineConfig {
        max_context_len: max_ctx,
        kv_dtype: dubu_kv::kv::KvDType::Q8,
        max_batch: 128,
        ..crate::engine::EngineConfig::default()
    };
    let engine = Arc::new(Engine::load(dev, PathBuf::from(&model_path), cfg).expect("load model"));
    assert!(engine.model.supports_decode_batch());

    let shared_prompt_text = "<|im_start|>user\n\
        You are a concise systems engineer analyzing GPU memory bandwidth, continuous batching, \
        hybrid DeltaNet recurrent states, paged KV caches, prefix snapshotting, and MoE routing \
        under high concurrency. Explain the three highest-leverage bottlenecks affecting prefill \
        latency, inter-token decode latency at batch 64, and memory footprint per active slot, \
        and recommend one concrete optimization for each.<|im_end|>\n<|im_start|>assistant\n";
    let base_prompt = engine.tokenizer.encode(shared_prompt_text, true);
    let shared_prefix_len = (base_prompt.len() * 4 / 5).max(16);

    let greedy_params = GenerateParams {
        max_tokens: gen_tokens,
        temperature: 0.0,
        stop_tokens: vec![],
        ..GenerateParams::default()
    };
    let (cold_ref_toks, _) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("Qwen4 B=1 greedy warmup");
    let (ref_toks, ref_st) = engine
        .generate_tokens(&base_prompt, &greedy_params, None)
        .expect("Qwen4 B=1 greedy warm ref");
    let cold_vs_warm_match = cold_ref_toks
        .iter()
        .zip(&ref_toks)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "QWEN4_B64_REF prompt_len={} warm_reused={} cold_vs_warm_prefix_match={}/{}",
        base_prompt.len(),
        ref_st.prefix_reused_tokens,
        cold_vs_warm_match,
        gen_tokens
    );

    let mut b4_greedy_slot0: Option<Vec<u32>> = None;
    for &(label, temp, top_k, top_p) in &[
        ("greedy", 0.0f32, 0usize, 1.0f32),
        ("gumbel_t07", 0.7f32, 0usize, 1.0f32),
        ("topkp_t07", 0.7f32, 40usize, 0.95f32),
    ] {
        for &b in &[1usize, 4, 8, 16, 32, 64] {
            let batcher = ContinuousBatcher::with_config(
                Arc::clone(&engine),
                BatcherConfig {
                    max_batch: 64,
                    max_queue_depth: 256,
                    prefill_chunk_size: 512,
                },
            );
            assert_eq!(batcher.max_batch(), 64);

            let t0 = Instant::now();
            let mut rxs = Vec::with_capacity(b);
            for slot in 0..b {
                let mut p = base_prompt.clone();
                if slot > 0 {
                    p.truncate(shared_prefix_len);
                    let suffix = engine.tokenizer.encode(
                        &format!(
                            " Focus on slot #{slot} (metric {} and tail latency).<|im_end|>\n<|im_start|>assistant\n",
                            slot * 7
                        ),
                        false,
                    );
                    p.extend_from_slice(&suffix);
                }
                let params = GenerateParams {
                    max_tokens: gen_tokens,
                    temperature: temp,
                    top_k,
                    top_p,
                    seed: 2000 + slot as u64,
                    stop_tokens: vec![],
                    ..GenerateParams::default()
                };
                rxs.push((slot, batcher.submit_tokens(p, params, None, None)));
            }
            let mut total_gen = 0usize;
            let mut total_reused = 0usize;
            let mut sum_ttft = 0.0f64;
            let mut sum_tpot = 0.0f64;
            let mut slot0_toks = Vec::new();
            for (slot, rx) in rxs {
                let (toks, st) = rx.blocking_recv().expect("recv").expect("gen ok");
                total_gen += toks.len();
                total_reused += st.prefix_reused_tokens;
                sum_ttft += st.ttft_ms;
                sum_tpot += st.tpot_ms;
                if slot == 0 {
                    slot0_toks = toks;
                }
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let st = batcher.stats();
            let agg_tok_s = (total_gen as f64) / wall_s.max(1e-6);
            let mean_ttft = sum_ttft / (b as f64);
            let mean_tpot = sum_tpot / (b as f64);
            let decode_step_ms = if st.total_decode_steps > 0 {
                st.itl_histogram.sum_ms / (st.itl_histogram.count.max(1) as f64)
            } else {
                0.0
            };
            let match_ref = if label == "greedy" {
                slot0_toks
                    .iter()
                    .zip(&ref_toks)
                    .take_while(|(a, b)| a == b)
                    .count()
            } else {
                gen_tokens
            };
            if label == "greedy" && b == 4 {
                b4_greedy_slot0 = Some(slot0_toks.clone());
            }
            let match_b4 = if label == "greedy" {
                b4_greedy_slot0
                    .as_ref()
                    .map(|b4| {
                        slot0_toks
                            .iter()
                            .zip(b4)
                            .take_while(|(a, b)| a == b)
                            .count()
                    })
                    .unwrap_or(match_ref)
            } else {
                gen_tokens
            };
            eprintln!(
                "QWEN4_B64_ROW mode={:<10} B={:2} peak={:2} wall={:6.2}s agg={:7.1} tok/s per_slot={:5.2} tok/s ttft_mean={:6.1}ms tpot_mean={:5.1}ms itl_mean={:5.1}ms reused={:5} match_ref={}/{} match_b4={}/{}",
                label,
                b,
                st.peak_active_slots,
                wall_s,
                agg_tok_s,
                agg_tok_s / (b as f64),
                mean_ttft,
                mean_tpot,
                decode_step_ms,
                total_reused,
                match_ref,
                gen_tokens,
                match_b4,
                gen_tokens
            );
            if label == "greedy" && b == 1 {
                assert_eq!(
                    slot0_toks, ref_toks,
                    "Qwen4 greedy B=1 slot 0 must match warm B=1 ref exactly"
                );
            }
            assert_eq!(st.peak_active_slots, b, "expected peak_active_slots == {b}");
            assert_eq!(st.total_errors, 0);
            drop(batcher);
        }
    }

    // Long cold concurrent shared-prefix burst (B=8, ~2,600-tok shared prefix) verifying Qwen4
    // recurrent prefix snapshotting + lazy prefix re-check on live GPU.
    let para = "Analyze distributed GPU serving architecture: paged KV memory allocation, \
        hybrid DeltaNet state checkpointing at block boundaries, chunked prefill scheduling, \
        batched Gumbel-max sampling, top-k candidate filtering, and USB4-RDMA collectives. ";
    let mut long_text = String::from("<|im_start|>user\n");
    for i in 0..72 {
        long_text.push_str(&format!("[Section {i}] {para}"));
    }
    let long_prefix = engine.tokenizer.encode(&long_text, true);
    let cold_batcher = ContinuousBatcher::with_config(
        Arc::clone(&engine),
        BatcherConfig {
            max_batch: 64,
            max_queue_depth: 128,
            prefill_chunk_size: 512,
        },
    );
    let t_cold = Instant::now();
    let mut cold_rxs = Vec::with_capacity(8);
    for slot in 0..8usize {
        let mut p = long_prefix.clone();
        let suffix = engine.tokenizer.encode(
            &format!(
                " ColdBurst #{slot}: give a 1-sentence summary.<|im_end|>\n<|im_start|>assistant\n"
            ),
            false,
        );
        p.extend_from_slice(&suffix);
        cold_rxs.push(cold_batcher.submit_tokens(
            p,
            GenerateParams {
                max_tokens: 16,
                temperature: 0.7,
                top_k: 40,
                top_p: 0.95,
                seed: 8000 + slot as u64,
                stop_tokens: vec![],
                ..GenerateParams::default()
            },
            None,
            None,
        ));
    }
    let mut cold_reused = 0usize;
    let mut cold_prompt = 0usize;
    let mut cold_gen = 0usize;
    for rx in cold_rxs {
        let (toks, st) = rx.blocking_recv().expect("recv").expect("cold ok");
        cold_reused += st.prefix_reused_tokens;
        cold_prompt += st.prompt_tokens;
        cold_gen += toks.len();
    }
    let cold_wall = t_cold.elapsed().as_secs_f64();
    let hit_pct = 100.0 * (cold_reused as f64) / (cold_prompt.max(1) as f64);
    eprintln!(
        "QWEN4_B64_COLD_BURST B=8 prefix_len={} wall={:.2}s gen={} reused={}/{} ({:.1}%)",
        long_prefix.len(),
        cold_wall,
        cold_gen,
        cold_reused,
        cold_prompt,
        hit_pct
    );
    assert!(
        cold_reused > 0,
        "expected Qwen4 recurrent lazy prefix reuse on cold concurrent burst, got {cold_reused}/{cold_prompt}"
    );
}
