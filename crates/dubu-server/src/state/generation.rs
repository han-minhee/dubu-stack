use super::*;

/// Derive continuous-batcher configuration while keeping prefill chunk size aligned
/// with the engine's prefill scratch budget (up to 512 tokens) and decoupled from
/// HTTP request concurrency (`server.max_concurrent_requests`).
pub(crate) fn batcher_config_for_server(
    engine_max_batch: usize,
    max_concurrent_requests: usize,
    suffix_batcher: bool,
    suffix_max_draft: usize,
) -> (BatcherConfig, BatcherScheduleOptions) {
    let prefill_chunk_size = engine_max_batch.clamp(1, 512);
    if engine_max_batch < 64 {
        tracing::warn!(
            engine_max_batch,
            prefill_chunk_size,
            "engine.max_batch below 64 clamps prefill_chunk_size and slows MoE/long-prompt prefill; set server.max_concurrent_requests to limit HTTP concurrency instead"
        );
    }
    let max_queue_depth = BatcherConfig::default()
        .max_queue_depth
        .max(max_concurrent_requests.saturating_mul(4));
    let cfg = BatcherConfig {
        max_batch: engine_max_batch.max(1),
        max_queue_depth,
        prefill_chunk_size,
    };
    let opts = BatcherScheduleOptions {
        max_prefill_tokens_per_step: prefill_chunk_size,
        enable_suffix_spec: suffix_batcher,
        suffix_max_draft: if suffix_batcher && suffix_max_draft > 0 {
            suffix_max_draft
        } else {
            BatcherScheduleOptions::default().suffix_max_draft
        },
        ..BatcherScheduleOptions::default()
    };
    (cfg, opts)
}

pub(super) fn batcher_for_engine(
    engine: &Arc<Engine>,
    max_concurrent_requests: usize,
    suffix_batcher: bool,
    suffix_max_draft: usize,
) -> Option<Arc<ContinuousBatcher>> {
    if engine.model.supports_decode_batch_for_kv(engine.kv_dtype()) {
        let (cfg, opts) = batcher_config_for_server(
            engine.max_batch(),
            max_concurrent_requests,
            suffix_batcher,
            suffix_max_draft,
        );
        Some(Arc::new(ContinuousBatcher::with_options(
            Arc::clone(engine),
            cfg,
            opts,
        )))
    } else {
        None
    }
}

/// Resolve the batcher suffix-speculation flag from config and `DUBU_SPEC_SUFFIX_BATCHER`.
pub(crate) fn suffix_batcher_for_stack(stack: &DubuConfig) -> bool {
    suffix_batcher_requested(stack.engine.speculative.suffix_batcher)
}

/// Whether a request should run on the continuous batcher.
///
/// Plain requests keep the existing batcher route. When batcher suffix speculation is
/// enabled (`engine.speculative.suffix_batcher` or `DUBU_SPEC_SUFFIX_BATCHER=1`), a
/// suffix-only speculative request (`engine.speculative.strategy=suffix`) is also routed
/// to the batcher so its `GlobalSuffixTree` path is reachable; ngram, MTP, self-draft,
/// and NPU requests keep the direct engine path.
pub(crate) fn batcher_eligible_for_params(params: &GenerateParams, suffix_batcher: bool) -> bool {
    (!params.speculative.is_active() || (suffix_batcher && params.speculative.is_suffix()))
        && params.kv_compaction.mode == KvCompactionMode::Off
}

pub(crate) enum GenerationCallError {
    Timeout,
    Other(anyhow::Error),
}

pub(crate) fn timeout_error_response() -> Response {
    crate::error::openai_error(
        StatusCode::GATEWAY_TIMEOUT,
        "timeout_error",
        "request_timeout",
        "request timed out",
    )
}

pub(super) async fn run_generation_with_timeout<F>(
    state: &ServerState,
    model_id: &str,
    fut: F,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError>
where
    F: std::future::Future<Output = Result<(String, Vec<u32>, GenerationStats)>>,
{
    match tokio::time::timeout(state.request_timeout(), fut).await {
        Ok(Ok(res)) => Ok(res),
        Ok(Err(e)) => Err(GenerationCallError::Other(e)),
        Err(_) => {
            state.record_timeout(model_id);
            Err(GenerationCallError::Timeout)
        }
    }
}

pub(crate) async fn run_text_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: &str,
    prompt: String,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    let suffix_batcher = state.suffix_batcher_enabled();
    run_generation_with_timeout(
        state,
        model_id,
        run_text_generation(engine, batcher, suffix_batcher, prompt, params),
    )
    .await
}

pub(crate) async fn run_token_generation_with_timeout(
    state: &ServerState,
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    model_id: &str,
    ids: Vec<u32>,
    params: GenerateParams,
) -> std::result::Result<(String, Vec<u32>, GenerationStats), GenerationCallError> {
    let suffix_batcher = state.suffix_batcher_enabled();
    run_generation_with_timeout(
        state,
        model_id,
        run_token_generation(engine, batcher, suffix_batcher, ids, params),
    )
    .await
}

async fn run_text_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    suffix_batcher: bool,
    prompt: String,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let ids = engine
        .tokenizer
        .encode(&prompt, engine.tokenizer.add_bos_token);
    run_token_generation(engine, batcher, suffix_batcher, ids, params).await
}

pub(super) async fn run_token_generation(
    engine: Arc<Engine>,
    batcher: Option<Arc<ContinuousBatcher>>,
    suffix_batcher: bool,
    ids: Vec<u32>,
    params: GenerateParams,
) -> Result<(String, Vec<u32>, GenerationStats)> {
    let cancel = Arc::new(AtomicBool::new(false));
    let _cancel_guard = CancelOnDrop(Arc::clone(&cancel));
    if let Some(ref b) = batcher
        && batcher_eligible_for_params(&params, suffix_batcher)
    {
        let (out_ids, stats) = b.generate_tokens(ids, params, None, Some(cancel)).await?;
        let text = engine.tokenizer.decode(&out_ids, true);
        return Ok((text, out_ids, stats));
    }
    Ok(tokio::task::spawn_blocking(move || {
        let (out_ids, stats) =
            engine.generate_tokens_cancellable(&ids, &params, None, Some(cancel))?;
        let text = engine.tokenizer.decode(&out_ids, true);
        Ok::<_, crate::serving::EngineError>((text, out_ids, stats))
    })
    .await??)
}

pub(crate) fn is_fatal_device_error(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("device was lost")
        || lower.contains("device is lost")
        || lower.contains("device_poison")
        || lower.contains("vkallocatememory")
        || lower.contains("error_device_lost")
        || lower.contains("hsa_status_error")
        || lower.contains("hiperror")
        || lower.contains("memory fault")
        || lower.contains("illegal address")
        || lower.contains("gpu hang")
        || lower.contains("usb4 send failed")
        || lower.contains("usb4 recv failed")
        || lower.contains("usb4-rdma collective")
        || lower.contains("usb4 recv timed out")
        || lower.contains("connectionclosed")
        || lower.contains("transportreset")
        || lower.contains("rdma_write_imm")
        || lower.contains("usb4-rdma error")
        || lower.contains("peer or link failed")
        || lower.contains("transporterr")
}

pub(crate) fn validate_sampling_params(
    temperature: f32,
    top_p: f32,
) -> std::result::Result<(), HttpError> {
    if !temperature.is_finite() || temperature < 0.0 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": "temperature must be a finite number >= 0", "type": "invalid_request_error", "code": "invalid_temperature"}}),
            ),
        ));
    }
    if !top_p.is_finite() || !(0.0..=1.0).contains(&top_p) {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(
                json!({"error": {"message": "top_p must be a finite number in [0, 1]", "type": "invalid_request_error", "code": "invalid_top_p"}}),
            ),
        ));
    }
    Ok(())
}

pub(super) fn hardware_default_stack(dev: &Device) -> (DubuConfig, NpuCapability) {
    let npu = crate::serving::probe_npu();
    let ram = MemoryBudget::detect_system_ram();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let stack = DubuConfig::for_hardware(&dev.profile, &npu, ram, cores);
    (stack, npu)
}

pub(super) fn record_timeout_metrics(
    metrics: &ServerMetrics,
    registry: &crate::metrics::MetricsRegistry,
    model_id: &str,
) {
    metrics.requests_timed_out.fetch_add(1, Ordering::Relaxed);
    registry.record_model_failure(model_id);
}

pub(super) fn record_timeout_metrics_once(
    metrics: &ServerMetrics,
    registry: &crate::metrics::MetricsRegistry,
    model_id: &str,
    failure_recorded: &std::sync::atomic::AtomicBool,
) {
    if !failure_recorded.swap(true, Ordering::AcqRel) {
        record_timeout_metrics(metrics, registry, model_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn stats(prompt_tokens: usize, prefix_reused_tokens: usize) -> GenerationStats {
        GenerationStats {
            prompt_tokens,
            prefix_reused_tokens,
            generated_tokens: 2,
            ttft_ms: 10.0,
            tpot_ms: 5.0,
            itl_ms: vec![5.0],
            prefill_tok_s: 100.0,
            decode_tok_s: 100.0,
            effective_bandwidth_gbs: 1.0,
            peak_bandwidth_pct: 1.0,
            kernel_launches: 1,
            draft_accepted_tokens: 0,
            draft_proposed_tokens: 0,
            comm_ms: 0.0,
            rdma_tx_bytes: 0,
            rdma_rx_bytes: 0,
            allreduce_calls: 0,
            kv_compactions: 0,
            kv_tokens_evicted: 0,
            kv_compression_ratio: None,
            npu: None,
        }
    }

    #[test]
    fn prefix_queried_tokens_excludes_disabled_cache() {
        use crate::metrics::MetricsRegistry;
        let registry = MetricsRegistry::default();
        let st = stats(10, 4);
        registry.record_generation_with_elapsed("m", &st, None, 0);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 0);
        assert_eq!(m.prefix_hit_tokens.load(Ordering::Relaxed), 4);

        registry.record_generation_with_elapsed("m", &st, None, 10);
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 10);
        let queried = m.prefix_queried_tokens.load(Ordering::Relaxed);
        let hits = m.prefix_hit_tokens.load(Ordering::Relaxed);
        let ratio = hits as f64 / queried as f64;
        assert!((ratio - 0.8).abs() < 1e-9);
    }

    #[test]
    fn timeout_records_model_failure_once() {
        use crate::metrics::MetricsRegistry;
        let metrics = ServerMetrics::default();
        let registry = MetricsRegistry::default();
        record_timeout_metrics(&metrics, &registry, "m");
        assert_eq!(metrics.requests_timed_out.load(Ordering::Relaxed), 1);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m.requests_failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn timeout_and_worker_error_share_single_failure_claim() {
        use crate::metrics::MetricsRegistry;

        // Timeout wins the race; worker error must not double-count.
        let metrics = ServerMetrics::default();
        let registry = MetricsRegistry::default();
        let claimed = AtomicBool::new(false);
        record_timeout_metrics_once(&metrics, &registry, "m", &claimed);
        if !claimed.swap(true, Ordering::AcqRel) {
            registry.record_model_failure("m");
            metrics.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
        assert_eq!(metrics.requests_timed_out.load(Ordering::Relaxed), 1);
        assert_eq!(metrics.requests_failed.load(Ordering::Relaxed), 0);
        let m = registry
            .snapshot_models()
            .into_iter()
            .find(|(id, _)| id == "m")
            .unwrap()
            .1;
        assert_eq!(m.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m.requests_failed.load(Ordering::Relaxed), 1);

        // Worker error wins the race; timeout must not double-count.
        let metrics2 = ServerMetrics::default();
        let registry2 = MetricsRegistry::default();
        let claimed2 = AtomicBool::new(false);
        if !claimed2.swap(true, Ordering::AcqRel) {
            registry2.record_model_failure("m");
            metrics2.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
        record_timeout_metrics_once(&metrics2, &registry2, "m", &claimed2);
        assert_eq!(metrics2.requests_timed_out.load(Ordering::Relaxed), 0);
        assert_eq!(metrics2.requests_failed.load(Ordering::Relaxed), 1);
        let m2 = registry2
            .snapshot_models()
            .into_iter()
            .find(|(id, _)| id == "m")
            .unwrap()
            .1;
        assert_eq!(m2.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(m2.requests_failed.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn infill_records_e2e_and_queue_histograms() {
        use crate::metrics::MetricsRegistry;
        let registry = MetricsRegistry::default();
        let st = stats(8, 2);
        registry.record_generation_with_elapsed("m", &st, Some(0.25), 8);
        let entries = registry.snapshot_models();
        let m = entries.iter().find(|(id, _)| id == "m").unwrap().1.clone();
        assert_eq!(m.e2e_latency.count(), 1);
        assert_eq!(m.queue_time.count(), 1);
        assert_eq!(m.prefix_queried_tokens.load(Ordering::Relaxed), 8);
    }
}
