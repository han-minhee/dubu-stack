use super::*;

#[test]
fn batcher_suffix_route_gating_and_server_state_flag() {
    use crate::serving::{GenerateParams, KvCompactionMode, KvCompactionParams, SpeculativeConfig};
    use crate::state::{batcher_eligible_for_params, suffix_batcher_for_stack};
    use dubu_core::core::DraftStrategyKind;

    let spec_params = |strategy: DraftStrategyKind| GenerateParams {
        speculative: SpeculativeConfig {
            strategy,
            ..SpeculativeConfig::default()
        },
        ..GenerateParams::default()
    };
    let suffix_params = spec_params(DraftStrategyKind::Suffix);

    // Default-off: plain requests stay on the batcher, suffix requests keep the engine path.
    assert!(batcher_eligible_for_params(
        &GenerateParams::default(),
        false
    ));
    assert!(!batcher_eligible_for_params(&suffix_params, false));
    // Enabled: only suffix-only spec is routed to the batcher.
    assert!(batcher_eligible_for_params(&suffix_params, true));
    for strategy in [
        DraftStrategyKind::Ngram,
        DraftStrategyKind::Mtp,
        DraftStrategyKind::SelfDraft,
        DraftStrategyKind::Npu,
    ] {
        assert!(
            !batcher_eligible_for_params(&spec_params(strategy), true),
            "{strategy:?} must keep the direct engine path"
        );
    }
    // KV compaction still bypasses the batcher.
    let compacting = GenerateParams {
        kv_compaction: KvCompactionParams {
            mode: KvCompactionMode::SinkSliding,
            ..KvCompactionParams::default()
        },
        ..GenerateParams::default()
    };
    assert!(!batcher_eligible_for_params(&compacting, true));

    let expected_default = crate::serving::suffix_batcher_requested(false);
    assert_eq!(
        suffix_batcher_for_stack(&DubuConfig::default()),
        expected_default
    );

    let mut stack = DubuConfig::default();
    stack.engine.speculative.suffix_batcher = true;
    assert!(suffix_batcher_for_stack(&stack));
}

#[test]
fn fatal_error_classification_and_sampling_validation() {
    assert!(is_fatal_device_error(
        "distributed error: distributed protocol error: usb4 send failed with status ConnectionClosed"
    ));
    assert!(is_fatal_device_error(
        "distributed timeout: usb4 recv timed out"
    ));
    assert!(is_fatal_device_error(
        "HSA_STATUS_ERROR_MEMORY_FAULT on device 0"
    ));
    assert!(is_fatal_device_error(
        "model error: unsupported or invalid model: distributed protocol error: rdma_write_imm send failed with status TransportErr"
    ));
    assert!(is_fatal_device_error(
        "distributed error: distributed protocol error: usb4-rdma error: peer or link failed"
    ));
    assert!(!is_fatal_device_error("KV error: out of blocks"));

    assert!(validate_sampling_params(0.0, 0.95).is_ok());
    assert!(validate_sampling_params(-0.1, 0.95).is_err());
    assert!(validate_sampling_params(f32::NAN, 0.95).is_err());
    assert!(validate_sampling_params(0.7, 1.5).is_err());
}

#[test]
fn fatal_error_classification_excludes_benign_strings() {
    assert!(!is_fatal_device_error(
        "client closed connection: broken pipe"
    ));
    assert!(!is_fatal_device_error("worker channel poisoned"));
    assert!(is_fatal_device_error(
        "VK_ERROR_DEVICE_LOST on queue submit"
    ));
    assert!(is_fatal_device_error("device_poison detected on queue"));
}

#[test]
fn idle_reaper_policy_respects_exempt_paths_and_in_flight() {
    use crate::idle::{IdleTracker, is_exempt_path, select_idle_models_to_sleep};
    use std::time::Duration;

    assert!(is_exempt_path("/healthz"));
    assert!(is_exempt_path("/readyz"));
    assert!(is_exempt_path("/metrics"));
    assert!(is_exempt_path("/props"));
    assert!(is_exempt_path("/"));
    assert!(!is_exempt_path("/v1/chat/completions"));

    let tracker = IdleTracker::new(1000);
    assert!(!tracker.is_idle_at(1500, Duration::from_secs(1)));
    assert!(tracker.is_idle_at(2000, Duration::from_secs(1)));

    let loaded = vec!["m1".to_owned()];
    assert!(select_idle_models_to_sleep(true, 0, true, &loaded).is_empty());
    assert!(select_idle_models_to_sleep(false, 1, true, &loaded).is_empty());
    assert!(select_idle_models_to_sleep(false, 0, false, &loaded).is_empty());
    assert_eq!(select_idle_models_to_sleep(false, 0, true, &loaded), loaded);
}

#[tokio::test]
async fn admission_queue_wait_absorbs_bursts_and_enforces_cap_and_drain() {
    use axum::http::StatusCode;
    use std::time::Duration;

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let mut stack = DubuConfig::default();
    stack.server.max_concurrent_requests = 2;
    let state = Arc::new(ServerState::with_config(dev, vec![], stack));
    state.set_queue_wait_timeout(Some(Duration::from_millis(500)));
    state.set_max_admission_waiters(Some(2));

    // 1. Transient burst absorption: hold both slots, spawn 2 burst waiters, release after 25ms.
    let p1 = state.acquire_request_slot().unwrap();
    let p2 = state.acquire_request_slot().unwrap();
    let s_a = Arc::clone(&state);
    let s_b = Arc::clone(&state);
    let t_a = tokio::spawn(async move { s_a.acquire_request_slot_async().await });
    let t_b = tokio::spawn(async move { s_b.acquire_request_slot_async().await });

    // Wait until both burst callers are queued, then verify a 3rd caller trips the bounded cap.
    for _ in 0..50 {
        if state.metrics_snapshot().requests_waiting_admission == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(
        state.metrics_snapshot().requests_waiting_admission,
        2,
        "expected both burst callers waiting in admission queue"
    );
    let overflow = state.acquire_request_slot_async().await;
    let overflow_resp = overflow.expect_err("3rd waiter should hit bounded admission queue cap");
    assert_eq!(overflow_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        overflow_resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );

    // Release the held slots: both queued burst callers must acquire cleanly with 0 errors.
    drop(p1);
    drop(p2);
    let qa = t_a.await.unwrap().expect("waiter A should acquire slot");
    let qb = t_b.await.unwrap().expect("waiter B should acquire slot");
    drop(qa);
    drop(qb);

    let snap = state.metrics_snapshot();
    assert_eq!(snap.requests_waiting_admission, 0);
    assert_eq!(snap.requests_queued_total, 2);
    assert_eq!(snap.requests_rejected_busy, 1);

    let prom = crate::metrics::render_prometheus_text(&state);
    assert!(
        prom.contains("dubu:admission_queue_waiting 0")
            && prom.contains("dubu:requests_queued_total 2"),
        "missing admission queue metrics in Prometheus output: {prom}"
    );

    // 2. Queue wait timeout: hold both slots with short 40ms timeout and expect fast 503.
    state.set_queue_wait_timeout(Some(Duration::from_millis(40)));
    let h1 = state.acquire_request_slot().unwrap();
    let h2 = state.acquire_request_slot().unwrap();
    let started = std::time::Instant::now();
    let timed_out = state
        .acquire_request_slot_async()
        .await
        .expect_err("expected 503 after queue wait timeout");
    assert_eq!(timed_out.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(
        started.elapsed() >= Duration::from_millis(30)
            && started.elapsed() < Duration::from_millis(400),
        "unexpected timeout wait duration: {:?}",
        started.elapsed()
    );

    // 3. Instant graceful drain wakeup: waiter with 10s budget must abort immediately on begin_drain().
    state.set_queue_wait_timeout(Some(Duration::from_secs(10)));
    let s_drain = Arc::clone(&state);
    let drain_started = std::time::Instant::now();
    let t_drain = tokio::spawn(async move { s_drain.acquire_request_slot_async().await });
    tokio::time::sleep(Duration::from_millis(15)).await;
    state.begin_drain();
    let drain_resp = t_drain
        .await
        .unwrap()
        .expect_err("waiter must fail fast on begin_drain()");
    assert_eq!(drain_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        drain_resp
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok()),
        Some("5")
    );
    assert!(
        drain_started.elapsed() < Duration::from_millis(400),
        "drain wakeup should not wait for full queue_wait_timeout: {:?}",
        drain_started.elapsed()
    );
    drop(h1);
    drop(h2);
}

#[test]
fn batcher_config_decouples_prefill_chunk_from_http_concurrency() {
    assert_eq!(
        crate::serving::DubuConfig::default()
            .server
            .max_concurrent_requests,
        16
    );

    // 128 GiB Strix Halo default: engine.max_batch=512 (prefill scratch) + server concurrency=64.
    let (cfg, opts) = crate::state::batcher_config_for_server(512, 64, false, 0);
    assert_eq!(cfg.max_batch, 512);
    assert_eq!(cfg.prefill_chunk_size, 512);
    assert_eq!(opts.max_prefill_tokens_per_step, 512);
    assert!(cfg.max_queue_depth >= 512);

    // Lowering HTTP concurrency never shrinks prefill chunking.
    let (low_c_cfg, low_c_opts) = crate::state::batcher_config_for_server(512, 8, false, 0);
    assert_eq!(low_c_cfg.prefill_chunk_size, 512);
    assert_eq!(low_c_opts.max_prefill_tokens_per_step, 512);

    // High HTTP concurrency expands batcher queue depth while preserving 512-tok prefill chunks.
    let (high_c_cfg, high_c_opts) = crate::state::batcher_config_for_server(512, 256, true, 7);
    assert_eq!(high_c_cfg.prefill_chunk_size, 512);
    assert_eq!(high_c_opts.max_prefill_tokens_per_step, 512);
    assert_eq!(high_c_cfg.max_queue_depth, 1024);
    assert!(high_c_opts.enable_suffix_spec);
    assert_eq!(high_c_opts.suffix_max_draft, 7);

    // Compact devices align prefill chunking with their smaller engine scratch budget.
    let (compact_cfg, compact_opts) = crate::state::batcher_config_for_server(128, 8, false, 0);
    assert_eq!(compact_cfg.prefill_chunk_size, 128);
    assert_eq!(compact_opts.max_prefill_tokens_per_step, 128);
}
