#![cfg(feature = "media")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use dubu_server::media::{
    ComfyClient, JobStatus, JobStore, MediaConfig, MediaService, build_router, validate_job_id,
};
use reqwest::Client;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::net::TcpListener;

fn catalog_media_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("catalog/media")
}

#[derive(Default)]
struct ChaosComfyState {
    unavailable: std::sync::atomic::AtomicBool,
    prompt_calls: AtomicUsize,
    history_calls: AtomicUsize,
    interrupt_calls: AtomicUsize,
    queue_delete_calls: AtomicUsize,
    fail_history_attempts: usize,
    hang_history: bool,
    render_delay: Mutex<Option<Duration>>,
}

async fn spawn_chaos_comfy(state: Arc<ChaosComfyState>) -> (String, tokio::task::JoinHandle<()>) {
    let app = Router::new()
        .route(
            "/queue",
            get(|State(st):State<Arc<ChaosComfyState>>| async move {
                if st.unavailable.load(Ordering::SeqCst) {return StatusCode::SERVICE_UNAVAILABLE.into_response();}
                Json(json!({"queue_running":[],"queue_pending":[]})).into_response()
            }).post(
                |State(st): State<Arc<ChaosComfyState>>, Json(body): Json<Value>| async move {
                    if body.get("delete").is_some() {
                        st.queue_delete_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    Json(json!({}))
                },
            ),
        )
        .route(
            "/interrupt",
            post(|State(st): State<Arc<ChaosComfyState>>, Json(body): Json<Value>| async move {
                assert!(body["prompt_id"].as_str().is_some_and(|id|!id.is_empty()));
                st.interrupt_calls.fetch_add(1, Ordering::SeqCst);
                Json(json!({}))
            }),
        )
        .route(
            "/prompt",
            post(
                |State(st): State<Arc<ChaosComfyState>>, Json(body): Json<Value>| async move {
                    st.prompt_calls.fetch_add(1, Ordering::SeqCst);
                    let id = body["prompt_id"].as_str().unwrap_or("p1").to_owned();
                    Json(json!({"prompt_id": id}))
                },
            ),
        )
        .route(
            "/history/{id}",
            get(
                |State(st): State<Arc<ChaosComfyState>>, AxumPath(id): AxumPath<String>| async move {
                    let delay = *st.render_delay.lock().unwrap();
                    if let Some(delay) = delay {
                        tokio::time::sleep(delay).await;
                    }
                    let attempt = st.history_calls.fetch_add(1, Ordering::SeqCst);
                    if attempt < st.fail_history_attempts {
                        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"err": "transient"})))
                            .into_response();
                    }
                    if st.hang_history {
                        return Json(json!({})).into_response();
                    }
                    Json(json!({
                        id: {
                            "status": {"status_str": "success"},
                            "outputs": {
                                "save": {
                                    "images": [{"filename": "out.png", "subfolder": "", "type": "output"}]
                                }
                            }
                        }
                    }))
                    .into_response()
                },
            ),
        )
        .route(
            "/view",
            get(|Query(_q): Query<std::collections::HashMap<String, String>>| async move {
                (StatusCode::OK, b"\x89PNG\r\n\x1a\nmockpng".to_vec())
            }),
        )
        .with_state(state);

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), handle)
}

#[test]
fn corrupt_ledger_quarantined_and_traversal_rejected() {
    let dir = TempDir::new().unwrap();
    let store = JobStore::new(dir.path()).unwrap();

    // Plant a truncated corrupt JSON file in jobs_dir and a sibling file outside scratch_root.
    let bad_path = store.jobs_dir.join("mj_corrupt.json");
    std::fs::write(&bad_path, "{broken json").unwrap();
    let sibling_sentinel = dir.path().join("do_not_delete.txt");
    std::fs::write(&sibling_sentinel, b"keep").unwrap();

    // Path traversal checks
    assert!(validate_job_id("..").is_err());
    assert!(validate_job_id("a/b").is_err());
    assert!(store.get_job("../escape").is_err());
    assert!(store.scratch_dir("../escape").is_err());
    store.purge_scratch("..");
    assert!(
        sibling_sentinel.is_file(),
        "purge_scratch('..') escaped scratch_root!"
    );

    // Submitting and listing must quarantine corrupt ledger instead of poisoning store.
    let (j1, created) = store
        .submit_job(
            "k1",
            "h1",
            "image",
            "krea-2-turbo-bf16",
            "P2_image",
            json!({}),
            8,
        )
        .unwrap();
    assert!(created);
    assert!(!bad_path.exists());
    assert!(store.jobs_dir.join("mj_corrupt.json.corrupt").is_file());

    // Pre-cancelled job must not block claim_next_queued for later queued jobs.
    store.request_cancel(&j1.job_id).unwrap();
    let (j2, _) = store
        .submit_job(
            "k2",
            "h2",
            "image",
            "krea-2-turbo-bf16",
            "P3_video",
            json!({}),
            8,
        )
        .unwrap();
    let claimed = store.claim_next_queued().unwrap().unwrap();
    assert_eq!(claimed.job_id, j2.job_id);
    assert_eq!(claimed.status, JobStatus::Scheduled);
}

#[tokio::test]
async fn router_rejects_invalid_job_ids_bad_params_and_slowloris_body() {
    let dir = TempDir::new().unwrap();
    let comfy_st = Arc::new(ChaosComfyState::default());
    let (comfy_url, comfy_task) = spawn_chaos_comfy(comfy_st).await;

    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        comfy_url,
        dir.path(),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.start_job_worker = false;
    cfg.poll_interval = Duration::from_millis(5);

    let svc = MediaService::new(cfg, None, None).unwrap();
    let router = build_router(Arc::clone(&svc), None, true, "127.0.0.1").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv = tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });

    // Raw TCP tests path-traversal segments verbatim (HTTP client libraries normalize `..`).
    for raw_req in [
        "GET /v1/media/jobs/.. HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        "GET /v1/media/jobs/../artifact HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        "DELETE /v1/media/jobs/.. HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
    ] {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(raw_req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        s.read_to_end(&mut buf).await.unwrap();
        let text = String::from_utf8_lossy(&buf);
        assert!(
            text.starts_with("HTTP/1.1 400"),
            "raw_req={raw_req}, got={text}"
        );
    }

    let client = Client::new();
    let bad_resp = client
        .get(format!("http://{addr}/v1/media/jobs/bad.id"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);

    // Parameter bounds / u32 truncation guards
    for bad in [
        json!({"model": "krea-2-turbo-bf16", "prompt": "cat", "steps": 4294967296u64}),
        json!({"model": "krea-2-turbo-bf16", "prompt": "cat", "steps": 0}),
        json!({"model": "krea-2-turbo-bf16", "prompt": "cat", "cfg": -1.0}),
        json!({"model": "krea-2-turbo-bf16", "prompt": "cat", "loras": [{"name": "style_comic", "strength": 99.0}]}),
        json!({"model": "wan2.2-ti2v-5b", "prompt": "cat", "frames": 0}),
        json!({"model": "wan2.2-ti2v-5b", "prompt": "cat", "fps": 999}),
        json!({"model": "minimax-h3-image", "kind": "cover", "prompt": "cat", "reference_b64": "AQID"}),
    ] {
        let resp = client
            .post(format!("http://{addr}/v1/media/jobs"))
            .json(&bad)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "bad={bad}");
    }

    // Router handles truncated/aborted request body over raw TCP cleanly without hanging or panicking.
    {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut raw = tokio::net::TcpStream::connect(addr).await.unwrap();
        raw.write_all(
            b"POST /v1/media/jobs HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 100\r\nConnection: close\r\n\r\n{\"partial\":",
        )
        .await
        .unwrap();
        raw.shutdown().await.unwrap();
        let mut buf = Vec::new();
        let _ = raw.read_to_end(&mut buf).await;
    }

    // Health check still responsive after aborted body.
    let health = client
        .get(format!("http://{addr}/healthz"))
        .send()
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);

    srv.abort();
    comfy_task.abort();
}

#[tokio::test]
async fn sync_generate_concurrent_idempotency_race_runs_comfy_once() {
    let dir = TempDir::new().unwrap();
    let comfy_st = Arc::new(ChaosComfyState::default());
    *comfy_st.render_delay.lock().unwrap() = Some(Duration::from_millis(40));
    let (comfy_url, comfy_task) = spawn_chaos_comfy(Arc::clone(&comfy_st)).await;

    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        comfy_url,
        dir.path(),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.start_job_worker = false;
    cfg.poll_interval = Duration::from_millis(5);
    let svc = MediaService::new(cfg, None, None).unwrap();

    let req_id = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let payload = json!({
        "model": "krea-2-turbo-bf16",
        "prompt": "race idempotent dog",
        "request_id": req_id
    });

    let mut handles = Vec::new();
    for _ in 0..8 {
        let svc = Arc::clone(&svc);
        let p = payload.clone();
        handles.push(tokio::spawn(async move { svc.generate(p).await }));
    }
    let mut shas = Vec::new();
    for h in handles {
        let out = h.await.unwrap().unwrap();
        shas.push(out["data"][0]["sha256"].as_str().unwrap().to_owned());
    }
    assert!(shas.iter().all(|s| s == &shas[0]));
    assert_eq!(comfy_st.prompt_calls.load(Ordering::SeqCst), 1);

    let conflict = svc
        .generate(json!({
            "model": "krea-2-turbo-bf16",
            "prompt": "different prompt",
            "request_id": req_id
        }))
        .await
        .unwrap_err();
    assert_eq!(conflict.code, "image_request_id_conflict");

    comfy_task.abort();
}

#[tokio::test]
async fn comfy_poll_chaos_recovers_transient_errors_and_cancels_on_timeout_and_drop() {
    // 1. Transient poll errors (< 5) recover smoothly.
    let comfy_st = Arc::new(ChaosComfyState {
        fail_history_attempts: 3,
        ..Default::default()
    });
    let (url, task1) = spawn_chaos_comfy(Arc::clone(&comfy_st)).await;
    let client = ComfyClient::new(url, Duration::from_millis(5), Duration::from_secs(2)).unwrap();
    let media = client
        .render_media("p-recover", &json!({}), || false)
        .await
        .unwrap();
    assert!(media.bytes.starts_with(b"\x89PNG"));
    task1.abort();

    // 2. Render timeout cancels queued job and interrupts ComfyUI.
    let hang_st = Arc::new(ChaosComfyState {
        hang_history: true,
        ..Default::default()
    });
    let (url2, task2) = spawn_chaos_comfy(Arc::clone(&hang_st)).await;
    let client2 =
        ComfyClient::new(url2, Duration::from_millis(5), Duration::from_millis(60)).unwrap();
    let err = client2
        .render_media("p-timeout", &json!({}), || false)
        .await
        .unwrap_err();
    assert_eq!(err.code, "comfy_render_timeout");
    assert!(hang_st.queue_delete_calls.load(Ordering::SeqCst) >= 1);
    assert!(hang_st.interrupt_calls.load(Ordering::SeqCst) >= 1);
    task2.abort();

    // 3. Dropping MediaService::generate() mid-flight triggers SyncRenderDropGuard interrupt.
    let dir = TempDir::new().unwrap();
    let drop_st = Arc::new(ChaosComfyState::default());
    *drop_st.render_delay.lock().unwrap() = Some(Duration::from_millis(500));
    let (url3, task3) = spawn_chaos_comfy(Arc::clone(&drop_st)).await;
    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        url3,
        dir.path(),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.start_job_worker = false;
    let svc = MediaService::new(cfg, None, None).unwrap();
    let _ = tokio::time::timeout(
        Duration::from_millis(60),
        svc.generate(json!({"model": "krea-2-turbo-bf16", "prompt": "abort me"})),
    )
    .await;
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(drop_st.queue_delete_calls.load(Ordering::SeqCst) >= 1);
    assert!(drop_st.interrupt_calls.load(Ordering::SeqCst) >= 1);
    task3.abort();

    let _ = Body::empty();
}

#[tokio::test]
async fn independent_workers_overlap_and_limit_admission() {
    let dir = TempDir::new().unwrap();
    let left = Arc::new(ChaosComfyState {
        hang_history: true,
        ..Default::default()
    });
    let right = Arc::new(ChaosComfyState {
        hang_history: true,
        ..Default::default()
    });
    let (url, task) = spawn_chaos_comfy(left.clone()).await;
    let (url2, task2) = spawn_chaos_comfy(right.clone()).await;
    let mut cfg = MediaConfig::new(
        url.clone(),
        dir.path(),
        "catalog/media/models.json",
        "catalog/media/workflows",
    );
    cfg.extra_comfy_urls = vec![format!("{url}/")];
    assert!(MediaService::new(cfg.clone(), None, None).is_err());
    cfg.extra_comfy_urls = vec![url2];
    cfg.max_active_jobs = 2;
    cfg.poll_interval = Duration::from_millis(10);
    let svc = MediaService::new(cfg, None, None).unwrap();
    assert_eq!(svc.health().await["reachable_comfy_workers"], 2);
    let image = json!({"model":"krea-2-turbo-bf16","prompt":"cat","idempotency_key":"one"});
    let video = json!({"model":"ltx-2.5-distilled","prompt":"waves","size":"768x512","frames":25,"idempotency_key":"two"});
    let (first, created) = svc.submit_media_job(image.clone()).unwrap();
    assert!(created);
    let (second, _) = svc.submit_media_job(video).unwrap();
    tokio::time::timeout(Duration::from_secs(5), async {
        while left.prompt_calls.load(Ordering::SeqCst) == 0
            || right.prompt_calls.load(Ordering::SeqCst) == 0
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("both jobs submitted before either completes");
    let (retry, created) = svc.submit_media_job(image).unwrap();
    assert!(!created);
    assert_eq!(retry.job_id, first.job_id);
    let err = svc
        .submit_media_job(json!({"model":"krea-2-turbo-bf16","prompt":"third"}))
        .unwrap_err();
    assert_eq!(err.status, StatusCode::TOO_MANY_REQUESTS);
    svc.cancel_media_job(&first.job_id).unwrap();
    tokio::time::timeout(Duration::from_secs(4), async {
        while !svc
            .get_media_job(&first.job_id)
            .unwrap()
            .status
            .is_terminal()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    assert!(
        !svc.get_media_job(&second.job_id)
            .unwrap()
            .status
            .is_terminal()
    );
    assert_eq!(
        left.interrupt_calls.load(Ordering::SeqCst) + right.interrupt_calls.load(Ordering::SeqCst),
        1
    );
    svc.cancel_media_job(&second.job_id).unwrap();
    svc.shutdown();
    task.abort();
    task2.abort();
}

#[tokio::test]
async fn offline_worker_leaves_jobs_queued_until_recovery() {
    let dir = TempDir::new().unwrap();
    let state = Arc::new(ChaosComfyState {
        hang_history: true,
        ..Default::default()
    });
    state.unavailable.store(true, Ordering::SeqCst);
    let (url, task) = spawn_chaos_comfy(state.clone()).await;
    let cfg = MediaConfig::new(
        url,
        dir.path(),
        "catalog/media/models.json",
        "catalog/media/workflows",
    );
    let svc = MediaService::new(cfg, None, None).unwrap();
    let (job, _) = svc
        .submit_media_job(json!({"model":"krea-2-turbo-bf16","prompt":"test"}))
        .unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(
        svc.get_media_job(&job.job_id).unwrap().status,
        JobStatus::Queued
    );
    assert_eq!(state.prompt_calls.load(Ordering::SeqCst), 0);
    state.unavailable.store(false, Ordering::SeqCst);
    tokio::time::timeout(Duration::from_secs(6), async {
        while state.prompt_calls.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();
    svc.shutdown();
    task.abort();
}
