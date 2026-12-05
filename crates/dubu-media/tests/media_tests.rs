use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use dubu_media::jobs::{JobStatus, MediaJobStore, StoreError, TransitionPatch};
use dubu_media::models::{load_lock, verify_model_root};
use dubu_media::video::{VCN_CODEC_ORDER, build_ffmpeg_args};
use dubu_media::workflows::{
    build_krea2_workflow, build_minimax_h3_workflow, build_wan22_ti2v_workflow, canonical_digest,
};
use dubu_media::{MediaConfig, MediaService, build_router};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

fn catalog_media_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("catalog/media")
}

#[derive(Default)]
struct MockComfyState {
    prompts: Vec<(String, Value)>,
    uploaded: Vec<(String, Vec<u8>)>,
    busy: bool,
}

async fn spawn_mock_comfy() -> (String, Arc<Mutex<MockComfyState>>) {
    let state = Arc::new(Mutex::new(MockComfyState::default()));
    let app = Router::new()
        .route(
            "/queue",
            get(|State(st): State<Arc<Mutex<MockComfyState>>>| async move {
                let busy = st.lock().unwrap().busy;
                if busy {
                    Json(json!({"queue_running": [["job"]], "queue_pending": []}))
                } else {
                    Json(json!({"queue_running": [], "queue_pending": []}))
                }
            })
            .post(|| async { Json(json!({})) }),
        )
        .route("/interrupt", post(|| async { Json(json!({})) }))
        .route(
            "/upload/image",
            post(|State(st): State<Arc<Mutex<MockComfyState>>>, body: Bytes| async move {
                let name = "uploaded.png".to_owned();
                st.lock().unwrap().uploaded.push((name.clone(), body.to_vec()));
                Json(json!({"name": name, "subfolder": ""}))
            }),
        )
        .route(
            "/prompt",
            post(|State(st): State<Arc<Mutex<MockComfyState>>>, Json(body): Json<Value>| async move {
                let id = body["prompt_id"].as_str().unwrap_or("p1").to_owned();
                st.lock().unwrap().prompts.push((id.clone(), body["prompt"].clone()));
                Json(json!({"prompt_id": id}))
            }),
        )
        .route(
            "/history/{id}",
            get(|AxumPath(id): AxumPath<String>| async move {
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
            }),
        )
        .route(
            "/view",
            get(|Query(_q): Query<std::collections::HashMap<String, String>>| async move {
                (StatusCode::OK, b"\x89PNG\r\n\x1a\nmockpng".to_vec())
            }),
        )
        .with_state(Arc::clone(&state));

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{addr}"), state)
}

async fn raw_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    bearer: Option<&str>,
    body: Option<&[u8]>,
) -> (u16, String, Vec<u8>) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or(&[]);
    let auth = bearer
        .map(|b| format!("Authorization: Bearer {b}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    if !payload.is_empty() {
        stream.write_all(payload).await.unwrap();
    }
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP response boundary");
    let head = String::from_utf8_lossy(&raw[..split]).to_string();
    let status = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap();
    (status, head, raw[split + 4..].to_vec())
}

#[test]
fn workflow_builders_and_validation() {
    let workflows = catalog_media_dir().join("workflows");
    let krea = build_krea2_workflow(
        &workflows,
        "a ceramic cup",
        1536,
        1024,
        123,
        8,
        1.0,
        Some("krea2_retroanime.safetensors"),
        0.9,
        "dubu/test",
    )
    .unwrap();
    assert_eq!(krea["positive"]["inputs"]["text"], "a ceramic cup");
    assert_eq!(
        krea["lora"]["inputs"]["lora_name"],
        "krea2_retroanime.safetensors"
    );
    assert_eq!(krea["sampler"]["inputs"]["model"][0], "lora");

    let portrait = build_minimax_h3_workflow(
        &workflows,
        "Portrait of <Picture 1> in daylight",
        "portrait",
        42,
        None,
        None,
        Some("ref.png"),
        None,
    )
    .unwrap();
    assert_eq!(portrait["9"]["inputs"]["image"], "ref.png");
    assert!(
        build_minimax_h3_workflow(
            &workflows,
            "no token",
            "portrait",
            42,
            None,
            None,
            Some("ref.png"),
            None
        )
        .is_err()
    );

    let wan = build_wan22_ti2v_workflow(
        &workflows,
        "camera pan across tofu shop",
        1280,
        704,
        121,
        24,
        24,
        5.0,
        7,
        Some("start.png"),
        "dubu/wan22/test",
    )
    .unwrap();
    assert_eq!(wan["latent"]["class_type"], "Wan22ImageToVideoLatent");
    assert!(
        build_wan22_ti2v_workflow(
            &workflows,
            "bad frames",
            1280,
            704,
            120,
            24,
            24,
            5.0,
            7,
            None,
            "p"
        )
        .is_err()
    );
}

#[test]
fn ffmpeg_args_and_model_lock_verification() {
    let args = build_ffmpeg_args(
        std::path::Path::new("in.webp"),
        std::path::Path::new("out.mp4"),
        VCN_CODEC_ORDER[0],
        "/dev/dri/renderD128",
        24,
        22,
    )
    .unwrap();
    assert!(args.contains(&"hevc_vaapi".to_owned()));
    assert!(args.contains(&"/dev/dri/renderD128".to_owned()));

    let lock = load_lock(&catalog_media_dir().join("lock.json")).unwrap();
    assert_eq!(lock.schema, 1);
    let tmp = tempfile::tempdir().unwrap();
    let report = verify_model_root(tmp.path(), &lock, None).unwrap();
    assert!(!report.ok);
    assert!(report.failure_count > 0);
}

#[test]
fn job_store_priority_idempotency_and_crash_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let store = MediaJobStore::new(tmp.path()).unwrap();

    let (j_video, created_v) = store
        .submit_job(
            "k-video",
            "sha_v",
            "video",
            "wan2.2-ti2v-5b",
            "P3_video",
            json!({"a": 1}),
            24,
        )
        .unwrap();
    assert!(created_v);
    let (j_img, created_i) = store
        .submit_job(
            "k-img",
            "sha_i",
            "image",
            "krea-2-turbo-bf16",
            "P2_image",
            json!({"a": 2}),
            8,
        )
        .unwrap();
    assert!(created_i);

    let (dup, created_dup) = store
        .submit_job(
            "k-img",
            "sha_i",
            "image",
            "krea-2-turbo-bf16",
            "P2_image",
            json!({"a": 2}),
            8,
        )
        .unwrap();
    assert!(!created_dup);
    assert_eq!(dup.job_id, j_img.job_id);

    let err = store
        .submit_job(
            "k-img",
            "different_sha",
            "image",
            "krea-2-turbo-bf16",
            "P2_image",
            json!({"a": 3}),
            8,
        )
        .unwrap_err();
    assert!(matches!(err, StoreError::Conflict(_)));

    // P2_image must be claimed before P3_video
    let claimed = store.claim_next_queued().unwrap().unwrap();
    assert_eq!(claimed.job_id, j_img.job_id);
    assert_eq!(claimed.status, JobStatus::Scheduled);

    // Crash recovery marks in-flight jobs FAILED while leaving Queued jobs intact
    let recovered = store.recover_incomplete_jobs().unwrap();
    assert_eq!(recovered, vec![j_img.job_id.clone()]);
    assert_eq!(
        store.get_job(&j_img.job_id).unwrap().unwrap().status,
        JobStatus::Failed
    );
    assert_eq!(
        store.get_job(&j_video.job_id).unwrap().unwrap().status,
        JobStatus::Queued
    );

    // Transition validation + atomic artifact commit
    let claimed2 = store.claim_next_queued().unwrap().unwrap();
    assert_eq!(claimed2.job_id, j_video.job_id);
    assert!(
        store
            .transition(
                &claimed2.job_id,
                JobStatus::Succeeded,
                TransitionPatch::default()
            )
            .is_err()
    );
    let (art_path, sha) = store
        .commit_artifact(&claimed2.job_id, b"hello", "png")
        .unwrap();
    assert!(art_path.is_file());
    assert_eq!(sha.len(), 64);
}

#[tokio::test]
async fn http_gateway_sync_and_async_jobs_end_to_end() {
    let (comfy_url, _mock_state) = spawn_mock_comfy().await;
    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        comfy_url,
        tmp.path(),
        media_dir.join("lock.json"),
        media_dir.join("workflows"),
    );
    cfg.poll_interval = Duration::from_millis(10);
    let service = MediaService::new(cfg, None, None).unwrap();
    let router =
        build_router(Arc::clone(&service), Some("secret-token"), false, "0.0.0.0").unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });

    // Health without auth returns 200
    let (status, _, body) = raw_http(addr, "GET", "/health", None, None).await;
    assert_eq!(status, 200);
    let h: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(h["comfy_reachable"], true);

    // Auth required on /v1/models
    let (status, _, _) = raw_http(addr, "GET", "/v1/models", None, None).await;
    assert_eq!(status, 401);
    let (status, _, _) = raw_http(addr, "GET", "/v1/models", Some("secret-token"), None).await;
    assert_eq!(status, 200);

    // Sync image generation + idempotent replay
    let req_id = "0".repeat(64);
    let payload = json!({
        "model": "krea-2-turbo-bf16",
        "prompt": "handcrafted white tofu",
        "size": "1536x1024",
        "request_id": req_id,
    });
    let body_bytes = serde_json::to_vec(&payload).unwrap();
    let (status, _, resp_bytes) = raw_http(
        addr,
        "POST",
        "/v1/images/generations",
        Some("secret-token"),
        Some(&body_bytes),
    )
    .await;
    assert_eq!(status, 200);
    let resp: Value = serde_json::from_slice(&resp_bytes).unwrap();
    let decoded = BASE64
        .decode(resp["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert!(decoded.starts_with(b"\x89PNG"));

    // Async media job submission, completion polling, and artifact fetch
    let job_req = serde_json::to_vec(&json!({
        "model": "krea-2-turbo-bf16",
        "prompt": "sunlit kitchen",
        "size": "1024x1024",
        "idempotency_key": "async-1",
    }))
    .unwrap();
    let (status, _, job_bytes) = raw_http(
        addr,
        "POST",
        "/v1/media/jobs",
        Some("secret-token"),
        Some(&job_req),
    )
    .await;
    assert_eq!(status, 202);
    let job: Value = serde_json::from_slice(&job_bytes).unwrap();
    let job_id = job["job_id"].as_str().unwrap();

    let mut finished = false;
    for _ in 0..50 {
        let (st, _, b) = raw_http(
            addr,
            "GET",
            &format!("/v1/media/jobs/{job_id}"),
            Some("secret-token"),
            None,
        )
        .await;
        assert_eq!(st, 200);
        let j: Value = serde_json::from_slice(&b).unwrap();
        if j["status"] == "SUCCEEDED" {
            finished = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(finished, "async job did not reach SUCCEEDED");

    let (st, headers, art) = raw_http(
        addr,
        "GET",
        &format!("/v1/media/jobs/{job_id}/artifact"),
        Some("secret-token"),
        None,
    )
    .await;
    assert_eq!(st, 200);
    assert!(headers.to_ascii_lowercase().contains("image/png"));
    assert!(art.starts_with(b"\x89PNG"));
    assert_eq!(
        canonical_digest(&json!({"b": 2, "a": 1})),
        canonical_digest(&json!({"a": 1, "b": 2}))
    );

    service.shutdown();
}
