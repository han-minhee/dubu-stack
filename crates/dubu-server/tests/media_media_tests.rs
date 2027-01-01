#![cfg(feature = "media")]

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
use dubu_server::media::audio::{
    AudioFormat, SttResponseFormat, TranscriptResult, format_stt_response, parse_wav_header,
    pcm16_to_wav,
};
use dubu_server::media::jobs::{JobStatus, JobStore, StoreError, TransitionPatch};
use dubu_server::media::models::{load_lock, verify_model_root};
use dubu_server::media::video::{VCN_CODEC_ORDER, build_ffmpeg_args};
use dubu_server::media::workflows::{
    build_flux3_klein_workflow, build_krea2_workflow, build_ltx25_workflow,
    build_minimax_h3_multi_ref_workflow, build_minimax_h3_video_workflow,
    build_minimax_h3_workflow, build_moss_image_workflow, build_qwen_image_2_1_workflow,
    build_stt_workflow, build_tts_workflow, build_wan22_ti2v_workflow, canonical_digest,
};
use dubu_server::media::{MediaConfig, MediaService, build_router};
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

    let lock = load_lock(&catalog_media_dir().join("models.json")).unwrap();
    assert_eq!(lock.schema, 1);
    let tmp = tempfile::tempdir().unwrap();
    let report = verify_model_root(tmp.path(), &lock, None).unwrap();
    assert!(!report.ok);
    assert!(report.failure_count > 0);
}

#[test]
fn job_store_priority_idempotency_and_crash_recovery() {
    let tmp = tempfile::tempdir().unwrap();
    let store = JobStore::new(tmp.path()).unwrap();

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
        media_dir.join("models.json"),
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
    let (status, _, body) = raw_http(addr, "GET", "/healthz", None, None).await;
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

async fn raw_http_multipart(
    addr: std::net::SocketAddr,
    path: &str,
    bearer: &str,
    boundary: &str,
    body: &[u8],
) -> (u16, String, Vec<u8>) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: multipart/form-data; boundary={boundary}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(req.as_bytes()).await.unwrap();
    stream.write_all(body).await.unwrap();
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
fn h2_2026_workflows_and_audio_helpers() {
    let workflows = catalog_media_dir().join("workflows");

    let flux = build_flux3_klein_workflow(
        &workflows,
        "Studio product render",
        "",
        1024,
        1024,
        7,
        4,
        1.0,
        0.75,
        Some("ref.png"),
        "dubu/flux3",
    )
    .unwrap();
    assert_eq!(flux["positive"]["inputs"]["text"], "Studio product render");
    assert_eq!(flux["reference"]["inputs"]["image"], "ref.png");

    let qwen_img = build_qwen_image_2_1_workflow(
        &workflows,
        "Architectural sketch",
        1024,
        1024,
        9,
        6,
        1.0,
        0.8,
        Some("qwen-image-2.1-turbo-6step.safetensors"),
        1.0,
        None,
        "dubu/qwen21",
    )
    .unwrap();
    assert_eq!(
        qwen_img["lora"]["inputs"]["lora_name"],
        "qwen-image-2.1-turbo-6step.safetensors"
    );

    let moss = build_moss_image_workflow(
        &workflows,
        "Editorial portrait",
        "blurry",
        1024,
        1024,
        11,
        24,
        4.0,
        0.7,
        Some("moss-image-edit.safetensors"),
        0.85,
        Some("portrait.png"),
        "dubu/moss",
    )
    .unwrap();
    assert_eq!(moss["negative"]["inputs"]["text"], "blurry");
    assert_eq!(moss["reference"]["inputs"]["image"], "portrait.png");

    let ltx = build_ltx25_workflow(
        &workflows,
        "Rain over neon alley",
        "",
        768,
        512,
        97,
        24,
        42,
        1.0,
        1.0,
        true,
        None,
        "dubu/ltx25",
    )
    .unwrap();
    assert_eq!(ltx["video_latent"]["inputs"]["length"], 97);
    assert!(ltx.get("decode_audio").is_some());

    let ltx_mute = build_ltx25_workflow(
        &workflows,
        "Silent ocean",
        "",
        768,
        512,
        49,
        24,
        42,
        1.0,
        1.0,
        false,
        Some("first.png"),
        "dubu/ltx25_mute",
    )
    .unwrap();
    assert!(ltx_mute.get("decode_audio").is_none());
    assert!(ltx_mute.get("img2vid").is_some());

    let mm_vid = build_minimax_h3_video_workflow(
        &workflows,
        "Transition shot",
        1280,
        720,
        61,
        24,
        4,
        1.0,
        12,
        true,
        Some("minimax-h3-fl2v-turbo-4step.safetensors"),
        1.0,
        Some("first.png"),
        Some("last.png"),
        "dubu/mmh3v",
    )
    .unwrap();
    assert_eq!(
        mm_vid["lora"]["inputs"]["lora_name"],
        "minimax-h3-fl2v-turbo-4step.safetensors"
    );
    assert!(mm_vid.get("fl2va").is_some());

    let zonos = build_tts_workflow(
        &workflows,
        "zonos3-mini",
        "Welcome to Dubu.",
        "alloy",
        "en-us",
        1.0,
        Some("warm"),
        42,
        Some("speaker.wav"),
        "dubu/zonos",
    )
    .unwrap();
    assert_eq!(zonos["synth"]["inputs"]["emotion"], "warm");
    assert_eq!(zonos["ref_audio"]["inputs"]["audio"], "speaker.wav");

    let libra = build_tts_workflow(
        &workflows,
        "libra-tts",
        "Clear speech.",
        "nova",
        "en-us",
        1.1,
        None,
        42,
        None,
        "dubu/libra",
    )
    .unwrap();
    assert_eq!(libra["synth"]["inputs"]["voice"], "nova");

    let stt = build_stt_workflow(
        &workflows,
        "cohere-transcribe-2.0-nano",
        "clip.wav",
        "en",
        "transcribe",
        "clean",
        true,
        "Dubu terms",
    )
    .unwrap();
    assert_eq!(stt["audio_in"]["inputs"]["audio"], "clip.wav");
    assert_eq!(stt["asr"]["inputs"]["word_timestamps"], true);

    // WAV roundtrip and STT formatting
    let wav = pcm16_to_wav(&[0u8, 1, 2, 3, 4, 5], 24_000, 1);
    assert_eq!(parse_wav_header(&wav), Some((24_000, 1, 16)));
    assert_eq!(AudioFormat::parse("mp3").unwrap(), AudioFormat::Mp3);
    assert_eq!(AudioFormat::parse("opus").unwrap().mime_type(), "audio/ogg");

    let transcript = TranscriptResult {
        text: "Hello world.".into(),
        language: Some("en".into()),
        duration: Some(1.5),
        segments: Vec::new(),
        words: Vec::new(),
    };
    let (srt, _) = format_stt_response(&transcript, SttResponseFormat::Srt);
    assert!(srt.contains("00:00:00,000 --> 00:00:01,500") && srt.contains("Hello world."));
    let (vtt, _) = format_stt_response(&transcript, SttResponseFormat::Vtt);
    assert!(vtt.starts_with("WEBVTT") && vtt.contains("00:00:00.000 --> 00:00:01.500"));
    let (vjson, _) = format_stt_response(&transcript, SttResponseFormat::VerboseJson);
    let parsed: Value = serde_json::from_str(&vjson).unwrap();
    assert_eq!(parsed["duration"], 1.5);
}

#[test]
fn job_store_prioritizes_p1_audio_over_image_and_video() {
    let tmp = tempfile::tempdir().unwrap();
    let store = JobStore::new(tmp.path()).unwrap();

    let (j_vid, _) = store
        .submit_job(
            "v1",
            "s1",
            "video",
            "ltx-2.5-distilled",
            "P3_video",
            json!({}),
            8,
        )
        .unwrap();
    let (j_img, _) = store
        .submit_job(
            "i1",
            "s2",
            "image",
            "flux-3-image-klein",
            "P2_image",
            json!({}),
            8,
        )
        .unwrap();
    let (j_aud, _) = store
        .submit_job("a1", "s3", "tts", "zonos3-mini", "P1_audio", json!({}), 8)
        .unwrap();

    assert_eq!(
        store.claim_next_queued().unwrap().unwrap().job_id,
        j_aud.job_id
    );
    assert_eq!(
        store.claim_next_queued().unwrap().unwrap().job_id,
        j_img.job_id
    );
    assert_eq!(
        store.claim_next_queued().unwrap().unwrap().job_id,
        j_vid.job_id
    );
}

#[tokio::test]
async fn http_gateway_multimodal_images_videos_and_audio_end_to_end() {
    let comfy_state = Arc::new(Mutex::new(MockComfyState::default()));
    let comfy_app = Router::new()
        .route("/queue", get(|| async { Json(json!({"queue_running": [], "queue_pending": []})) }))
        .route("/upload/image", post(|State(st): State<Arc<Mutex<MockComfyState>>>, b: Bytes| async move {
            st.lock().unwrap().uploaded.push(("img.png".into(), b.to_vec()));
            Json(json!({"name": "img.png", "subfolder": ""}))
        }))
        .route("/upload/audio", post(|State(st): State<Arc<Mutex<MockComfyState>>>, b: Bytes| async move {
            st.lock().unwrap().uploaded.push(("in.wav".into(), b.to_vec()));
            Json(json!({"name": "in.wav", "subfolder": ""}))
        }))
        .route("/prompt", post(|State(st): State<Arc<Mutex<MockComfyState>>>, Json(body): Json<Value>| async move {
            let id = body["prompt_id"].as_str().unwrap_or("p1").to_owned();
            st.lock().unwrap().prompts.push((id.clone(), body["prompt"].clone()));
            Json(json!({"prompt_id": id}))
        }))
        .route("/history/{id}", get(|State(st): State<Arc<Mutex<MockComfyState>>>, AxumPath(id): AxumPath<String>| async move {
            let prompt_json = st.lock().unwrap().prompts.iter().find(|(k, _)| k == &id).map(|(_, v)| v.clone()).unwrap_or(Value::Null);
            if prompt_json.get("asr").is_some() {
                return Json(json!({
                    id: {
                        "status": {"status_str": "success"},
                        "outputs": {"asr": {"transcriptions": [{"text": "Comfy transcript", "language": "en", "duration": 1.2}]}}
                    }
                }));
            }
            if prompt_json.get("synth").is_some() {
                return Json(json!({
                    id: {
                        "status": {"status_str": "success"},
                        "outputs": {"save": {"audio": [{"filename": "out.wav", "subfolder": "", "type": "output"}]}}
                    }
                }));
            }
            if prompt_json.get("create_video").is_some() {
                return Json(json!({
                    id: {
                        "status": {"status_str": "success"},
                        "outputs": {"save": {"gifs": [{"filename": "out.mp4", "subfolder": "", "type": "output"}]}}
                    }
                }));
            }
            Json(json!({
                id: {
                    "status": {"status_str": "success"},
                    "outputs": {"save": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}
                }
            }))
        }))
        .route("/view", get(|Query(q): Query<std::collections::HashMap<String, String>>| async move {
            let name = q.get("filename").map(String::as_str).unwrap_or("");
            if name.ends_with(".wav") {
                (StatusCode::OK, pcm16_to_wav(&[10u8; 32], 24_000, 1))
            } else if name.ends_with(".mp4") {
                (StatusCode::OK, b"\x00\x00\x00\x18ftypmp42".to_vec())
            } else {
                (StatusCode::OK, b"\x89PNG\r\n\x1a\nmockpng".to_vec())
            }
        }))
        .with_state(Arc::clone(&comfy_state));

    let comfy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let comfy_addr = comfy_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(comfy_listener, comfy_app).await.unwrap();
    });

    // Spin up a separate mock HTTP TTS/STT fast-path server as well
    let audio_app = Router::new()
        .route(
            "/v1/audio/speech",
            post(|| async { (StatusCode::OK, b"FAST_TTS_WAV".to_vec()) }),
        )
        .route(
            "/v1/audio/transcriptions",
            post(|| async { Json(json!({"text": "Fast STT transcript", "language": "en"})) }),
        );
    let audio_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let audio_addr = audio_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(audio_listener, audio_app).await.unwrap();
    });

    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();

    // 1) ComfyUI path (no tts_url/stt_url configured) + policy-disabled model
    let mut cfg = MediaConfig::new(
        format!("http://{comfy_addr}"),
        tmp.path().join("comfy_mode"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.poll_interval = Duration::from_millis(10);
    cfg.disabled_models.insert("minimax-h3-video".to_owned());
    let service = MediaService::new(cfg, None, None).unwrap();
    let router = build_router(Arc::clone(&service), Some("tok"), false, "0.0.0.0").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });

    // Voices catalog
    let (st, _, body) = raw_http(addr, "GET", "/v1/audio/voices", Some("tok"), None).await;
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&body).contains("zonos3-mini"));

    // FLUX.3 Klein image generation
    let img_req = serde_json::to_vec(&json!({
        "model": "flux-3-image-klein",
        "prompt": "clean minimal desk",
        "size": "1024x1024"
    }))
    .unwrap();
    let (st, _, b) = raw_http(
        addr,
        "POST",
        "/v1/images/generations",
        Some("tok"),
        Some(&img_req),
    )
    .await;
    assert_eq!(st, 200);
    assert!(serde_json::from_slice::<Value>(&b).unwrap()["data"][0]["b64_json"].is_string());

    // Image edit via multipart (/v1/images/edits)
    let boundary = "dububoundary123";
    let mut mp = Vec::new();
    mp.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nmoss-image-sft\r\n").as_bytes());
    mp.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nWarm sunset light\r\n").as_bytes());
    mp.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"src.png\"\r\nContent-Type: image/png\r\n\r\nPNGDATA\r\n--{boundary}--\r\n").as_bytes());
    let (st, _, _) = raw_http_multipart(addr, "/v1/images/edits", "tok", boundary, &mp).await;
    assert_eq!(st, 200);

    // LTX-2.5 video generation (async job via /v1/videos/generations)
    let vid_req = serde_json::to_vec(&json!({
        "model": "ltx-2.5-distilled",
        "prompt": "Ocean waves with gull calls",
        "size": "768x512",
        "frames": 25
    }))
    .unwrap();
    let (st, _, _) = raw_http(
        addr,
        "POST",
        "/v1/videos/generations",
        Some("tok"),
        Some(&vid_req),
    )
    .await;
    assert_eq!(st, 202);

    // Policy-disabled minimax-h3-video returns 403
    let dis_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-video",
        "prompt": "city timelapse"
    }))
    .unwrap();
    let (st, _, b) = raw_http(
        addr,
        "POST",
        "/v1/videos/generations",
        Some("tok"),
        Some(&dis_req),
    )
    .await;
    assert_eq!(st, 403);
    assert!(String::from_utf8_lossy(&b).contains("model_disabled_by_policy"));

    // TTS via ComfyUI (/v1/audio/speech)
    let tts_req = serde_json::to_vec(&json!({
        "model": "zonos3-mini",
        "input": "Hello from Zonos 3 Mini.",
        "voice": "alloy",
        "response_format": "wav"
    }))
    .unwrap();
    let (st, hdrs, wav_out) = raw_http(
        addr,
        "POST",
        "/v1/audio/speech",
        Some("tok"),
        Some(&tts_req),
    )
    .await;
    assert_eq!(st, 200);
    assert!(hdrs.to_ascii_lowercase().contains("audio/wav"));
    assert_eq!(parse_wav_header(&wav_out), Some((24_000, 1, 16)));

    // STT via ComfyUI (/v1/audio/transcriptions + /v1/audio/translations, multipart + SRT)
    let wav_in = pcm16_to_wav(&[1u8; 64], 16_000, 1);
    let mut mp_stt = Vec::new();
    mp_stt.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\ncohere-transcribe-2.0\r\n").as_bytes());
    mp_stt.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nsrt\r\n").as_bytes());
    mp_stt.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n").as_bytes());
    mp_stt.extend_from_slice(&wav_in);
    mp_stt.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    let (st, _, srt_out) =
        raw_http_multipart(addr, "/v1/audio/transcriptions", "tok", boundary, &mp_stt).await;
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&srt_out).contains("Comfy transcript"));

    service.shutdown();

    // 2) Fast-path HTTP sidecar mode (tts_url + stt_url configured)
    let mut fast_cfg = MediaConfig::new(
        format!("http://{comfy_addr}"),
        tmp.path().join("fast_mode"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    fast_cfg.tts_url = Some(format!("http://{audio_addr}"));
    fast_cfg.stt_url = Some(format!("http://{audio_addr}"));
    let fast_svc = MediaService::new(fast_cfg, None, None).unwrap();
    let fast_router = build_router(Arc::clone(&fast_svc), Some("tok"), false, "0.0.0.0").unwrap();
    let fast_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let fast_addr = fast_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(fast_listener, fast_router).await.unwrap();
    });

    let (st, _, fast_wav) = raw_http(
        fast_addr,
        "POST",
        "/v1/audio/speech",
        Some("tok"),
        Some(&tts_req),
    )
    .await;
    assert_eq!(st, 200);
    assert_eq!(&fast_wav, b"FAST_TTS_WAV");

    let (st, _, fast_stt) = raw_http_multipart(
        fast_addr,
        "/v1/audio/transcriptions",
        "tok",
        boundary,
        &mp_stt,
    )
    .await;
    assert_eq!(st, 200);
    assert!(String::from_utf8_lossy(&fast_stt).contains("Fast STT transcript"));

    fast_svc.shutdown();
}

#[tokio::test]
async fn minimax_h3_multi_ref_and_fl2va_turntable() {
    let workflows = catalog_media_dir().join("workflows");

    // 0, 1, and 3 reference graphs
    let g0 = build_minimax_h3_multi_ref_workflow(
        &workflows,
        "neutral clay bust",
        1024,
        1024,
        7,
        6,
        &[],
        "dubu/h3/edit0",
    )
    .unwrap();
    assert!(g0.get("ref_1").is_none());
    assert_eq!(g0["conditioning"]["inputs"]["width"], json!(1024));
    assert_eq!(g0["sampler"]["inputs"]["steps"], json!(6));

    let g1 = build_minimax_h3_multi_ref_workflow(
        &workflows,
        "Convert <Picture 1> to matte gray clay",
        768,
        768,
        11,
        8,
        &["concept.png".to_owned()],
        "dubu/h3/edit1",
    )
    .unwrap();
    assert_eq!(g1["ref_1"]["inputs"]["image"], json!("concept.png"));
    assert_eq!(
        g1["conditioning"]["inputs"]["images.image_1"],
        json!(["ref_1", 0])
    );

    let g3 = build_minimax_h3_multi_ref_workflow(
        &workflows,
        "Fuse <Picture 1> <Picture 2> <Picture 3>",
        1024,
        768,
        13,
        6,
        &["a.png".into(), "b.png".into(), "c.png".into()],
        "dubu/h3/edit3",
    )
    .unwrap();
    for slot in 1..=3 {
        assert_eq!(
            g3["conditioning"]["inputs"][format!("images.image_{slot}")],
            json!([format!("ref_{slot}"), 0])
        );
    }

    // Reject >16 references and non-multiple-of-32 resolutions
    let too_many: Vec<String> = (0..17).map(|i| format!("r{i}.png")).collect();
    assert!(
        build_minimax_h3_multi_ref_workflow(
            &workflows,
            "too many",
            1024,
            1024,
            1,
            6,
            &too_many,
            "dubu/h3/fail"
        )
        .is_err()
    );
    assert!(
        build_minimax_h3_multi_ref_workflow(
            &workflows,
            "bad dim",
            1000,
            1024,
            1,
            6,
            &[],
            "dubu/h3/fail"
        )
        .is_err()
    );

    // End-to-end HTTP tests against mock ComfyUI
    let (comfy_url, comfy_state) = spawn_mock_comfy().await;
    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        comfy_url,
        tmp.path().join("state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.poll_interval = Duration::from_millis(10);
    let service = MediaService::new(cfg, None, None).unwrap();
    let router = build_router(Arc::clone(&service), Some("tok"), false, "0.0.0.0").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, router).await.unwrap();
    });

    let fake_png = BASE64.encode(b"\x89PNG\r\n\x1a\nstub");

    // POST /v1/images/generations with multi-ref and omitted kind defaults to edit
    let gen_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-image",
        "prompt": "Depth map of <Picture 1> using clay <Picture 2>",
        "size": "768x768",
        "references_b64": [fake_png, fake_png],
        "reference_filenames": ["concept.png", "clay.png"],
        "steps": 6,
        "seed": 99
    }))
    .unwrap();
    let (st, _, body) = raw_http(
        addr,
        "POST",
        "/v1/images/generations",
        Some("tok"),
        Some(&gen_req),
    )
    .await;
    assert_eq!(st, 200, "body={}", String::from_utf8_lossy(&body));

    // POST /v1/images/edits with minimax-h3-image
    let edit_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-image",
        "prompt": "Normal map of <Picture 1>",
        "size": "1024x1024",
        "references_b64": [fake_png]
    }))
    .unwrap();
    let (st, _, body) = raw_http(
        addr,
        "POST",
        "/v1/images/edits",
        Some("tok"),
        Some(&edit_req),
    )
    .await;
    assert_eq!(st, 200, "body={}", String::from_utf8_lossy(&body));

    // Verify submitted H3 multi-ref workflow graph
    {
        let st = comfy_state.lock().unwrap();
        assert_eq!(st.prompts.len(), 2);
        let first_graph = &st.prompts[0].1;
        assert!(first_graph.get("ref_1").is_some());
        assert!(first_graph.get("ref_2").is_some());
        assert_eq!(
            first_graph["conditioning"]["inputs"]["images.image_2"],
            json!(["ref_2", 0])
        );
    }

    // POST /v1/videos/generations with square 768x768 FL2VA closed-loop turntable
    let vid_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-video",
        "prompt": "Smooth 360 degree clockwise turntable orbit",
        "size": "768x768",
        "frames": 25,
        "fps": 24,
        "steps": 4,
        "cfg": 1.0,
        "generate_audio": false,
        "loras": [{"name": "fl2v-turbo-4step"}],
        "first_frame_b64": fake_png,
        "last_frame_b64": fake_png
    }))
    .unwrap();
    let (st, _, body) = raw_http(
        addr,
        "POST",
        "/v1/videos/generations",
        Some("tok"),
        Some(&vid_req),
    )
    .await;
    assert_eq!(st, 202, "body={}", String::from_utf8_lossy(&body));
    let job_id = serde_json::from_slice::<Value>(&body).unwrap()["job_id"]
        .as_str()
        .unwrap()
        .to_owned();

    // Wait for background worker to submit the FL2VA prompt to mock ComfyUI
    let mut found_fl2va = false;
    for _ in 0..100 {
        if let Some((_, graph)) = comfy_state
            .lock()
            .unwrap()
            .prompts
            .iter()
            .find(|(_, g)| g.get("fl2va").is_some())
        {
            assert!(graph.get("first_frame").is_some());
            assert!(graph.get("last_frame").is_some());
            assert_eq!(graph["fl2va"]["class_type"], json!("MiniMaxH3ImageToVideo"));
            assert_eq!(
                graph["fl2va"]["inputs"]["first_image"],
                json!(["first_frame", 0])
            );
            assert_eq!(
                graph["fl2va"]["inputs"]["last_image"],
                json!(["last_frame", 0])
            );
            assert_eq!(graph["latent"]["inputs"]["width"], json!(768));
            assert_eq!(graph["latent"]["inputs"]["height"], json!(768));
            assert!(graph.get("decode_audio").is_none());
            assert!(graph.get("lora").is_some());
            found_fl2va = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        found_fl2va,
        "expected FL2VA workflow submission for job {job_id}"
    );

    service.shutdown();
}

#[test]
fn multimodal_5models_workflows_and_validation() {
    let workflows = catalog_media_dir().join("workflows");
    let catalog = dubu_server::media::voices_catalog();
    assert!(catalog["tts_models"].get("drama-3").is_some());
    assert!(catalog["tts_models"].get("llada3-live").is_some());
    assert!(catalog["stt_models"].get("tinyasr-en-ru-uk").is_some());
    assert!(catalog["music_models"].get("groova-music").is_some());

    let tts_drama = dubu_server::media::build_tts_workflow(
        &workflows,
        "drama-3",
        "<|speaker:0|> [sighs] Hello!",
        "speaker:0",
        "en",
        1.0,
        None,
        42,
        None,
        "dubu/tts/drama3_test",
    )
    .unwrap();
    assert_eq!(
        tts_drama["synth"]["class_type"],
        json!("DubuDrama3Synthesize")
    );

    let tts_llada = dubu_server::media::build_tts_workflow(
        &workflows,
        "llada3-live",
        "你好",
        "llada_female",
        "zh",
        1.0,
        None,
        43,
        None,
        "dubu/tts/llada_test",
    )
    .unwrap();
    assert_eq!(
        tts_llada["synth"]["class_type"],
        json!("DubuLLaDA3LiveSynthesize")
    );

    let stt_tiny = dubu_server::media::build_stt_workflow(
        &workflows,
        "tinyasr-en-ru-uk",
        "sample.wav",
        "en",
        "transcribe",
        "clean",
        true,
        "",
    )
    .unwrap();
    assert_eq!(
        stt_tiny["asr"]["class_type"],
        json!("DubuTinyASRTranscribe")
    );

    let music = dubu_server::media::build_groova_music_workflow(
        &workflows,
        "acoustic folk ballad",
        "[verse]\nHello world",
        true,
        42,
        16,
        2.0,
        "dubu/music/test",
    )
    .unwrap();
    assert_eq!(music["synth"]["inputs"]["cot"], json!(true));

    let dl2 = dubu_server::media::build_dreamlite2_workflow(
        &workflows,
        "dreamlite2-mobile",
        "a corgi astronaut",
        "",
        1024,
        1024,
        42,
        4,
        1.0,
        1.0,
        Some("ref.png"),
        "dubu/dl2/test",
    )
    .unwrap();
    assert_eq!(dl2["sampler"]["inputs"]["steps"], json!(4));
    assert_eq!(
        dl2["sampler"]["inputs"]["latent_image"],
        json!(["ref_encode", 0])
    );
}

struct MockHybridBackend {
    id: &'static str,
    image_models: &'static [&'static str],
    video_models: &'static [&'static str],
    tts_models: &'static [&'static str],
    stt_models: &'static [&'static str],
    music_models: &'static [&'static str],
    three_d_models: &'static [&'static str],
    calls: Arc<Mutex<Vec<String>>>,
}

impl dubu_server::media::MediaBackend for MockHybridBackend {
    fn id(&self) -> &str {
        self.id
    }

    fn kind(&self) -> &'static str {
        "native"
    }

    fn supported_modalities(&self) -> &[dubu_server::media::MediaModality] {
        use dubu_server::media::MediaModality::*;
        &[Image, Video, Tts, Stt, Music, ThreeD]
    }

    fn supported_models(&self) -> Vec<String> {
        self.image_models
            .iter()
            .chain(self.video_models)
            .chain(self.tts_models)
            .chain(self.stt_models)
            .chain(self.music_models)
            .chain(self.three_d_models)
            .map(|s| (*s).to_owned())
            .collect()
    }

    fn supports(&self, modality: dubu_server::media::MediaModality, model_id: &str) -> bool {
        use dubu_server::media::MediaModality::*;
        match modality {
            Image => self.image_models.contains(&model_id),
            Video => self.video_models.contains(&model_id),
            Tts => self.tts_models.contains(&model_id),
            Stt => self.stt_models.contains(&model_id),
            Music => self.music_models.contains(&model_id),
            ThreeD => self.three_d_models.contains(&model_id),
        }
    }

    fn generate_image<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> dubu_server::media::MediaFuture<'a, dubu_server::media::MediaArtifact> {
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.lock().unwrap().push(format!("image:{model}"));
            Ok(dubu_server::media::MediaArtifact::new(
                b"\x89PNG\r\n\x1a\nnative-img".to_vec(),
                "native.png",
                "image/png",
                json!({"engine": "native"}),
            ))
        })
    }

    fn generate_video<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> dubu_server::media::MediaFuture<'a, dubu_server::media::MediaArtifact> {
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.lock().unwrap().push(format!("video:{model}"));
            Ok(dubu_server::media::MediaArtifact::new(
                b"ftypmp4-native-video".to_vec(),
                "native.mp4",
                "video/mp4",
                json!({"engine": "native"}),
            ))
        })
    }

    fn synthesize_speech<'a>(
        &'a self,
        req: &'a dubu_server::media::TtsRequest,
    ) -> dubu_server::media::MediaFuture<'a, dubu_server::media::MediaArtifact> {
        let calls = Arc::clone(&self.calls);
        let model = req.model.clone();
        Box::pin(async move {
            calls.lock().unwrap().push(format!("tts:{model}"));
            Ok(dubu_server::media::MediaArtifact::new(
                pcm16_to_wav(&[0, 0, 100, 0], 16000, 1),
                "speech.wav",
                "audio/wav",
                json!({}),
            ))
        })
    }

    fn transcribe_audio<'a>(
        &'a self,
        req: &'a dubu_server::media::SttRequest,
    ) -> dubu_server::media::MediaFuture<'a, TranscriptResult> {
        let calls = Arc::clone(&self.calls);
        let model = req.model.clone();
        Box::pin(async move {
            calls.lock().unwrap().push(format!("stt:{model}"));
            Ok(TranscriptResult {
                text: "hello native world".to_owned(),
                language: Some("en".to_owned()),
                duration: Some(0.5),
                segments: Vec::new(),
                words: Vec::new(),
            })
        })
    }

    fn synthesize_music<'a>(
        &'a self,
        req: &'a dubu_server::media::MusicRequest,
    ) -> dubu_server::media::MediaFuture<'a, dubu_server::media::MediaArtifact> {
        let calls = Arc::clone(&self.calls);
        let model = req.model.clone();
        Box::pin(async move {
            calls.lock().unwrap().push(format!("music:{model}"));
            Ok(dubu_server::media::MediaArtifact::new(
                pcm16_to_wav(&[1, 0, 2, 0], 24000, 1),
                "track.wav",
                "audio/wav",
                json!({}),
            ))
        })
    }

    fn generate_3d<'a>(
        &'a self,
        model: &'a str,
        _payload: &'a Value,
    ) -> dubu_server::media::MediaFuture<'a, dubu_server::media::MediaArtifact> {
        let calls = Arc::clone(&self.calls);
        Box::pin(async move {
            calls.lock().unwrap().push(format!("3d:{model}"));
            Ok(dubu_server::media::MediaArtifact::new(
                b"glTF-binary-mock".to_vec(),
                "mesh.glb",
                "model/gltf-binary",
                json!({"triangles": 14400}),
            ))
        })
    }
}

async fn spawn_media_router(svc: Arc<MediaService>) -> std::net::SocketAddr {
    let app = build_router(svc, None, true, "127.0.0.1").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    addr
}

#[tokio::test]
async fn native_only_backend_serves_image_video_audio_music_and_3d_without_comfyui() {
    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::native_only(
        tmp.path().join("state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.poll_interval = Duration::from_millis(20);
    let svc = MediaService::new(cfg, None, None).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    svc.register_backend(Arc::new(MockHybridBackend {
        id: "mock-native",
        image_models: &["dreamlite2-mobile", "flux-3-image-klein"],
        video_models: &["minimax-h3-video"],
        tts_models: &["drama-3"],
        stt_models: &["tinyasr"],
        music_models: &["groova-music"],
        three_d_models: &["minimax-h3-3d"],
        calls: Arc::clone(&calls),
    }));
    let addr = spawn_media_router(Arc::clone(&svc)).await;

    let (st, _hdr, body) = raw_http(addr, "GET", "/healthz", None, None).await;
    assert_eq!(st, 200);
    let health: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(health["status"], json!("ok"));
    assert_eq!(health["backend_mode"], json!("native"));
    assert_eq!(health["comfy_reachable"], json!(false));

    let (st, _hdr, body) = raw_http(addr, "GET", "/v1/media/health", None, None).await;
    assert_eq!(st, 200);
    let mhealth: Value = serde_json::from_slice(&body).unwrap();
    assert!(
        mhealth["backends"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["id"] == "mock-native" && b["ready"] == true)
    );

    // Image generation
    let img_req = serde_json::to_vec(&json!({
        "model": "dreamlite2-mobile",
        "prompt": "minimal ceramic vase",
        "seed": 7,
    }))
    .unwrap();
    let (st, _hdr, body) =
        raw_http(addr, "POST", "/v1/images/generations", None, Some(&img_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let img_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(img_json["data"][0]["backend"], json!("mock-native"));

    // Image edit
    let edit_req = serde_json::to_vec(&json!({
        "model": "flux-3-image-klein",
        "prompt": "add soft rim light",
        "reference_b64": BASE64.encode(b"\x89PNG\r\n\x1a\nref"),
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(addr, "POST", "/v1/images/edits", None, Some(&edit_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));

    // TTS
    let tts_req = serde_json::to_vec(&json!({
        "model": "drama-3",
        "input": "hello from native tts",
        "response_format": "wav",
    }))
    .unwrap();
    let (st, hdr, body) = raw_http(addr, "POST", "/v1/audio/speech", None, Some(&tts_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    assert!(hdr.to_ascii_lowercase().contains("audio/wav"));
    assert!(body.starts_with(b"RIFF"));

    // STT
    let stt_req = serde_json::to_vec(&json!({
        "model": "tinyasr",
        "audio_b64": BASE64.encode(pcm16_to_wav(&[0, 0, 10, 0], 16000, 1)),
        "filename": "clip.wav",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(
        addr,
        "POST",
        "/v1/audio/transcriptions",
        None,
        Some(&stt_req),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let stt_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(stt_json["text"], json!("hello native world"));

    // Music
    let music_req = serde_json::to_vec(&json!({
        "model": "groova-music",
        "prompt": "ambient piano loop",
        "response_format": "wav",
    }))
    .unwrap();
    let (st, hdr, body) = raw_http(addr, "POST", "/v1/audio/music", None, Some(&music_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    assert!(hdr.to_ascii_lowercase().contains("audio/wav"));
    assert!(body.starts_with(b"RIFF"));

    // 3D generation
    let d3_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-3d",
        "prompt": "wooden chair",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(addr, "POST", "/v1/3d/generations", None, Some(&d3_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let d3_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(d3_json["data"][0]["filename"], json!("mesh.glb"));
    assert_eq!(d3_json["data"][0]["metadata"]["triangles"], json!(14400));

    // Async video job
    let vid_req = serde_json::to_vec(&json!({
        "model": "minimax-h3-video",
        "prompt": "orbit shot",
        "size": "1280x720",
    }))
    .unwrap();
    let (st, _hdr, body) =
        raw_http(addr, "POST", "/v1/videos/generations", None, Some(&vid_req)).await;
    assert_eq!(st, 202, "{}", String::from_utf8_lossy(&body));
    let job_json: Value = serde_json::from_slice(&body).unwrap();
    let job_id = job_json["job_id"].as_str().unwrap().to_owned();
    let mut done = false;
    let mut last_job = Value::Null;
    for _ in 0..50 {
        let (_st, _hdr, body) =
            raw_http(addr, "GET", &format!("/v1/media/jobs/{job_id}"), None, None).await;
        let j: Value = serde_json::from_slice(&body).unwrap();
        if j["status"] == "SUCCEEDED" {
            done = true;
            break;
        }
        if j["status"] == "FAILED" {
            last_job = j;
            break;
        }
        last_job = j;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(done, "native async video job did not complete: {last_job}");
    let (st, hdr, body) = raw_http(
        addr,
        "GET",
        &format!("/v1/media/jobs/{job_id}/artifact"),
        None,
        None,
    )
    .await;
    assert_eq!(st, 200);
    assert!(hdr.to_ascii_lowercase().contains("video/mp4"));
    assert_eq!(body, b"ftypmp4-native-video");

    let recorded = calls.lock().unwrap().clone();
    assert!(recorded.contains(&"image:dreamlite2-mobile".to_owned()));
    assert!(recorded.contains(&"image:flux-3-image-klein".to_owned()));
    assert!(recorded.contains(&"tts:drama-3".to_owned()));
    assert!(recorded.contains(&"stt:tinyasr".to_owned()));
    assert!(recorded.contains(&"music:groova-music".to_owned()));
    assert!(recorded.contains(&"3d:minimax-h3-3d".to_owned()));
    assert!(recorded.contains(&"video:minimax-h3-video".to_owned()));
    svc.shutdown();
}

#[tokio::test]
async fn hybrid_auto_mode_routes_native_and_falls_back_to_comfyui() {
    let (comfy_url, comfy_state) = spawn_mock_comfy().await;
    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();
    let mut cfg = MediaConfig::new(
        comfy_url,
        tmp.path().join("state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.poll_interval = Duration::from_millis(20);
    let svc = MediaService::new(cfg, None, None).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    svc.register_backend(Arc::new(MockHybridBackend {
        id: "mock-native",
        image_models: &["dreamlite2-mobile"],
        video_models: &[],
        tts_models: &[],
        stt_models: &[],
        music_models: &[],
        three_d_models: &[],
        calls: Arc::clone(&calls),
    }));
    let addr = spawn_media_router(Arc::clone(&svc)).await;

    // Handled natively — zero ComfyUI prompts.
    let native_req = serde_json::to_vec(&json!({
        "model": "dreamlite2-mobile",
        "prompt": "paper lantern",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(
        addr,
        "POST",
        "/v1/images/generations",
        None,
        Some(&native_req),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let j: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(j["data"][0]["backend"], json!("mock-native"));
    assert_eq!(comfy_state.lock().unwrap().prompts.len(), 0);

    // Unhandled natively — falls back to ComfyUI.
    let comfy_req = serde_json::to_vec(&json!({
        "model": "krea-2-turbo-bf16",
        "prompt": "mountain dawn",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(
        addr,
        "POST",
        "/v1/images/generations",
        None,
        Some(&comfy_req),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    assert_eq!(comfy_state.lock().unwrap().prompts.len(), 1);
    assert_eq!(calls.lock().unwrap().len(), 1);
    svc.shutdown();
}

#[tokio::test]
async fn comfyui_mode_bypasses_native_and_native_mode_errors_without_backend() {
    let (comfy_url, comfy_state) = spawn_mock_comfy().await;
    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();

    // ComfyUI mode ignores registered native backends.
    let mut cfg = MediaConfig::new(
        comfy_url,
        tmp.path().join("comfy-state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    cfg.backend_mode = dubu_server::media::MediaBackendMode::ComfyUi;
    cfg.poll_interval = Duration::from_millis(20);
    let svc = MediaService::new(cfg, None, None).unwrap();
    let calls = Arc::new(Mutex::new(Vec::new()));
    svc.register_backend(Arc::new(MockHybridBackend {
        id: "mock-native",
        image_models: &["dreamlite2-mobile"],
        video_models: &[],
        tts_models: &[],
        stt_models: &[],
        music_models: &[],
        three_d_models: &[],
        calls: Arc::clone(&calls),
    }));
    let addr = spawn_media_router(Arc::clone(&svc)).await;
    let req = serde_json::to_vec(&json!({
        "model": "dreamlite2-mobile",
        "prompt": "glass teapot",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(addr, "POST", "/v1/images/generations", None, Some(&req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    assert_eq!(calls.lock().unwrap().len(), 0);
    assert_eq!(comfy_state.lock().unwrap().prompts.len(), 1);
    svc.shutdown();

    // Native mode returns 503 native_backend_unavailable when no ready backend matches.
    let native_cfg = MediaConfig::native_only(
        tmp.path().join("native-state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    let native_svc = MediaService::new(native_cfg, None, None).unwrap();
    let native_addr = spawn_media_router(Arc::clone(&native_svc)).await;
    let (st, _hdr, body) = raw_http(native_addr, "GET", "/healthz", None, None).await;
    assert_eq!(st, 503);
    let (st, _hdr, body_gen) = raw_http(
        native_addr,
        "POST",
        "/v1/images/generations",
        None,
        Some(&req),
    )
    .await;
    assert_eq!(st, 503, "{}", String::from_utf8_lossy(&body));
    let err: Value = serde_json::from_slice(&body_gen).unwrap();
    assert_eq!(err["error"]["code"], json!("native_backend_unavailable"));
    native_svc.shutdown();
}

#[cfg(all(
    feature = "model-tinyasr",
    feature = "model-groova-music",
    feature = "model-drama3",
    feature = "model-dreamlite2"
))]
#[tokio::test]
async fn real_native_dubu_models_engines_serve_over_http_without_comfyui() {
    use dubu_models::models::audio::drama3::{
        Drama3AudioDecoderMtp, Drama3CodecConfig, Drama3CodecDecoder, Drama3Config,
        Drama3TextBackbone,
    };
    use dubu_models::models::audio::groova_music::{
        GroovaFlowHead, GroovaMusicConfig, GroovaMusicProducer, MsvaeBigVganConfig,
        MsvaeBigVganDecoder,
    };
    use dubu_models::models::audio::tinyasr::{
        TinyAsrArch, TinyAsrConfig, TinyAsrDecoder, TinyAsrEncoder,
    };
    use dubu_models::models::diffusion::dreamlite2::{
        DreamLite2Config, DreamLite2HostModel, Taef2Config, Taef2HostModel,
    };
    use dubu_server::media::{
        Drama3NativeBackend, DreamLite2NativeBackend, GroovaMusicNativeBackend,
        TinyAsrNativeBackend,
    };

    let tmp = tempfile::tempdir().unwrap();
    let media_dir = catalog_media_dir();
    let cfg = MediaConfig::native_only(
        tmp.path().join("state"),
        media_dir.join("models.json"),
        media_dir.join("workflows"),
    );
    let svc = MediaService::new(cfg, None, None).unwrap();

    let asr_cfg = TinyAsrConfig::tiny_for_test(TinyAsrArch::Zipformer2);
    svc.register_backend(Arc::new(TinyAsrNativeBackend::new(
        Arc::new(TinyAsrEncoder::new_synthetic(asr_cfg.clone(), 1)),
        Arc::new(TinyAsrDecoder::new_synthetic(asr_cfg, 2)),
        Arc::new(vec!["<blk>".into(), "hello".into(), "dubu".into()]),
    )));

    let groova_cfg = GroovaMusicConfig::tiny_for_test();
    svc.register_backend(Arc::new(GroovaMusicNativeBackend::new(
        Arc::new(GroovaMusicProducer::new_synthetic(groova_cfg.clone(), 11)),
        Arc::new(GroovaFlowHead::new_synthetic(groova_cfg, 22)),
        Arc::new(MsvaeBigVganDecoder::new_synthetic(
            MsvaeBigVganConfig::tiny_for_test(),
            33,
        )),
        48_000,
        4,
    )));

    let drama_cfg = Drama3Config::tiny_for_test();
    svc.register_backend(Arc::new(Drama3NativeBackend::new(
        Arc::new(Drama3TextBackbone::new_synthetic(drama_cfg.clone(), 55)),
        Arc::new(Drama3AudioDecoderMtp::new_synthetic(drama_cfg, 66)),
        Arc::new(Drama3CodecDecoder::new_synthetic(
            Drama3CodecConfig::tiny_for_test(),
            77,
        )),
        44_100,
        3,
    )));

    svc.register_backend(Arc::new(DreamLite2NativeBackend::new(
        Arc::new(DreamLite2HostModel::new_synthetic(
            DreamLite2Config::tiny_for_test(),
            42,
        )),
        Arc::new(Taef2HostModel::new_synthetic(
            Taef2Config::tiny_for_test(),
            7,
        )),
        4,
        4,
    )));

    let addr = spawn_media_router(Arc::clone(&svc)).await;

    // TinyASR STT
    let wav_in = pcm16_to_wav(&vec![0u8; 3200], 16_000, 1);
    let stt_req = serde_json::to_vec(&json!({
        "model": "tinyasr",
        "audio_b64": BASE64.encode(&wav_in),
        "filename": "tone.wav",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(
        addr,
        "POST",
        "/v1/audio/transcriptions",
        None,
        Some(&stt_req),
    )
    .await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let stt_json: Value = serde_json::from_slice(&body).unwrap();
    assert!(stt_json.get("text").and_then(Value::as_str).is_some());

    // Groova-Music
    let music_req = serde_json::to_vec(&json!({
        "model": "groova-music",
        "prompt": "calm synth pad",
        "steps": 2,
        "response_format": "wav",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(addr, "POST", "/v1/audio/music", None, Some(&music_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let (sr, ch, _bps) = parse_wav_header(&body).unwrap();
    assert_eq!(sr, 48_000);
    assert_eq!(ch, 2);

    // Drama-3 TTS
    let tts_req = serde_json::to_vec(&json!({
        "model": "drama-3",
        "input": "<|speaker:0|> hello native speech",
        "response_format": "wav",
    }))
    .unwrap();
    let (st, _hdr, body) = raw_http(addr, "POST", "/v1/audio/speech", None, Some(&tts_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let (sr, ch, _bps) = parse_wav_header(&body).unwrap();
    assert_eq!(sr, 44_100);
    assert_eq!(ch, 1);

    // DreamLite2 Image
    let img_req = serde_json::to_vec(&json!({
        "model": "dreamlite2-mobile",
        "prompt": "minimal ceramic lamp",
        "steps": 2,
        "seed": 9,
    }))
    .unwrap();
    let (st, _hdr, body) =
        raw_http(addr, "POST", "/v1/images/generations", None, Some(&img_req)).await;
    assert_eq!(st, 200, "{}", String::from_utf8_lossy(&body));
    let img_json: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(img_json["data"][0]["backend"], json!("native-dreamlite2"));
    let png = BASE64
        .decode(img_json["data"][0]["b64_json"].as_str().unwrap())
        .unwrap();
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert!(png.windows(4).any(|w| w == b"IHDR"));
    assert!(png.windows(4).any(|w| w == b"IEND"));
    svc.shutdown();
}
