use super::*;

#[tokio::test]
async fn responses_and_realtime_websocket_work_end_to_end() {
    use axum::routing::post as axum_post;
    use base64::Engine as _;
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::connect_async;
    use tokio_tungstenite::tungstenite::Message as WsMsg;

    // Mock audio HTTP upstream for /v1/realtime STT + TTS bridge tests
    let audio_app = axum::Router::new()
        .route(
            "/v1/audio/speech",
            axum_post(|| async {
                let mut wav = vec![0u8; 48];
                wav[0..4].copy_from_slice(b"RIFF");
                wav[8..12].copy_from_slice(b"WAVE");
                (axum::http::StatusCode::OK, wav)
            }),
        )
        .route(
            "/v1/audio/transcriptions",
            axum_post(|| async { axum::Json(serde_json::json!({ "text": "hello live model" })) }),
        );
    let audio_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let audio_addr = audio_listener.local_addr().unwrap();
    let audio_srv = tokio::spawn(async move {
        axum::serve(audio_listener, audio_app).await.unwrap();
    });

    let gguf_path = std::env::temp_dir().join("dubu_server_live_test_model.gguf");
    write_tiny_qwen3_gguf(&gguf_path);

    let dev = Device::init(BackendPreference::Auto).unwrap();
    let state = Arc::new(
        ServerState::new(
            dev,
            vec![CatalogModel {
                id: "live-qwen4".into(),
                path: gguf_path,
                max_context_len: 256,
                kv_dtype: KvDType::Q8,
                repack_soa: true,
                max_batch: None,
                ssd_offload: SsdOffloadConfig::default(),
                role: ModelRole::Live,
                npu_offload: NpuOffloadConfig::default(),
            }],
        )
        .with_defaults(ServerDefaults {
            live_model: Some("live-qwen4".into()),
            tts_url: Some(format!("http://{audio_addr}")),
            stt_url: Some(format!("http://{audio_addr}")),
            ..ServerDefaults::default()
        }),
    );

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let router = build_router(state.clone());
    let srv = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<std::net::SocketAddr>(),
        )
        .await
        .unwrap();
    });

    let load_resp = http_req(
        addr,
        "POST",
        "/admin/v1/models/live-qwen4/load",
        Some(r#"{}"#),
    )
    .await;
    assert!(
        load_resp.contains("\"success\":true"),
        "load_resp={load_resp}"
    );

    // 1) POST /v1/responses sync + previous_response_id
    let resp_raw = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(r#"{"input":"t2","max_output_tokens":4,"temperature":0.0}"#),
    )
    .await;
    assert!(resp_raw.contains("200 OK"), "resp_raw={resp_raw}");
    let resp_body = resp_raw.split("\r\n\r\n").nth(1).unwrap();
    let resp_json: serde_json::Value = serde_json::from_str(resp_body).unwrap();
    assert_eq!(resp_json["object"], "response");
    assert!(
        matches!(
            resp_json["status"].as_str(),
            Some("completed" | "incomplete")
        ),
        "resp_json={resp_json}"
    );
    let resp_id = resp_json["id"].as_str().unwrap().to_owned();

    let followup_raw = http_req(
        addr,
        "POST",
        "/v1/responses",
        Some(&format!(
            r#"{{"previous_response_id":"{resp_id}","input":"follow up","max_output_tokens":3,"stream":true}}"#
        )),
    )
    .await;
    assert!(
        followup_raw.contains("response.created")
            && followup_raw.contains("response.output_text.delta")
            && followup_raw.contains("response.completed"),
        "followup_raw={followup_raw}"
    );

    // 2) GET /v1/realtime WebSocket bidirectional session + audio bridge + barge-in
    let (mut ws, _) = connect_async(format!("ws://{addr}/v1/realtime"))
        .await
        .expect("realtime ws connect");

    let first_msg = ws.next().await.unwrap().unwrap();
    let created: serde_json::Value = serde_json::from_str(first_msg.to_text().unwrap()).unwrap();
    assert_eq!(created["type"], "session.created");

    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": "Be concise."
            }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let upd_msg = ws.next().await.unwrap().unwrap();
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(upd_msg.to_text().unwrap()).unwrap()["type"],
        "session.updated"
    );

    // Append audio + commit -> transcribed item
    let pcm_b64 = base64::engine::general_purpose::STANDARD.encode([0u8; 32]);
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "input_audio_buffer.append",
            "audio": pcm_b64,
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMsg::Text(
        serde_json::json!({ "type": "input_audio_buffer.commit" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();

    let mut saw_item_created = false;
    for _ in 0..5 {
        let msg = ws.next().await.unwrap().unwrap();
        let ev: serde_json::Value = serde_json::from_str(msg.to_text().unwrap()).unwrap();
        if ev["type"] == "conversation.item.created" {
            saw_item_created = true;
            break;
        }
    }
    assert!(
        saw_item_created,
        "expected conversation.item.created after audio commit"
    );

    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "max_output_tokens": 4, "temperature": 0.0 }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();

    let mut saw_done = false;
    for _ in 0..32 {
        let msg = tokio::time::timeout(std::time::Duration::from_secs(30), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(txt) = msg.to_text()
            && let Ok(ev) = serde_json::from_str::<serde_json::Value>(txt)
            && ev["type"] == "response.done"
        {
            saw_done = true;
            break;
        }
    }
    assert!(saw_done, "expected response.done on realtime websocket");

    // Trigger another response and immediately barge-in cancel it
    ws.send(WsMsg::Text(
        serde_json::json!({
            "type": "response.create",
            "response": { "modalities": ["text"], "max_output_tokens": 32 }
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    ws.send(WsMsg::Text(
        serde_json::json!({ "type": "response.cancel" })
            .to_string()
            .into(),
    ))
    .await
    .unwrap();
    let _ = ws.close(None).await;

    srv.abort();
    audio_srv.abort();
}
