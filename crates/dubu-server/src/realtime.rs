use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use dubu_engine::{GenerateParams, GenerationStats, TokenEvent};
use dubu_tokenizer::ChatMessage;
use futures_util::{SinkExt, StreamExt};
use reqwest::Client;
use reqwest::multipart::{Form, Part};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::{ServerState, SseStreamParser, epoch_secs};

const MAX_INPUT_AUDIO_BYTES: usize = 16 * 1024 * 1024;

#[derive(Deserialize, Default)]
pub(crate) struct RealtimeQuery {
    model: Option<String>,
}

#[derive(Clone)]
struct RealtimeItem {
    id: String,
    role: String,
    text: String,
}

struct ActiveResponse {
    cancel: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

struct RealtimeSession {
    session_id: String,
    model: String,
    instructions: Option<String>,
    modalities: Vec<String>,
    voice: String,
    tts_model: String,
    stt_model: String,
    temperature: f32,
    max_response_output_tokens: usize,
    items: Vec<RealtimeItem>,
    input_audio_buffer: Vec<u8>,
    active: Option<ActiveResponse>,
}

impl RealtimeSession {
    fn to_json(&self) -> Value {
        json!({
            "id": self.session_id,
            "object": "realtime.session",
            "model": self.model,
            "modalities": self.modalities,
            "instructions": self.instructions.as_deref().unwrap_or(""),
            "voice": self.voice,
            "tts_model": self.tts_model,
            "stt_model": self.stt_model,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "temperature": self.temperature,
            "max_response_output_tokens": self.max_response_output_tokens,
        })
    }

    async fn cancel_active(&mut self) {
        if let Some(active) = self.active.take() {
            active.cancel.store(true, Ordering::Relaxed);
            let _ = active.handle.await;
        }
    }
}

pub(crate) async fn realtime_ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<ServerState>>,
    Query(q): Query<RealtimeQuery>,
) -> Response {
    ws.protocols(["realtime"])
        .on_upgrade(move |socket| handle_realtime_socket(socket, state, q.model))
}

fn new_id(prefix: &str) -> String {
    format!("{prefix}_{}", Uuid::new_v4().simple())
}

fn wrap_pcm16_wav_if_raw(bytes: &[u8]) -> Vec<u8> {
    if bytes.len() >= 12
        && (&bytes[0..4] == b"RIFF" || &bytes[0..4] == b"OggS" || &bytes[0..4] == b"fLaC")
    {
        return bytes.to_vec();
    }
    let sample_rate: u32 = 24_000;
    let channels: u16 = 1;
    let byte_rate = sample_rate * u32::from(channels) * 2;
    let block_align = channels * 2;
    let data_len = u32::try_from(bytes.len()).unwrap_or(u32::MAX - 36);
    let riff_len = data_len.saturating_add(36);
    let mut out = Vec::with_capacity(44 + bytes.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&bytes[..data_len as usize]);
    out
}

async fn synthesize_tts_chunk(
    http: &Client,
    tts_url: &str,
    bearer: Option<&str>,
    model: &str,
    voice: &str,
    text: &str,
) -> std::result::Result<Vec<u8>, String> {
    let url = format!("{}/v1/audio/speech", tts_url.trim_end_matches('/'));
    let mut req = http
        .post(url)
        .timeout(Duration::from_secs(30))
        .json(&json!({
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "wav",
        }));
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("TTS upstream returned {}", resp.status()));
    }
    resp.bytes()
        .await
        .map(|b| b.to_vec())
        .map_err(|e| e.to_string())
}

async fn transcribe_stt_buffer(
    http: &Client,
    stt_url: &str,
    bearer: Option<&str>,
    model: &str,
    audio_bytes: &[u8],
) -> std::result::Result<String, String> {
    let url = format!("{}/v1/audio/transcriptions", stt_url.trim_end_matches('/'));
    let wav = wrap_pcm16_wav_if_raw(audio_bytes);
    let part = Part::bytes(wav)
        .file_name("input.wav")
        .mime_str("audio/wav")
        .map_err(|e| e.to_string())?;
    let form = Form::new()
        .part("file", part)
        .text("model", model.to_owned())
        .text("response_format", "json");
    let mut req = http
        .post(url)
        .timeout(Duration::from_secs(30))
        .multipart(form);
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("STT upstream returned {}", resp.status()));
    }
    let body: Value = resp.json().await.map_err(|e| e.to_string())?;
    Ok(body
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned())
}

async fn handle_realtime_socket(
    socket: WebSocket,
    state: Arc<ServerState>,
    requested_model: Option<String>,
) {
    let initial_model = state
        .resolve_live_slot(requested_model.as_deref())
        .map(|(id, _, _)| id)
        .unwrap_or_else(|_| {
            requested_model
                .or_else(|| state.defaults.live_model.clone())
                .unwrap_or_else(|| "qwen4-35b-a3b".to_owned())
        });

    let session = Arc::new(AsyncMutex::new(RealtimeSession {
        session_id: new_id("sess_dubu"),
        model: initial_model,
        instructions: None,
        modalities: vec!["text".to_owned()],
        voice: "alloy".to_owned(),
        tts_model: "zonos3-mini".to_owned(),
        stt_model: "cohere-transcribe-2.0".to_owned(),
        temperature: 0.0,
        max_response_output_tokens: 256,
        items: Vec::new(),
        input_audio_buffer: Vec::new(),
        active: None,
    }));

    let (mut ws_tx, mut ws_rx) = socket.split();
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<Value>();
    let writer_task = tokio::spawn(async move {
        while let Some(ev) = out_rx.recv().await {
            if ws_tx
                .send(Message::Text(ev.to_string().into()))
                .await
                .is_err()
            {
                break;
            }
        }
    });

    let http = Client::builder()
        .no_proxy()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .ok();

    {
        let sess = session.lock().await;
        let _ = out_tx.send(json!({
            "event_id": new_id("evt"),
            "type": "session.created",
            "session": sess.to_json(),
        }));
    }

    while let Some(msg_res) = ws_rx.next().await {
        let Ok(msg) = msg_res else {
            break;
        };
        let text = match msg {
            Message::Text(t) => t.to_string(),
            Message::Close(_) => break,
            Message::Ping(_) | Message::Pong(_) | Message::Binary(_) => continue,
        };
        let Ok(ev) = serde_json::from_str::<Value>(&text) else {
            let _ = out_tx.send(json!({
                "event_id": new_id("evt"),
                "type": "error",
                "error": { "type": "invalid_request_error", "code": "invalid_json", "message": "Expected JSON event" }
            }));
            continue;
        };
        let ev_type = ev.get("type").and_then(Value::as_str).unwrap_or_default();
        match ev_type {
            "session.update" => {
                let mut sess = session.lock().await;
                if let Some(cfg) = ev.get("session").and_then(Value::as_object) {
                    if let Some(m) = cfg
                        .get("model")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        sess.model = m.to_owned();
                    }
                    if let Some(inst) = cfg.get("instructions").and_then(Value::as_str) {
                        sess.instructions = if inst.trim().is_empty() {
                            None
                        } else {
                            Some(inst.to_owned())
                        };
                    }
                    if let Some(mods) = cfg.get("modalities").and_then(Value::as_array) {
                        let parsed: Vec<String> = mods
                            .iter()
                            .filter_map(Value::as_str)
                            .map(str::to_owned)
                            .collect();
                        if !parsed.is_empty() {
                            sess.modalities = parsed;
                        }
                    }
                    if let Some(v) = cfg
                        .get("voice")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        sess.voice = v.to_owned();
                    }
                    if let Some(m) = cfg
                        .get("tts_model")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        sess.tts_model = m.to_owned();
                    }
                    if let Some(m) = cfg
                        .get("stt_model")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        sess.stt_model = m.to_owned();
                    }
                    if let Some(t) = cfg.get("temperature").and_then(Value::as_f64)
                        && t.is_finite()
                        && t >= 0.0
                    {
                        sess.temperature = t as f32;
                    }
                    if let Some(max_tok) = cfg
                        .get("max_response_output_tokens")
                        .and_then(Value::as_u64)
                    {
                        sess.max_response_output_tokens = (max_tok as usize).max(1);
                    }
                }
                let _ = out_tx.send(json!({
                    "event_id": new_id("evt"),
                    "type": "session.updated",
                    "session": sess.to_json(),
                }));
            }
            "conversation.item.create" => {
                let Some(item_obj) = ev.get("item").and_then(Value::as_object) else {
                    continue;
                };
                let item_id = item_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .unwrap_or_else(|| new_id("item"));
                let role = item_obj
                    .get("role")
                    .and_then(Value::as_str)
                    .unwrap_or("user")
                    .to_owned();
                let mut item_text = String::new();
                if let Some(parts) = item_obj.get("content").and_then(Value::as_array) {
                    let collected: Vec<&str> = parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect();
                    item_text = collected.join("\n");
                } else if let Some(s) = item_obj.get("content").and_then(Value::as_str) {
                    item_text = s.to_owned();
                }
                let mut sess = session.lock().await;
                sess.items.push(RealtimeItem {
                    id: item_id.clone(),
                    role: role.clone(),
                    text: item_text.clone(),
                });
                let _ = out_tx.send(json!({
                    "event_id": new_id("evt"),
                    "type": "conversation.item.created",
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "completed",
                        "role": role,
                        "content": [{ "type": "input_text", "text": item_text }],
                    }
                }));
            }
            "conversation.item.delete" => {
                if let Some(item_id) = ev.get("item_id").and_then(Value::as_str) {
                    let mut sess = session.lock().await;
                    sess.items.retain(|it| it.id != item_id);
                    let _ = out_tx.send(json!({
                        "event_id": new_id("evt"),
                        "type": "conversation.item.deleted",
                        "item_id": item_id,
                    }));
                }
            }
            "conversation.item.truncate" => {
                if let Some(item_id) = ev.get("item_id").and_then(Value::as_str) {
                    let end = ev.get("audio_end_ms").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let mut sess = session.lock().await;
                    if let Some(it) = sess.items.iter_mut().find(|it| it.id == item_id)
                        && end < it.text.len()
                        && it.text.is_char_boundary(end)
                    {
                        it.text.truncate(end);
                    }
                    let _ = out_tx.send(json!({
                        "event_id": new_id("evt"),
                        "type": "conversation.item.truncated",
                        "item_id": item_id,
                    }));
                }
            }
            "input_audio_buffer.append" => {
                if let Some(audio_b64) = ev.get("audio").and_then(Value::as_str)
                    && let Ok(bytes) = BASE64.decode(audio_b64)
                {
                    let mut sess = session.lock().await;
                    if sess.input_audio_buffer.len() + bytes.len() <= MAX_INPUT_AUDIO_BYTES {
                        sess.input_audio_buffer.extend_from_slice(&bytes);
                    }
                }
            }
            "input_audio_buffer.clear" => {
                let mut sess = session.lock().await;
                sess.input_audio_buffer.clear();
                let _ = out_tx.send(json!({
                    "event_id": new_id("evt"),
                    "type": "input_audio_buffer.cleared",
                }));
            }
            "input_audio_buffer.commit" => {
                let (audio_buf, stt_model) = {
                    let mut sess = session.lock().await;
                    let buf = std::mem::take(&mut sess.input_audio_buffer);
                    (buf, sess.stt_model.clone())
                };
                if audio_buf.is_empty() {
                    let _ = out_tx.send(json!({
                        "event_id": new_id("evt"),
                        "type": "error",
                        "error": { "type": "invalid_request_error", "code": "empty_audio_buffer", "message": "input_audio_buffer is empty" }
                    }));
                    continue;
                }
                let Some(stt_url) = state.defaults.stt_url.as_deref() else {
                    let _ = out_tx.send(json!({
                        "event_id": new_id("evt"),
                        "type": "error",
                        "error": { "type": "server_error", "code": "stt_not_configured", "message": "Live STT requires --stt-url" }
                    }));
                    continue;
                };
                let Some(ref client) = http else {
                    continue;
                };
                match transcribe_stt_buffer(
                    client,
                    stt_url,
                    state.defaults.audio_bearer.as_deref(),
                    &stt_model,
                    &audio_buf,
                )
                .await
                {
                    Ok(transcript) => {
                        let item_id = new_id("item");
                        {
                            let mut sess = session.lock().await;
                            sess.items.push(RealtimeItem {
                                id: item_id.clone(),
                                role: "user".to_owned(),
                                text: transcript.clone(),
                            });
                        }
                        let _ = out_tx.send(json!({
                            "event_id": new_id("evt"),
                            "type": "input_audio_buffer.committed",
                            "item_id": item_id,
                        }));
                        let _ = out_tx.send(json!({
                            "event_id": new_id("evt"),
                            "type": "conversation.item.created",
                            "item": {
                                "id": item_id,
                                "type": "message",
                                "status": "completed",
                                "role": "user",
                                "content": [{ "type": "input_audio", "transcript": transcript }],
                            }
                        }));
                        let _ = out_tx.send(json!({
                            "event_id": new_id("evt"),
                            "type": "conversation.item.input_audio_transcription.completed",
                            "item_id": item_id,
                            "content_index": 0,
                            "transcript": transcript,
                        }));
                    }
                    Err(msg) => {
                        let _ = out_tx.send(json!({
                            "event_id": new_id("evt"),
                            "type": "error",
                            "error": { "type": "server_error", "code": "stt_failed", "message": msg }
                        }));
                    }
                }
            }
            "response.cancel" => {
                let mut sess = session.lock().await;
                sess.cancel_active().await;
            }
            "response.create" => {
                let (
                    model_req,
                    instructions,
                    modalities,
                    voice,
                    tts_model,
                    temperature,
                    max_tokens,
                    items,
                ) = {
                    let mut sess = session.lock().await;
                    sess.cancel_active().await;

                    let resp_cfg = ev.get("response").and_then(Value::as_object);
                    let model_req = resp_cfg
                        .and_then(|o| o.get("model"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| sess.model.clone());
                    let instructions = resp_cfg
                        .and_then(|o| o.get("instructions"))
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| sess.instructions.clone());
                    let modalities = resp_cfg
                        .and_then(|o| o.get("modalities"))
                        .and_then(Value::as_array)
                        .map(|a| {
                            a.iter()
                                .filter_map(Value::as_str)
                                .map(str::to_owned)
                                .collect::<Vec<_>>()
                        })
                        .filter(|v| !v.is_empty())
                        .unwrap_or_else(|| sess.modalities.clone());
                    let voice = resp_cfg
                        .and_then(|o| o.get("voice"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| sess.voice.clone());
                    let temperature = resp_cfg
                        .and_then(|o| o.get("temperature"))
                        .and_then(Value::as_f64)
                        .filter(|t| t.is_finite() && *t >= 0.0)
                        .map_or(sess.temperature, |t| t as f32);
                    let max_tokens = resp_cfg
                        .and_then(|o| o.get("max_output_tokens"))
                        .and_then(Value::as_u64)
                        .map_or(sess.max_response_output_tokens, |m| (m as usize).max(1));
                    (
                        model_req,
                        instructions,
                        modalities,
                        voice,
                        sess.tts_model.clone(),
                        temperature,
                        max_tokens,
                        sess.items.clone(),
                    )
                };

                let (model_id, engine, batcher) = match state.resolve_live_slot(Some(&model_req)) {
                    Ok(v) => v,
                    Err((_, axum::Json(err_json))) => {
                        let _ = out_tx.send(json!({
                            "event_id": new_id("evt"),
                            "type": "error",
                            "error": err_json.get("error").cloned().unwrap_or(err_json),
                        }));
                        continue;
                    }
                };

                let mut chat = Vec::new();
                if let Some(inst) = instructions.as_deref().map(str::trim)
                    && !inst.is_empty()
                {
                    chat.push(ChatMessage {
                        role: "system".to_owned(),
                        content: inst.to_owned(),
                    });
                }
                for it in &items {
                    chat.push(ChatMessage {
                        role: it.role.clone(),
                        content: it.text.clone(),
                    });
                }
                if chat.is_empty() {
                    chat.push(ChatMessage {
                        role: "user".to_owned(),
                        content: String::new(),
                    });
                }

                let prompt = engine.format_chat(&chat);
                let params = GenerateParams {
                    max_tokens,
                    temperature,
                    top_k: 40,
                    top_p: 0.95,
                    seed: 42,
                    speculative_ngram: state.defaults.speculative_ngram,
                    speculative_mtp: state.defaults.speculative_mtp,
                    speculative_self_draft: state.defaults.speculative_self_draft,
                    speculative_draft_k: state.defaults.speculative_draft_k,
                    ..GenerateParams::default()
                };

                let cancel = Arc::new(AtomicBool::new(false));
                let cancel_worker = Arc::clone(&cancel);
                let cancel_loop = Arc::clone(&cancel);
                let out_tx_task = out_tx.clone();
                let session_ref = Arc::clone(&session);
                let state_ref = Arc::clone(&state);
                let http_ref = http.clone();

                let handle = tokio::spawn(async move {
                    let resp_id = new_id("resp_rt");
                    let item_id = new_id("item_rt");
                    let now = epoch_secs();

                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.created",
                        "response": {
                            "id": resp_id,
                            "object": "realtime.response",
                            "status": "in_progress",
                            "model": model_id,
                            "created_at": now,
                            "output": [],
                        }
                    }));
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.output_item.added",
                        "response_id": resp_id,
                        "output_index": 0,
                        "item": {
                            "id": item_id,
                            "type": "message",
                            "status": "in_progress",
                            "role": "assistant",
                            "content": [],
                        }
                    }));
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.content_part.added",
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": { "type": "text", "text": "" }
                    }));

                    let (tx, mut rx) = mpsc::unbounded_channel::<TokenEvent>();
                    let (stats_tx, stats_rx) = tokio::sync::oneshot::channel::<
                        std::result::Result<GenerationStats, String>,
                    >();
                    if let Some(batcher) = batcher
                        && !params.speculative_ngram
                        && !params.speculative_mtp
                        && !params.speculative_self_draft
                    {
                        let ids = engine
                            .tokenizer
                            .encode(&prompt, engine.tokenizer.add_bos_token);
                        let reply_rx =
                            batcher.submit_tokens(ids, params, Some(tx), Some(cancel_worker));
                        tokio::spawn(async move {
                            match reply_rx.await {
                                Ok(Ok((_, stats))) => {
                                    let _ = stats_tx.send(Ok(stats));
                                }
                                Ok(Err(e)) => {
                                    let _ = stats_tx.send(Err(e.to_string()));
                                }
                                Err(e) => {
                                    let _ = stats_tx.send(Err(e.to_string()));
                                }
                            }
                        });
                    } else {
                        tokio::task::spawn_blocking(move || {
                            let ids = engine
                                .tokenizer
                                .encode(&prompt, engine.tokenizer.add_bos_token);
                            match engine.generate_tokens_cancellable(
                                &ids,
                                &params,
                                Some(tx),
                                Some(cancel_worker),
                            ) {
                                Ok((_, stats)) => {
                                    let _ = stats_tx.send(Ok(stats));
                                }
                                Err(e) => {
                                    let _ = stats_tx.send(Err(e.to_string()));
                                }
                            }
                        });
                    }

                    let mut parser = SseStreamParser::new(Vec::new());
                    let mut full_text = String::new();
                    let mut sentence_buf = String::new();
                    let want_audio = modalities.iter().any(|m| m == "audio")
                        && state_ref.defaults.tts_url.is_some();

                    while let Some(ev) = rx.recv().await {
                        if cancel_loop.load(Ordering::Relaxed) {
                            break;
                        }
                        let (r_delta, c_delta, _) = parser.push(&ev.text, ev.finished);
                        if !r_delta.is_empty() {
                            let _ = out_tx_task.send(json!({
                                "event_id": new_id("evt"),
                                "type": "response.reasoning.delta",
                                "response_id": resp_id,
                                "item_id": item_id,
                                "output_index": 0,
                                "delta": r_delta,
                            }));
                        }
                        if !c_delta.is_empty() {
                            full_text.push_str(&c_delta);
                            let _ = out_tx_task.send(json!({
                                "event_id": new_id("evt"),
                                "type": "response.text.delta",
                                "response_id": resp_id,
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": c_delta,
                            }));
                            if want_audio {
                                sentence_buf.push_str(&c_delta);
                                if sentence_buf.ends_with(['.', '!', '?'])
                                    && let (Some(tts_url), Some(client)) =
                                        (state_ref.defaults.tts_url.as_deref(), http_ref.as_ref())
                                {
                                    let chunk = std::mem::take(&mut sentence_buf);
                                    if let Ok(audio) = synthesize_tts_chunk(
                                        client,
                                        tts_url,
                                        state_ref.defaults.audio_bearer.as_deref(),
                                        &tts_model,
                                        &voice,
                                        chunk.trim(),
                                    )
                                    .await
                                    {
                                        let _ = out_tx_task.send(json!({
                                            "event_id": new_id("evt"),
                                            "type": "response.audio.delta",
                                            "response_id": resp_id,
                                            "item_id": item_id,
                                            "output_index": 0,
                                            "content_index": 0,
                                            "delta": BASE64.encode(&audio),
                                        }));
                                    }
                                }
                            }
                        }
                        if ev.finished {
                            break;
                        }
                    }

                    if !cancel_loop.load(Ordering::Relaxed) {
                        let (_, c_tail, _) = parser.push("", true);
                        if !c_tail.is_empty() {
                            full_text.push_str(&c_tail);
                            sentence_buf.push_str(&c_tail);
                            let _ = out_tx_task.send(json!({
                                "event_id": new_id("evt"),
                                "type": "response.text.delta",
                                "response_id": resp_id,
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": c_tail,
                            }));
                        }
                        if want_audio
                            && !sentence_buf.trim().is_empty()
                            && let (Some(tts_url), Some(client)) =
                                (state_ref.defaults.tts_url.as_deref(), http_ref.as_ref())
                            && let Ok(audio) = synthesize_tts_chunk(
                                client,
                                tts_url,
                                state_ref.defaults.audio_bearer.as_deref(),
                                &tts_model,
                                &voice,
                                sentence_buf.trim(),
                            )
                            .await
                        {
                            let _ = out_tx_task.send(json!({
                                "event_id": new_id("evt"),
                                "type": "response.audio.delta",
                                "response_id": resp_id,
                                "item_id": item_id,
                                "output_index": 0,
                                "content_index": 0,
                                "delta": BASE64.encode(&audio),
                            }));
                        }
                    }

                    let cancelled = cancel_loop.load(Ordering::Relaxed);
                    let status = if cancelled { "cancelled" } else { "completed" };
                    let stats_val = match stats_rx.await {
                        Ok(Ok(s)) => serde_json::to_value(s).unwrap_or(Value::Null),
                        _ => Value::Null,
                    };

                    if !full_text.is_empty() {
                        let mut sess = session_ref.lock().await;
                        sess.items.push(RealtimeItem {
                            id: item_id.clone(),
                            role: "assistant".to_owned(),
                            text: full_text.clone(),
                        });
                    }

                    if want_audio {
                        let _ = out_tx_task.send(json!({
                            "event_id": new_id("evt"),
                            "type": "response.audio.done",
                            "response_id": resp_id,
                            "item_id": item_id,
                            "output_index": 0,
                            "content_index": 0,
                        }));
                    }
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.text.done",
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "text": full_text,
                    }));
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.content_part.done",
                        "response_id": resp_id,
                        "item_id": item_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": { "type": "text", "text": full_text },
                    }));
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.output_item.done",
                        "response_id": resp_id,
                        "output_index": 0,
                        "item": {
                            "id": item_id,
                            "type": "message",
                            "status": status,
                            "role": "assistant",
                            "content": [{ "type": "text", "text": full_text }],
                        }
                    }));
                    let _ = out_tx_task.send(json!({
                        "event_id": new_id("evt"),
                        "type": "response.done",
                        "response": {
                            "id": resp_id,
                            "object": "realtime.response",
                            "status": status,
                            "model": model_id,
                            "output": [{
                                "id": item_id,
                                "type": "message",
                                "status": status,
                                "role": "assistant",
                                "content": [{ "type": "text", "text": full_text }],
                            }],
                            "dubu_stats": stats_val,
                        }
                    }));
                });

                let mut sess = session.lock().await;
                sess.active = Some(ActiveResponse { cancel, handle });
            }
            other => {
                let _ = out_tx.send(json!({
                    "event_id": new_id("evt"),
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "unsupported_event",
                        "message": format!("Unsupported realtime event: {other:?}"),
                    }
                }));
            }
        }
    }

    {
        let mut sess = session.lock().await;
        sess.cancel_active().await;
    }
    drop(out_tx);
    let _ = writer_task.await;
}
