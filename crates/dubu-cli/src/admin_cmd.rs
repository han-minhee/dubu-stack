use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use clap::Subcommand;
use serde_json::{Value, json};

use crate::output;
use crate::server_client::{ServerClient, configured_client};

#[derive(Subcommand, Debug, Clone)]
pub(crate) enum AdminAction {
    /// Inspect live server status, topology, NPU, and metrics
    Status {
        /// Optional admin bearer key override
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Load a registered model slot on the live server
    Load {
        /// Model ID registered on the server
        model: String,
        /// Optional admin bearer key override
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Unload a loaded model slot on the live server
    Unload {
        /// Model ID registered on the server
        model: String,
        /// Optional admin bearer key override
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Put a loaded model slot to sleep (Level 1 hibernate or Level 2 discard)
    Sleep {
        /// Model ID registered on the server
        model: String,
        /// Sleep level: 1 (hibernate KV + retain weights) or 2 (discard)
        #[arg(long, default_value_t = 1)]
        level: u8,
        /// Optional admin bearer key override
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Wake a sleeping model slot
    Wake {
        /// Model ID registered on the server
        model: String,
        /// Optional admin bearer key override
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Manage dynamic LoRA adapters on a loaded model
    Loras {
        #[command(subcommand)]
        action: AdminLoraAction,
    },
    /// Manage KV compaction, flush, save/restore, and cache inspection
    Kv {
        #[command(subcommand)]
        action: AdminKvAction,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub(crate) enum AdminLoraAction {
    /// List LoRA adapters loaded on a model
    List {
        model: String,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Load a LoRA adapter dynamically onto a model
    Load {
        model: String,
        path: PathBuf,
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value_t = 1.0)]
        scale: f32,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long)]
        dtype: Option<String>,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Unload a named LoRA adapter from a model
    Unload {
        model: String,
        name: String,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Set the default LoRA adapter on a model
    Default {
        model: String,
        name: String,
        #[arg(long)]
        admin_key: Option<String>,
    },
}

#[derive(Subcommand, Debug, Clone)]
pub(crate) enum AdminKvAction {
    /// Trigger server-side KV/context compaction
    Compact {
        model: String,
        #[arg(long)]
        target_tokens: Option<usize>,
        #[arg(long)]
        sink_tokens: Option<usize>,
        #[arg(long)]
        recent_tokens: Option<usize>,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Flush dirty/pinned KV prefix blocks to persistent storage
    Flush {
        model: Option<String>,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Save a slot KV state to disk via POST /slots/{id}?action=save
    Save {
        slot_id: usize,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Restore a slot KV state from disk via POST /slots/{id}?action=restore
    Restore {
        slot_id: usize,
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        admin_key: Option<String>,
    },
    /// Inspect KV cache utilization and persistence stats
    Cache {
        model: Option<String>,
        #[arg(long)]
        admin_key: Option<String>,
    },
}

fn ensure_ok(op: &str, status: reqwest::StatusCode, body: &Value) -> Result<()> {
    if !status.is_success() || body.get("success").and_then(Value::as_bool) == Some(false) {
        let msg = body
            .pointer("/error/message")
            .or_else(|| body.get("error"))
            .and_then(Value::as_str)
            .unwrap_or("request failed");
        bail!("{op} failed (HTTP {status}): {msg}");
    }
    Ok(())
}

fn print_result(value: &Value, json_out: bool, label: &str) -> Result<()> {
    if json_out {
        println!("{}", serde_json::to_string_pretty(value)?);
    } else {
        println!("{label}");
        if let Some(obj) = value.as_object() {
            let fields: Vec<(&str, String)> = obj
                .iter()
                .map(|(k, v)| {
                    let s = match v {
                        Value::String(st) => st.clone(),
                        other => other.to_string(),
                    };
                    (k.as_str(), s)
                })
                .collect();
            print!("{}", output::render_fields(&fields));
        }
    }
    Ok(())
}

pub(crate) async fn execute_admin_action(
    client: &ServerClient,
    action: AdminAction,
    json_out: bool,
) -> Result<()> {
    match action {
        AdminAction::Status { .. } => {
            let (status, body) = client.admin_get_json("/admin/v1/status").await?;
            ensure_ok("GET /admin/v1/status", status, &body)?;
            print_result(&body, json_out, "Server Status")
        }
        AdminAction::Load { model, .. } => {
            let path = format!("/admin/v1/models/{model}/load");
            let (status, body) = client.admin_post_json(&path, &json!({})).await?;
            ensure_ok(&format!("POST {path}"), status, &body)?;
            print_result(&body, json_out, &format!("Model '{model}' loaded."))
        }
        AdminAction::Unload { model, .. } => {
            let path = format!("/admin/v1/models/{model}/unload");
            let (status, body) = client.admin_post_json(&path, &json!({})).await?;
            ensure_ok(&format!("POST {path}"), status, &body)?;
            print_result(&body, json_out, &format!("Model '{model}' unloaded."))
        }
        AdminAction::Sleep { model, level, .. } => {
            anyhow::ensure!(matches!(level, 1 | 2), "sleep level must be 1 or 2");
            let path = format!("/admin/v1/models/{model}/sleep?level={level}");
            let (status, body) = client
                .admin_post_json(&path, &json!({ "level": level }))
                .await?;
            ensure_ok(&format!("POST {path}"), status, &body)?;
            print_result(
                &body,
                json_out,
                &format!("Model '{model}' sleeping (level {level})."),
            )
        }
        AdminAction::Wake { model, .. } => {
            let path = format!("/admin/v1/models/{model}/wake");
            let (status, body) = client.admin_post_json(&path, &json!({})).await?;
            ensure_ok(&format!("POST {path}"), status, &body)?;
            print_result(&body, json_out, &format!("Model '{model}' awake."))
        }
        AdminAction::Loras { action } => match action {
            AdminLoraAction::List { model, .. } => {
                let path = format!("/admin/v1/models/{model}/loras");
                let (status, body) = client.admin_get_json(&path).await?;
                ensure_ok(&format!("GET {path}"), status, &body)?;
                print_result(&body, json_out, &format!("LoRA adapters on '{model}'"))
            }
            AdminLoraAction::Load {
                model,
                path: adapter_path,
                name,
                scale,
                mode,
                dtype,
                ..
            } => {
                anyhow::ensure!(scale.is_finite(), "LoRA scale must be finite");
                let mut payload = json!({
                    "path": adapter_path,
                    "scale": scale,
                });
                if let Some(n) = name {
                    payload["name"] = json!(n);
                }
                if let Some(m) = mode {
                    payload["mode"] = json!(m);
                }
                if let Some(d) = dtype {
                    payload["dtype"] = json!(d);
                }
                let ep = format!("/admin/v1/models/{model}/loras");
                let (status, body) = client.admin_post_json(&ep, &payload).await?;
                ensure_ok(&format!("POST {ep}"), status, &body)?;
                print_result(
                    &body,
                    json_out,
                    &format!("Loaded LoRA adapter onto '{model}'."),
                )
            }
            AdminLoraAction::Unload { model, name, .. } => {
                let ep = format!("/admin/v1/models/{model}/loras/{name}");
                let (status, body) = client.admin_delete_json(&ep).await?;
                ensure_ok(&format!("DELETE {ep}"), status, &body)?;
                print_result(
                    &body,
                    json_out,
                    &format!("Unloaded LoRA adapter '{name}' from '{model}'."),
                )
            }
            AdminLoraAction::Default { model, name, .. } => {
                let ep = format!("/admin/v1/models/{model}/loras/{name}/default");
                let (status, body) = client.admin_post_json(&ep, &json!({})).await?;
                ensure_ok(&format!("POST {ep}"), status, &body)?;
                print_result(
                    &body,
                    json_out,
                    &format!("Set default LoRA '{name}' on '{model}'."),
                )
            }
        },
        AdminAction::Kv { action } => match action {
            AdminKvAction::Compact {
                model,
                target_tokens,
                sink_tokens,
                recent_tokens,
                ..
            } => {
                let mut payload = json!({ "model": model });
                if let Some(t) = target_tokens {
                    payload["target_tokens"] = json!(t);
                }
                if let Some(s) = sink_tokens {
                    payload["sink_tokens"] = json!(s);
                }
                if let Some(r) = recent_tokens {
                    payload["recent_tokens"] = json!(r);
                }
                let (status, body) = client
                    .admin_post_json("/admin/v1/kv/compact", &payload)
                    .await?;
                ensure_ok("POST /admin/v1/kv/compact", status, &body)?;
                print_result(
                    &body,
                    json_out,
                    &format!("Compacted KV cache for '{model}'."),
                )
            }
            AdminKvAction::Flush { model, .. } => {
                let payload = match model {
                    Some(ref m) => json!({ "model": m }),
                    None => json!({}),
                };
                let (status, body) = client
                    .admin_post_json("/admin/v1/kv/flush", &payload)
                    .await?;
                ensure_ok("POST /admin/v1/kv/flush", status, &body)?;
                print_result(&body, json_out, "Flushed KV cache.")
            }
            AdminKvAction::Save { slot_id, path, .. } => {
                let ep = format!("/slots/{slot_id}?action=save");
                let payload = match path {
                    Some(p) => json!({ "filename": p }),
                    None => json!({}),
                };
                let (status, body) = client.admin_post_json(&ep, &payload).await?;
                ensure_ok(&format!("POST {ep}"), status, &body)?;
                print_result(&body, json_out, &format!("Saved slot {slot_id}."))
            }
            AdminKvAction::Restore { slot_id, path, .. } => {
                let ep = format!("/slots/{slot_id}?action=restore");
                let payload = match path {
                    Some(p) => json!({ "filename": p }),
                    None => json!({}),
                };
                let (status, body) = client.admin_post_json(&ep, &payload).await?;
                ensure_ok(&format!("POST {ep}"), status, &body)?;
                print_result(&body, json_out, &format!("Restored slot {slot_id}."))
            }
            AdminKvAction::Cache { model, .. } => {
                let (status, body) = client.admin_get_json("/admin/v1/kv/cache").await?;
                if status == reqwest::StatusCode::NOT_FOUND {
                    let (ms, mbody) = client.admin_get_json("/metrics?format=json").await?;
                    ensure_ok("GET /metrics?format=json", ms, &mbody)?;
                    let filtered = if let Some(ref target) = model
                        && let Some(models) = mbody.get("models").and_then(Value::as_array)
                    {
                        let matched: Vec<Value> = models
                            .iter()
                            .filter(|m| {
                                m.get("id").and_then(Value::as_str) == Some(target.as_str())
                            })
                            .cloned()
                            .collect();
                        json!({ "models": matched })
                    } else {
                        mbody
                    };
                    return print_result(&filtered, json_out, "KV Cache Stats (via /metrics)");
                }
                ensure_ok("GET /admin/v1/kv/cache", status, &body)?;
                print_result(&body, json_out, "KV Cache Stats")
            }
        },
    }
}

fn admin_key_of(action: &AdminAction) -> Option<&str> {
    match action {
        AdminAction::Status { admin_key }
        | AdminAction::Load { admin_key, .. }
        | AdminAction::Unload { admin_key, .. }
        | AdminAction::Sleep { admin_key, .. }
        | AdminAction::Wake { admin_key, .. } => admin_key.as_deref(),
        AdminAction::Loras { action } => match action {
            AdminLoraAction::List { admin_key, .. }
            | AdminLoraAction::Load { admin_key, .. }
            | AdminLoraAction::Unload { admin_key, .. }
            | AdminLoraAction::Default { admin_key, .. } => admin_key.as_deref(),
        },
        AdminAction::Kv { action } => match action {
            AdminKvAction::Compact { admin_key, .. }
            | AdminKvAction::Flush { admin_key, .. }
            | AdminKvAction::Save { admin_key, .. }
            | AdminKvAction::Restore { admin_key, .. }
            | AdminKvAction::Cache { admin_key, .. } => admin_key.as_deref(),
        },
    }
}

pub(crate) async fn run_admin(
    action: AdminAction,
    url_override: Option<&str>,
    config: Option<&Path>,
    sets: &[String],
    json_out: bool,
) -> Result<()> {
    let (_url, client) = configured_client(url_override, config, sets)?;
    let key = admin_key_of(&action).map(str::to_owned);
    let client = client.with_admin_key(key);
    execute_admin_action(&client, action, json_out).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    async fn mock_server_once(
        response_status: &str,
        response_body: &str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let status = response_status.to_owned();
        let body = response_body.to_owned();
        let handle = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = sock.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).into_owned();
            let resp = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = sock.write_all(resp.as_bytes()).await;
            req
        });
        (format!("http://{addr}"), handle)
    }

    #[tokio::test]
    async fn admin_sleep_sends_level_and_auth_header() -> Result<()> {
        let (url, server) = mock_server_once(
            "200 OK",
            r#"{"success":true,"model":"qwen3-0.6b","status":"sleeping"}"#,
        )
        .await;
        let client = ServerClient::new(url).with_admin_key(Some("secret-token".into()));
        execute_admin_action(
            &client,
            AdminAction::Sleep {
                model: "qwen3-0.6b".into(),
                level: 1,
                admin_key: None,
            },
            true,
        )
        .await?;
        let req = server.await?;
        assert!(req.starts_with("POST /admin/v1/models/qwen3-0.6b/sleep?level=1 "));
        assert!(
            req.to_ascii_lowercase()
                .contains("authorization: bearer secret-token")
        );
        assert!(req.contains("\"level\":1"));
        Ok(())
    }

    #[tokio::test]
    async fn admin_kv_flush_and_lora_unload_hit_expected_routes() -> Result<()> {
        let (url, server) = mock_server_once("200 OK", r#"{"success":true}"#).await;
        let client = ServerClient::new(url);
        execute_admin_action(
            &client,
            AdminAction::Kv {
                action: AdminKvAction::Flush {
                    model: Some("m1".into()),
                    admin_key: None,
                },
            },
            true,
        )
        .await?;
        let req = server.await?;
        assert!(req.starts_with("POST /admin/v1/kv/flush "));

        let (url2, server2) = mock_server_once("200 OK", r#"{"success":true}"#).await;
        let client2 = ServerClient::new(url2);
        execute_admin_action(
            &client2,
            AdminAction::Loras {
                action: AdminLoraAction::Unload {
                    model: "m1".into(),
                    name: "coder".into(),
                    admin_key: None,
                },
            },
            true,
        )
        .await?;
        let req2 = server2.await?;
        assert!(req2.starts_with("DELETE /admin/v1/models/m1/loras/coder "));
        Ok(())
    }

    #[test]
    fn admin_sleep_rejects_invalid_level_sync_check() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let client = ServerClient::new("http://127.0.0.1:1".into());
        let err = rt.block_on(execute_admin_action(
            &client,
            AdminAction::Sleep {
                model: "m1".into(),
                level: 3,
                admin_key: None,
            },
            false,
        ));
        assert!(err.is_err());
    }
}
