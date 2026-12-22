use super::*;
use sha2::{Digest, Sha256};
use std::io::BufRead;
use std::io::{self, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

#[test]
fn parses_model_specs_and_rejects_traversal() -> Result<()> {
    assert_eq!(
        ModelSpec::parse("qwen3-0.6b")?,
        ModelSpec::Alias("qwen3-0.6b".to_owned())
    );
    assert_eq!(
        ModelSpec::parse("Qwen/Qwen3-0.6B-GGUF")?,
        ModelSpec::HfRepo {
            repo: "Qwen/Qwen3-0.6B-GGUF".to_owned(),
            revision: None,
        }
    );
    assert_eq!(
        ModelSpec::parse("Qwen/Qwen3-0.6B-GGUF@abc123:Qwen3-0.6B-Q8_0.gguf")?,
        ModelSpec::HfFile {
            repo: "Qwen/Qwen3-0.6B-GGUF".to_owned(),
            revision: Some("abc123".to_owned()),
            file: "Qwen3-0.6B-Q8_0.gguf".to_owned(),
        }
    );
    assert_eq!(
        ModelSpec::parse("hf://unsloth/gemma-4-E4B-it-GGUF/gemma-4-E4B-it-IQ4_NL.gguf")?,
        ModelSpec::HfFile {
            repo: "unsloth/gemma-4-E4B-it-GGUF".to_owned(),
            revision: None,
            file: "gemma-4-E4B-it-IQ4_NL.gguf".to_owned(),
        }
    );
    assert!(ModelSpec::parse("owner/repo:../secret.gguf").is_err());
    assert!(ModelSpec::parse("owner/repo:a\\b.gguf").is_err());
    assert!(ModelSpec::parse("   ").is_err());
    Ok(())
}

fn spawn_once_server(
    handler: impl FnOnce(Vec<String>) -> Vec<u8> + Send + 'static,
) -> (String, mpsc::Receiver<Vec<String>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let mut reader = io::BufReader::new(stream.try_clone().expect("clone stream"));
            let mut lines = Vec::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
                lines.push(line.trim_end_matches(['\r', '\n']).to_owned());
            }
            let _ = tx.send(lines.clone());
            let resp = handler(lines);
            let _ = stream.write_all(&resp);
        }
    });
    (format!("http://{addr}"), rx)
}

#[test]
fn pulls_verifies_sha_and_registers_model() -> Result<()> {
    let payload = b"GGUF_TEST_MODEL_BYTES";
    let sha = hex::encode(Sha256::digest(payload));
    let (endpoint, rx) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{}",
            payload.len(),
            String::from_utf8_lossy(payload)
        )
        .into_bytes()
    });

    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let hub = HubConfig::from_env(
        Some("dubu-stack/catalog"),
        Some("main"),
        Some(&endpoint),
        Some("secret-token"),
    )?;
    let spec = ModelSpec::parse("demo/repo:demo-model.gguf")?;
    let out = pull_model(
        &spec,
        &hub,
        &paths,
        &PullOptions {
            quiet: true,
            ..PullOptions::default()
        },
    )?;
    assert_eq!(out.total_bytes, payload.len() as u64);
    assert_eq!(out.files[0].sha256, sha);
    assert!(out.primary_path.is_file());

    let req_lines = rx.recv_timeout(Duration::from_secs(2))?;
    assert!(
        req_lines
            .iter()
            .any(|l| l.eq_ignore_ascii_case("authorization: Bearer secret-token"))
    );

    let mut reg = ModelRegistry::load(&paths.registry_path)?;
    assert_eq!(reg.resolve_path(&out.id), Some(out.primary_path.clone()));
    assert!(reg.remove(&out.id, true)?.is_some());
    assert!(!out.primary_path.exists());
    Ok(())
}

#[test]
fn resumes_partial_download_and_strips_token_on_cross_origin_redirect() -> Result<()> {
    let full = b"0123456789";
    let (cdn_url, cdn_rx) = spawn_once_server(move |lines| {
        let has_range = lines
            .iter()
            .any(|l| l.to_ascii_lowercase().starts_with("range: bytes=4-"));
        assert!(has_range, "expected range resume header");
        let body = &full[4..];
        format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 4-9/10\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                String::from_utf8_lossy(body)
            )
            .into_bytes()
    });

    let redirect_target = format!("{cdn_url}/signed-blob");
    let (hub_url, hub_rx) = spawn_once_server(move |_| {
        format!("HTTP/1.1 302 Found\r\nLocation: {redirect_target}\r\nContent-Length: 0\r\n\r\n")
            .into_bytes()
    });

    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let model_dir = paths.model_dir.join("resume-model");
    fs::create_dir_all(&model_dir)?;
    fs::write(model_dir.join("resume.gguf.part"), b"0123")?;

    let hub = HubConfig::from_env(None, None, Some(&hub_url), Some("hf_secret"))?;
    let out = pull_model(
        &ModelSpec::HfFile {
            repo: "demo/repo".to_owned(),
            revision: Some("main".to_owned()),
            file: "resume.gguf".to_owned(),
        },
        &hub,
        &paths,
        &PullOptions {
            id_override: Some("resume-model".to_owned()),
            quiet: true,
            ..PullOptions::default()
        },
    )?;
    assert_eq!(fs::read(&out.primary_path)?, b"0123456789");

    let hub_headers = hub_rx.recv_timeout(Duration::from_secs(2))?;
    assert!(
        hub_headers
            .iter()
            .any(|l| l.eq_ignore_ascii_case("authorization: Bearer hf_secret"))
    );
    let cdn_headers = cdn_rx.recv_timeout(Duration::from_secs(2))?;
    assert!(
        !cdn_headers
            .iter()
            .any(|l| l.to_ascii_lowercase().starts_with("authorization:")),
        "token must be stripped on cross-origin redirect"
    );
    Ok(())
}

#[test]
fn tree_api_selects_quant_and_rejects_bad_sha_cleanup() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let addr = listener.local_addr()?;
    let endpoint = format!("http://{addr}");
    let bad_sha = "0".repeat(64);
    thread::spawn(move || {
        for idx in 0..2 {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = io::BufReader::new(stream.try_clone().expect("clone"));
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                let resp = if idx == 0 {
                    let json = serde_json::json!([
                            {"type": "file", "path": "model-Q8_0.gguf", "size": 5, "lfs": {"oid": format!("sha256:{bad_sha}"), "size": 5}},
                            {"type": "file", "path": "model-Q4_K_M.gguf", "size": 5}
                        ])
                        .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                        json.len(),
                        json
                    )
                } else {
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: 5\r\n\r\nHELLO"
                        .to_owned()
                };
                let _ = stream.write_all(resp.as_bytes());
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
        }
    });

    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let err = pull_model(
        &ModelSpec::HfRepo {
            repo: "demo/quant-repo".to_owned(),
            revision: Some("main".to_owned()),
        },
        &hub,
        &paths,
        &PullOptions {
            quant: Some("Q8_0".to_owned()),
            quiet: true,
            ..PullOptions::default()
        },
    )
    .unwrap_err();
    assert!(err.to_string().contains("SHA-256 mismatch"));
    assert!(
        !paths
            .model_dir
            .join("model-q8-0/model-Q8_0.gguf.part")
            .exists()
    );
    Ok(())
}

#[test]
fn embedded_catalog_contains_selected_generation_models() {
    let entries = load_embedded_catalog_entries();
    let gen_ids: std::collections::BTreeSet<&str> = entries
        .iter()
        .filter(|e| e.kind == "generation")
        .map(|e| e.id.as_str())
        .collect();
    let expected: std::collections::BTreeSet<&str> = [
        "deepseek-4-1-flash",
        "gemma-4-31b",
        "mistral-5-flash",
        "mistral-5-nano",
        "muse-glimmer-1-5",
        "qwen4-35b-a3b",
    ]
    .into_iter()
    .collect();
    assert_eq!(gen_ids, expected);
}

#[test]
fn selected_catalog_cache_matches_repo_and_revision() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let hub = HubConfig::from_env(Some("org/custom-catalog"), Some("main"), None, None)?;
    let cached_entries = vec![CatalogModelEntry {
        id: "muse-glimmer".to_owned(),
        kind: "generation".to_owned(),
        context: Some(32768),
        approx_gib: Some(12.0),
        source: "hf:org/custom-catalog".to_owned(),
        files: vec![],
    }];
    save_cached_remote_catalog(&paths, &hub, &cached_entries)?;

    let loaded = load_selected_catalog_local(&paths, None, &hub);
    assert_eq!(loaded.label, "org/custom-catalog");
    assert_eq!(loaded.entries, cached_entries);

    let other_hub = HubConfig::from_env(Some("org/other-catalog"), Some("main"), None, None)?;
    let other_loaded = load_selected_catalog_local(&paths, None, &other_hub);
    assert_ne!(other_loaded.entries, cached_entries);
    Ok(())
}
