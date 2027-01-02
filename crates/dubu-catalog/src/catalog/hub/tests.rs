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
        "deepseek-4-1-flash-uncensored",
        "gemma-4-31b",
        "gemma-4-31b-uncensored",
        "hy4-1-flash",
        "hy4-1-flash-uncensored",
        "ling-3-3-flash",
        "muse-glimmer-1-5",
        "muse-glimmer-1-5-uncensored",
        "nemochonk-flash-422b-a24b-preview",
        "nemochonk-flash-422b-a24b-preview-uncensored",
        "nemochonk-nano-95b-a7b-preview",
        "nemochonk-nano-95b-a7b-uncensored",
        "qwen4-35b-a3b",
        "qwen4-35b-a3b-uncensored",
    ]
    .into_iter()
    .collect();
    assert_eq!(gen_ids, expected);
}

#[test]
fn discovery_refreshes_then_uses_verified_cache_offline() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let hub = HubConfig {
        endpoint: format!("http://{}", listener.local_addr()?),
        repo: "demo/catalog".into(),
        revision: "main".into(),
        token: None,
    };
    let hash = "a".repeat(64);
    let registry=serde_json::json!({
        "schema":2,"models":{},"profiles":{},"recipes":{},"tasks":{},"workflows":{},"media_lock":null,
        "artifacts":{(hash.clone()):1234},
        "pipelines":{"remote-only/20gb":{"model":"remote-only","runtime":"native","settings":{},"adapters":{},
        "slots":{"model":{"role":"model","repo":"demo/weights","revision":"main","path":"file.gguf","target":"file.gguf","sha256":hash}}}}
    }).to_string();
    let server = thread::spawn(move || -> io::Result<()> {
        let checksum = hex::encode(Sha256::digest(registry.as_bytes()));
        for _ in 0..2 {
            let (mut stream, _) = listener.accept()?;
            let mut lines = io::BufReader::new(&stream).lines();
            let request = lines.next().unwrap()?;
            let body = if request.contains("registry.json.sha256 ") {
                &checksum
            } else {
                &registry
            };
            for line in lines {
                if line?.is_empty() {
                    break;
                }
            }
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )?;
        }
        Ok(())
    });
    let snapshot = discover_catalog(&paths, None, &hub);
    assert_eq!(snapshot.entries[0].id, "remote-only");
    server.join().unwrap()?;
    assert_eq!(
        discover_catalog(&paths, None, &hub).entries,
        snapshot.entries
    );
    Ok(())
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
    let mut changed = hub.clone();
    changed.endpoint = "https://other.invalid".to_owned();
    assert_ne!(
        load_selected_catalog_local(&paths, None, &changed).entries,
        cached_entries
    );
    changed = hub.clone();
    changed.revision = "other".to_owned();
    assert_ne!(
        load_selected_catalog_local(&paths, None, &changed).entries,
        cached_entries
    );

    let other_hub = HubConfig::from_env(Some("org/other-catalog"), Some("main"), None, None)?;
    let other_loaded = load_selected_catalog_local(&paths, None, &other_hub);
    assert_ne!(other_loaded.entries, cached_entries);
    Ok(())
}

#[test]
fn fetch_repo_tree_requests_recursive_and_pulls_dubu_profile() -> Result<()> {
    let payload = b"DUBU_WEIGHTS_TEST";
    let sha = hex::encode(Sha256::digest(payload));
    let sha_for_tree = sha.clone();
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let addr = listener.local_addr()?;
    let endpoint = format!("http://{addr}");
    let (tx, rx) = mpsc::channel();

    thread::spawn(move || {
        for idx in 0..2 {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut reader = io::BufReader::new(stream.try_clone().expect("clone"));
                let mut first_line = String::new();
                let _ = reader.read_line(&mut first_line);
                let _ = tx.send(first_line.trim_end_matches(['\r', '\n']).to_owned());
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                }
                let resp = if idx == 0 {
                    let json = serde_json::json!([
                        {"type": "file", "path": "weights/20gb/model.dubu", "size": payload.len(), "lfs": {"oid": format!("sha256:{sha_for_tree}"), "size": payload.len()}},
                        {"type": "file", "path": "weights/28gb/model.dubu", "size": payload.len()},
                        {"type": "file", "path": "tables/engram.dubu", "size": 16}
                    ])
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
                        json.len(),
                        json
                    )
                    .into_bytes()
                } else {
                    let mut r = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                        payload.len()
                    )
                    .into_bytes();
                    r.extend_from_slice(payload);
                    r
                };
                let _ = stream.write_all(&resp);
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Write);
            }
        }
    });

    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let out = pull_model(
        &ModelSpec::HfRepo {
            repo: "dubu-stack/gemma-4-31b-it-DUBU".to_owned(),
            revision: Some("main".to_owned()),
        },
        &hub,
        &paths,
        &PullOptions {
            quant: Some("20gb".to_owned()),
            quiet: true,
            ..PullOptions::default()
        },
    )?;

    let tree_req = rx.recv_timeout(Duration::from_secs(2))?;
    assert!(
        tree_req.starts_with(
            "GET /api/models/dubu-stack/gemma-4-31b-it-DUBU/tree/main?recursive=true "
        ),
        "expected recursive=true tree query, got: {tree_req}"
    );
    let dl_req = rx.recv_timeout(Duration::from_secs(2))?;
    assert!(
        dl_req.starts_with(
            "GET /dubu-stack/gemma-4-31b-it-DUBU/resolve/main/weights/20gb/model.dubu "
        ),
        "unexpected resolve request: {dl_req}"
    );
    assert_eq!(out.id, "gemma-4-31b-it-dubu-20gb");
    assert_eq!(out.files.len(), 1);
    assert_eq!(out.files[0].name, "model.dubu");
    assert_eq!(out.files[0].sha256, sha);
    assert!(out.primary_path.is_file());
    let reg = ModelRegistry::load(&paths.registry_path)?;
    assert_eq!(
        reg.resolve_path("gemma-4-31b-it-dubu-20gb"),
        Some(out.primary_path)
    );
    Ok(())
}

#[test]
fn deepseek_tp2_includes_separate_table() -> Result<()> {
    let tree_json = serde_json::json!([
        {"type": "file", "path": "weights/200gb-2node/rank1-of-2.dubu", "size": 20},
        {"type": "file", "path": "weights/200gb-2node/rank0-of-2.dubu", "size": 10},
        {"type": "file", "path": "tables/engram/fp8/engram.dubu", "size": 30},
        {"type": "file", "path": "tables/other.dubu", "size": 5}
    ])
    .to_string();
    let (endpoint, _rx) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            tree_json.len(),
            tree_json
        )
        .into_bytes()
    });
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let client = build_http_client()?;
    let selected = select_model_from_repo(
        &client,
        &hub,
        "dubu-stack/DeepSeek-V4.1-Flash-1214-DUBU",
        "main",
        Some("200gb-2node"),
    )?;
    let paths: Vec<&str> = selected.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "weights/200gb-2node/rank0-of-2.dubu",
            "weights/200gb-2node/rank1-of-2.dubu",
            "tables/engram/fp8/engram.dubu",
        ]
    );
    Ok(())
}

#[test]
fn deepseek_uncensored_200gb_2node_includes_separate_table() -> Result<()> {
    let tree_json = serde_json::json!([
        {"type": "file", "path": "weights/200gb-2node/rank0-of-2.dubu", "size": 100},
        {"type": "file", "path": "weights/200gb-2node/rank1-of-2.dubu", "size": 100},
        {"type": "file", "path": "tables/engram/fp8/engram.dubu", "size": 50},
        {"type": "file", "path": "tables/other.dubu", "size": 5}
    ])
    .to_string();
    let (endpoint, _rx) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            tree_json.len(),
            tree_json
        )
        .into_bytes()
    });
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let client = build_http_client()?;
    let selected = select_model_from_repo(
        &client,
        &hub,
        "dubu-stack/DeepSeek-V4.1-Flash-1214-Uncensored-DUBU",
        "main",
        Some("200gb-2node"),
    )?;
    let paths: Vec<&str> = selected.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "weights/200gb-2node/rank0-of-2.dubu",
            "weights/200gb-2node/rank1-of-2.dubu",
            "tables/engram/fp8/engram.dubu",
        ]
    );
    Ok(())
}

#[test]
fn hy4_84gb_includes_separate_table() -> Result<()> {
    let tree_json = serde_json::json!([
        {"type": "file", "path": "weights/84gb/model.dubu", "size": 100},
        {"type": "file", "path": "tables/engram/q8_0/engram.dubu", "size": 50},
        {"type": "file", "path": "tables/other.dubu", "size": 5}
    ])
    .to_string();
    let (endpoint, _rx) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            tree_json.len(),
            tree_json
        )
        .into_bytes()
    });
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let client = build_http_client()?;
    let selected = select_model_from_repo(
        &client,
        &hub,
        "dubu-stack/Hy4.1-flash-DUBU",
        "main",
        Some("84gb"),
    )?;
    let paths: Vec<&str> = selected.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec!["weights/84gb/model.dubu", "tables/engram/q8_0/engram.dubu"]
    );
    Ok(())
}

#[test]
fn select_model_handles_rank_shards_engram_and_tables_only() -> Result<()> {
    let tree_json = serde_json::json!([
        {"type": "file", "path": "weights/200gb-2node/rank1-of-2.dubu", "size": 20},
        {"type": "file", "path": "weights/200gb-2node/rank0-of-2.dubu", "size": 10},
        {"type": "file", "path": "weights/200gb-2node/engram.dubu", "size": 30},
        {"type": "file", "path": "tables/other.dubu", "size": 5}
    ])
    .to_string();
    let (endpoint, _rx) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            tree_json.len(),
            tree_json
        )
        .into_bytes()
    });
    let hub = HubConfig::from_env(None, None, Some(&endpoint), None)?;
    let client = build_http_client()?;
    let selected = select_model_from_repo(&client, &hub, "dubu-stack/ds-DUBU", "main", None)?;
    let paths: Vec<&str> = selected.iter().map(|f| f.path.as_str()).collect();
    assert_eq!(
        paths,
        vec![
            "weights/200gb-2node/rank0-of-2.dubu",
            "weights/200gb-2node/rank1-of-2.dubu",
            "weights/200gb-2node/engram.dubu",
        ]
    );
    assert_eq!(
        derive_id_from_repo("dubu-stack/ds-DUBU", Some(&selected[0].path)),
        "ds-dubu-200gb-2node"
    );

    let tables_json = serde_json::json!([
        {"type": "file", "path": "tables/engram.dubu", "size": 100}
    ])
    .to_string();
    let (endpoint2, _rx2) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{}",
            tables_json.len(),
            tables_json
        )
        .into_bytes()
    });
    let hub2 = HubConfig::from_env(None, None, Some(&endpoint2), None)?;
    let err = match select_model_from_repo(&client, &hub2, "dubu-stack/ds-DUBU", "main", None) {
        Ok(_) => anyhow::bail!("expected tables-only repo error"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains("auxiliary tables"),
        "unexpected error: {err}"
    );
    Ok(())
}

#[test]
fn verify_catalog_rejects_lazy_table_without_bytes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let models_dir = tmp.path().join("catalog/models");
    fs::create_dir_all(&models_dir)?;
    let model_json = serde_json::json!({
        "schema": 2,
        "id": "lazy-test",
        "kind": "generation",
        "context": 4096,
        "variants": {
            "dubu-20gb": {
                "lazy_table": true,
                "files": [{
                    "path": "weights/20gb/model.dubu",
                    "bytes": 1024,
                    "sha256": "a".repeat(64),
                    "repo": "dubu-stack/lazy-test",
                    "revision": "b".repeat(40)
                }]
            }
        }
    });
    fs::write(
        models_dir.join("lazy-test.json"),
        serde_json::to_vec(&model_json)?,
    )?;
    let report = crate::catalog::verification::verify_catalog(tmp.path())?;
    assert!(!report.ok);
    assert!(
        report.errors.iter().any(|e| e.contains("lazy_table")),
        "expected lazy_table error, got: {:?}",
        report.errors
    );
    Ok(())
}

#[test]
fn embedded_catalog_reports_resident_size_for_qwen4() {
    let entries = load_embedded_catalog_entries();
    let qwen = entries
        .iter()
        .find(|e| e.id == "qwen4-35b-a3b")
        .expect("qwen4-35b-a3b in embedded catalog");
    let gib = qwen.approx_gib.expect("approx_gib present");
    assert!(
        (17.5..17.7).contains(&gib),
        "expected resident approx_gib ~17.6 GiB for qwen4-35b-a3b, got {gib}"
    );
}

#[test]
fn hub_diagnostics_omit_secrets() {
    let cfg = HubConfig::from_env(
        None,
        None,
        Some("https://example.org/hidden"),
        Some("fixture-only"),
    )
    .unwrap();
    let debug = format!("{cfg:?}");
    assert!(!debug.contains("fixture-only") && !debug.contains("hidden"));
    let error = HubConfig::from_env(None, None, Some("hidden"), None).unwrap_err();
    assert!(!format!("{error:#}").contains("hidden"));
}

#[test]
fn explicit_hub_request_never_substitutes_the_builtin_starter() -> Result<()> {
    let (endpoint, _requests) = spawn_once_server(|_| {
        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec()
    });
    let hub = HubConfig::from_env(
        Some("example/catalog"),
        Some("main"),
        Some(&endpoint),
        Some("fixture-only"),
    )?;
    let opts = PullOptions {
        from_hub: true,
        ..Default::default()
    };
    let err = download::resolve_alias_entry(DEFAULT_STARTER_MODEL, &Paths::resolve(), &hub, &opts)
        .unwrap_err();
    assert!(err.to_string().contains("fetch requested Hub catalog"));
    Ok(())
}

#[test]
fn alias_resolution_falls_back_to_bundled_models_when_remote_catalog_is_partial() -> Result<()> {
    let body = serde_json::json!({
        "schema": 2,
        "entries": [{
            "id": "remote-only",
            "kind": "generation",
            "source": "hf:example/remote-only",
            "files": [{ "path": "remote-only.gguf" }]
        }]
    })
    .to_string();
    let (endpoint, _requests) = spawn_once_server(move |_| {
        format!(
            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    });
    let tmp = tempfile::tempdir()?;
    let paths = Paths::from_home(tmp.path().to_path_buf());
    let hub = HubConfig::from_env(Some("example/partial"), Some("main"), Some(&endpoint), None)?;
    let opts = PullOptions::default();

    let emb = download::resolve_alias_entry("qwen3-embedding-0.6b", &paths, &hub, &opts)?;
    assert_eq!(emb.id, "qwen3-embedding-0.6b");
    assert_eq!(emb.kind, "embedding");

    // Subsequent calls reuse the cached partial remote catalog and must still resolve all bundled aliases.
    for id in [
        "qwen3-0.6b",
        "qwen3-embedding-0.6b",
        "qwen3-embedding-4b",
        "qwen3-embedding-8b",
        "gemma-4-31b-uncensored",
        "ling-3-3-flash",
    ] {
        let resolved = download::resolve_alias_entry(id, &paths, &hub, &opts)?;
        assert_eq!(resolved.id, id);
    }
    Ok(())
}

#[test]
fn merge_catalog_entry_rejects_overflowing_totals() {
    let mut by_id = std::collections::BTreeMap::new();
    let valid = CatalogModelEntry {
        id: "demo".to_owned(),
        kind: "generation".to_owned(),
        context: None,
        approx_gib: Some(1.0),
        source: "valid".to_owned(),
        files: vec![CatalogFileSpec {
            path: "a.gguf".to_owned(),
            bytes: Some(100),
            sha256: None,
            repo: Some("org/repo".to_owned()),
            revision: None,
            source_path: None,
        }],
    };
    let overflow = CatalogModelEntry {
        id: "demo".to_owned(),
        kind: "generation".to_owned(),
        context: None,
        approx_gib: None,
        source: "overflow".to_owned(),
        files: vec![
            CatalogFileSpec {
                path: "a.gguf".to_owned(),
                bytes: Some(u64::MAX),
                sha256: None,
                repo: Some("org/repo".to_owned()),
                revision: None,
                source_path: None,
            },
            CatalogFileSpec {
                path: "b.gguf".to_owned(),
                bytes: Some(1),
                sha256: None,
                repo: Some("org/repo".to_owned()),
                revision: None,
                source_path: None,
            },
        ],
    };

    catalog::merge_catalog_entry(&mut by_id, valid.clone());
    catalog::merge_catalog_entry(&mut by_id, overflow.clone());
    assert_eq!(by_id["demo"].source, "valid");

    by_id.clear();
    catalog::merge_catalog_entry(&mut by_id, overflow);
    catalog::merge_catalog_entry(&mut by_id, valid);
    assert_eq!(by_id["demo"].source, "valid");
}

#[test]
fn try_parse_catalog_manifest_bytes_reports_malformed_and_overflow() {
    let err = catalog::try_parse_catalog_manifest_bytes(b"{", "broken.json").unwrap_err();
    assert!(
        err.to_string().contains("broken.json"),
        "expected source label in error: {err:#}"
    );

    let overflow_json = format!(
        r#"{{"models":[{{"id":"big","files":[{{"path":"a.gguf","bytes":{}}},{{"path":"b.gguf","bytes":1}}]}}]}}"#,
        u64::MAX
    );
    let err = catalog::try_parse_catalog_manifest_bytes(overflow_json.as_bytes(), "overflow.json")
        .unwrap_err();
    assert!(
        err.to_string().contains("overflow"),
        "expected overflow error: {err:#}"
    );
}

#[test]
fn registry_remove_keeps_entry_on_partial_failure() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let model_dir = tmp.path().join("demo");
    fs::create_dir_all(&model_dir)?;
    let ok_file = model_dir.join("part1.gguf");
    fs::write(&ok_file, b"ok")?;
    // A directory path cannot be removed with `fs::remove_file`, simulating a
    // deterministic deletion failure on the second entry.
    let bad_file = model_dir.join("part2-dir");
    fs::create_dir_all(&bad_file)?;

    let mut reg = ModelRegistry::default();
    reg.upsert(InstalledModel {
        id: "demo".to_owned(),
        repo: "org/repo".to_owned(),
        revision: "main".to_owned(),
        files: vec![
            InstalledFile {
                name: "part1.gguf".to_owned(),
                path: ok_file.clone(),
                bytes: 2,
                sha256: "00".to_owned(),
            },
            InstalledFile {
                name: "part2-dir".to_owned(),
                path: bad_file.clone(),
                bytes: 0,
                sha256: "00".to_owned(),
            },
        ],
        primary_path: ok_file.clone(),
        total_bytes: 2,
        context: None,
        installed_at_unix: 0,
    });

    let err = reg.remove("demo", true).unwrap_err();
    assert!(err.to_string().contains("failed to remove model 'demo'"));
    assert!(reg.get("demo").is_some(), "entry must remain for retry");
    assert!(!ok_file.exists(), "removable files should still be deleted");

    fs::remove_dir(&bad_file)?;
    assert!(reg.remove("demo", true)?.is_some());
    assert!(reg.get("demo").is_none());
    Ok(())
}

#[test]
fn verify_catalog_rejects_overflowing_variant_bytes() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let models = tmp.path().join("catalog/models");
    fs::create_dir_all(&models)?;
    let doc = serde_json::json!({
        "schema": 2,
        "id": "overflow-model",
        "kind": "generation",
        "context": 4096,
        "default_variant": "v1",
        "variants": {
            "v1": {
                "files": [
                    {
                        "path": "a.gguf",
                        "bytes": u64::MAX,
                        "sha256": "a".repeat(64),
                        "repo": "dubu-stack/overflow-model",
                        "revision": "b".repeat(40)
                    },
                    {
                        "path": "b.gguf",
                        "bytes": 1,
                        "sha256": "c".repeat(64),
                        "repo": "dubu-stack/overflow-model",
                        "revision": "b".repeat(40)
                    }
                ]
            }
        }
    });
    fs::write(
        models.join("overflow-model.json"),
        serde_json::to_vec(&doc)?,
    )?;
    let report = crate::catalog::verification::verify_catalog(tmp.path())?;
    assert!(!report.ok);
    assert!(
        report
            .errors
            .iter()
            .any(|e| e.contains("byte total overflow")),
        "expected overflow error, got: {:?}",
        report.errors
    );
    Ok(())
}
