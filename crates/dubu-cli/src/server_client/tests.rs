use super::sse::parse_sse_data_line;
use super::*;

#[test]
fn resolves_explicit_server_url_without_trailing_slash() {
    assert_eq!(
        resolve_server_url(Some("http://127.0.0.1:13828/"), "http://elsewhere"),
        "http://127.0.0.1:13828"
    );
}

#[test]
fn profile_credentials_stay_at_the_configured_origin() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let key = dir.path().join("test.key");
    std::fs::write(&key, "test-only")?;
    let file = dir.path().join("custom.toml");
    std::fs::write(
        &file,
        "setup_version=1\n[server]\nhost='127.0.0.1'\nport=23456\n",
    )?;
    let sets = vec![
        format!("server.api_key_file={}", key.display()),
        "server.port=23457".into(),
    ];
    let (_, local) = configured_client(Some("http://127.0.0.1:23457"), Some(&file), &sets)?;
    let (_, other) = configured_client(Some("http://127.0.0.1:23458"), Some(&file), &sets)?;
    if env_key("DUBU_API_KEY").is_none() {
        assert!(local.api_key.as_deref() == Some("test-only"));
        assert!(other.api_key.is_none());
    }
    Ok(())
}

#[test]
fn parses_openai_sse_lines_and_usage_timings() {
    let keepalive = parse_sse_data_line(": keepalive");
    assert!(!keepalive.done && keepalive.reasoning.is_none() && keepalive.content.is_none());
    assert!(parse_sse_data_line("data: [DONE]").done);
    let r = parse_sse_data_line(r#"data: {"choices":[{"delta":{"reasoning_content":"think"}}]}"#);
    assert_eq!(r.reasoning.as_deref(), Some("think"));
    assert_eq!(r.content, None);
    let c = parse_sse_data_line(r#"data: {"choices":[{"delta":{"content":"hello"}}]}"#);
    assert_eq!(c.content.as_deref(), Some("hello"));
    let empty = parse_sse_data_line(r#"data: {"choices":[{"delta":{}}]}"#);
    assert!(!empty.done && empty.reasoning.is_none() && empty.content.is_none());

    let usage_line = parse_sse_data_line(
        r#"data: {"choices":[],"usage":{"prompt_tokens":120,"completion_tokens":40,"prompt_tokens_details":{"cached_tokens":96}},"dubu_stats":{"ttft_ms":85.4,"decode_tok_s":62.5,"prefill_tok_s":410.0}}"#,
    );
    let u = usage_line.usage.expect("expected usage");
    assert_eq!(u.prompt_tokens, 120);
    assert_eq!(u.completion_tokens, 40);
    assert_eq!(u.cached_tokens, 96);
    assert_eq!(u.ttft_ms, Some(85.4));
    assert_eq!(u.decode_tok_s, Some(62.5));
    assert_eq!(u.prefill_tok_s, Some(410.0));

    let formatted = format_turn_stats(40, 640, Some(&u));
    assert_eq!(
        formatted,
        "40 tok · 640 ms · 62.5 tok/s · TTFT 85 ms · cached 96"
    );
    assert_eq!(
        format_turn_stats(5, 500, None),
        "5 chunks · 500 ms · 10.0 tok/s"
    );
}

#[test]
fn drains_sse_lines_with_crlf_and_unterminated_tail() {
    let mut buf =
        b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\r\n: keepalive\ndata: [DONE]"
            .to_vec();
    let mut content = String::new();
    let mut done = false;
    parse_sse_buffer_lines(&mut buf, |parsed| {
        if let Some(text) = parsed.content {
            content.push_str(&text);
        }
        done |= parsed.done;
    });
    assert_eq!(content, "a");
    assert!(!done, "unterminated final line must stay buffered");
    assert_eq!(buf, b"data: [DONE]");
    parse_sse_buffer_tail(&mut buf, |parsed| done |= parsed.done);
    assert!(done);
    assert!(buf.is_empty());
}

#[test]
fn parses_keep_alive_and_builds_power_user_payload() -> Result<()> {
    assert_eq!(parse_keep_alive_secs("300")?, 300);
    assert_eq!(parse_keep_alive_secs("5m")?, 300);
    assert_eq!(parse_keep_alive_secs("2h")?, 7200);
    assert_eq!(parse_keep_alive_secs("45s")?, 45);
    assert_eq!(parse_keep_alive_secs("0")?, 0);
    assert_eq!(parse_keep_alive_secs("-1")?, -1);
    assert!(parse_keep_alive_secs("-5").is_err());
    assert!(parse_keep_alive_secs("bogus").is_err());

    let rf = load_response_format(r#"{"type":"object","properties":{"ok":{"type":"boolean"}}}"#)?;
    assert_eq!(rf["type"], "json_schema");
    let opts = ChatRequestOptions {
        temperature: 0.4,
        min_p: Some(0.05),
        dry_multiplier: Some(0.8),
        rep_penalty: Some(1.1),
        reasoning_effort: Some("medium".into()),
        response_format: Some(rf),
        grammar: Some("root ::= \"ok\"".into()),
        keep_alive: Some("5m".into()),
        ..ChatRequestOptions::default()
    };
    let payload = ServerClient::build_chat_payload(
        "m1",
        &[ChatTurn {
            role: "user".into(),
            content: "hi".into(),
        }],
        &opts,
    );
    assert_eq!(payload["stream_options"]["include_usage"], true);
    assert_eq!(payload["reasoning_effort"], "medium");
    assert_eq!(payload["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(payload["dry_multiplier"], json!(0.8f32));
    assert_eq!(payload["repetition_penalty"], json!(1.1f32));
    assert_eq!(payload["keep_alive"], "5m");
    Ok(())
}
