use super::*;
use crate::parsing::{find_stop_match, safe_char_split};

#[test]
fn parse_minimax_think_tool_calls_and_sse_streaming() {
    let raw = "<mm:think>Step 1: check config</mm:think>\n\nHello!\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Seoul</parameter>\n<parameter name=\"days\">2</parameter>\n</invoke>\n</minimax:tool_call>DONE_STOP trailing";
    let (trimmed, hit) = apply_stop_strings(raw, &["DONE_STOP".into()]);
    assert!(hit);
    assert!(!trimmed.contains("trailing"));
    let parsed = parse_minimax_output(&trimmed);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Step 1: check config")
    );
    assert_eq!(parsed.content, "Hello!");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    let mut sse = SseStreamParser::new(vec!["STOP".into()]);
    let mut r_all = String::new();
    let mut c_all = String::new();
    let mut stopped = false;
    for chunk in [
        "<mm:th",
        "ink>re",
        "ason</mm:t",
        "hink>ans",
        "wer ST",
        "OPxx",
    ] {
        let (r, c, hit_s) = sse.push(chunk, false);
        r_all.push_str(&r);
        c_all.push_str(&c);
        if hit_s {
            stopped = true;
            break;
        }
    }
    assert!(stopped);
    assert_eq!(r_all, "reason");
    assert_eq!(c_all, "answer ");
}

#[test]
fn find_stop_match_picks_earliest_and_safe_char_split_stays_utf8() {
    let stops = vec!["STOP".to_string(), "TOP".to_string()];
    assert_eq!(
        find_stop_match("answer STOP TOP", &stops).map(|(pos, _)| pos),
        Some(7)
    );
    let text = "안녕";
    assert_eq!(safe_char_split(text, 4), 3);
    assert_eq!(safe_char_split(text, 100), text.len());
}

#[test]
fn parse_minimax_output_extracts_ernie_think() {
    let raw = "<ernie:think>Let's compute 180 / 2.5 = 72.</ernie:think>The speed is 72 km/h.";
    let parsed = parse_minimax_output(raw);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("Let's compute 180 / 2.5 = 72.")
    );
    assert_eq!(parsed.content, "The speed is 72 km/h.");
    assert!(parsed.tool_calls.is_empty());
}

#[test]
fn sse_parser_handles_mixed_think_tag_ordering_and_partial_flush() {
    for input in [
        "<think>first</think> mid <mm:think>second</mm:think> answer",
        "<mm:think>first</mm:think> mid <think>second</think> answer",
    ] {
        let mut sse = SseStreamParser::new(vec![]);
        let mut reasoning = String::new();
        let mut content = String::new();
        for chunk in input.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            let (r, c, hit) = sse.push(s, false);
            assert!(!hit);
            reasoning.push_str(&r);
            content.push_str(&c);
        }
        let (r, c, hit) = sse.push("", true);
        assert!(!hit);
        reasoning.push_str(&r);
        content.push_str(&c);
        assert_eq!(reasoning, "firstsecond", "input={input}");
        assert_eq!(content, " mid  answer", "input={input}");
    }

    let mut sse = SseStreamParser::new(vec![]);
    let (r1, c1, _) = sse.push("hello world, partial <", false);
    assert!(r1.is_empty());
    let (r2, c2, _) = sse.push("", true);
    assert!(r2.is_empty());
    assert_eq!(format!("{c1}{c2}"), "hello world, partial <");
}

#[test]
fn parse_assistant_output_handles_all_five_reasoning_formats() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    // Qwen4 / DeepSeek V4.1 (starts inside <think>)
    let q = parse_assistant_output("2+2=4</think>4", true);
    assert_eq!(q.reasoning_content.as_deref(), Some("2+2=4"));
    assert_eq!(q.content, "4");

    // Truncated inside think block
    let t = parse_assistant_output("still thinking...", true);
    assert_eq!(t.reasoning_content.as_deref(), Some("still thinking..."));
    assert_eq!(t.content, "");

    // NemoChonk [THINK]...[/THINK]
    let n = parse_assistant_output("[THINK]step 1[/THINK]Paris", false);
    assert_eq!(n.reasoning_content.as_deref(), Some("step 1"));
    assert_eq!(n.content, "Paris");

    // Gemma 4 <|channel>thought\n...<channel|>
    let g = parse_assistant_output("<|channel>thought\ncheck math<channel|>18", false);
    assert_eq!(g.reasoning_content.as_deref(), Some("check math"));
    assert_eq!(g.content, "18");

    // Muse-Glimmer to=self + to=user
    let m = parse_assistant_output(
        " to=self<|message|>16-3-4=9, 9*2=18<|eom|><|start|>assistant to=user<|message|>18<|eot|>",
        false,
    );
    assert_eq!(m.reasoning_content.as_deref(), Some("16-3-4=9, 9*2=18"));
    assert_eq!(m.content, "18");

    // Muse-Glimmer direct to=user (complete and streaming)
    let m2 = parse_assistant_output(" to=user<|message|>Paris<|eot|>", false);
    assert_eq!(m2.reasoning_content, None);
    assert_eq!(m2.content, "Paris");
    let mut sp_muse = SseStreamParser::new_with_think(vec!["<|eot|>".to_owned()], false);
    let (mr1, mc1, _) = sp_muse.push(" to=user<|message|>", false);
    let (mr2, mc2, _) = sp_muse.push("4<|eot|>", true);
    assert_eq!(format!("{mr1}{mr2}"), "");
    assert_eq!(format!("{mc1}{mc2}"), "4");

    // Streaming parser starts_in_think and [THINK]
    let mut sp = SseStreamParser::new_with_think(vec![], true);
    let (r1, c1, _) = sp.push("abc", false);
    let (r2, c2, _) = sp.push("</think>done", true);
    assert_eq!(format!("{r1}{r2}"), "abc");
    assert_eq!(format!("{c1}{c2}"), "done");

    let mut sp2 = SseStreamParser::new_with_think(vec![], false);
    let (r1, c1, _) = sp2.push("<|channel>thought\nhmm<channel|>ok", true);
    assert_eq!(r1, "hmm");
    assert_eq!(c1, "ok");

    // Trailing special stop tokens stripped when decoded with skip_special=false
    let q_stop = parse_assistant_output("2+2=4</think>4<|im_end|>", true);
    assert_eq!(q_stop.reasoning_content.as_deref(), Some("2+2=4"));
    assert_eq!(q_stop.content, "4");

    let g_stop = parse_assistant_output("<|channel>thought\nplan<channel|>Paris<turn|>", false);
    assert_eq!(g_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(g_stop.content, "Paris");

    let n_stop = parse_assistant_output("[THINK]plan[/THINK]Paris</s>", false);
    assert_eq!(n_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(n_stop.content, "Paris");

    let d_stop = parse_assistant_output("plan</think>Paris<｜end▁of▁sentence｜>", true);
    assert_eq!(d_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(d_stop.content, "Paris");

    let m_stop = parse_assistant_output(
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>Paris<|eot|><|end_of_text|>",
        false,
    );
    assert_eq!(m_stop.reasoning_content.as_deref(), Some("plan"));
    assert_eq!(m_stop.content, "Paris");
}

#[test]
fn streaming_reasoning_handles_split_channels() {
    use super::parsing::SseStreamParser;
    for input in [
        " to=self<|message|>plan<|eom|><|start|>assistant to=user<|message|>answer",
        "<think>plan</think>answer",
        "[THINK]plan[/THINK]answer",
    ] {
        let mut parser = SseStreamParser::new(vec![]);
        let mut thought = String::new();
        let mut answer = String::new();
        for piece in input.chars().map(|c| c.to_string()).chain([String::new()]) {
            let (r, c, _) = parser.push(&piece, piece.is_empty());
            thought.push_str(&r);
            answer.push_str(&c);
        }
        assert_eq!(thought, "plan");
        assert_eq!(answer, "answer");
    }
}

#[test]
fn hy4_1_flash_parsing_streaming_and_reasoning_effort() {
    use crate::handlers::resolve_request_reasoning;
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    // starts_in_think=true with Hy4.1 closing tag, tool call block, and EOS token
    let raw = "check weather</think:opensource>Calling tool.\n<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Seoul</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>2</arg_value:opensource></tool_call:opensource></tool_calls:opensource><｜hy_end:opensource｜>";
    let parsed = parse_assistant_output(raw, true);
    assert_eq!(parsed.reasoning_content.as_deref(), Some("check weather"));
    assert_eq!(parsed.content, "Calling tool.");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["id"], "call_hy4_0");
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    // Explicit <think:opensource>...</think:opensource> with starts_in_think=false
    let p2 = parse_assistant_output(
        "<think:opensource>step</think:opensource>done<｜hy_EOT｜>",
        false,
    );
    assert_eq!(p2.reasoning_content.as_deref(), Some("step"));
    assert_eq!(p2.content, "done");
    assert!(p2.tool_calls.is_empty());

    // Streaming split across </think:opensource>
    let mut sp = SseStreamParser::new_with_think(vec![], true);
    let mut thought = String::new();
    let mut answer = String::new();
    for piece in ["plan", "</think:", "opensource>", "answer", ""] {
        let (r, c, _) = sp.push(piece, piece.is_empty());
        thought.push_str(&r);
        answer.push_str(&c);
    }
    assert_eq!(thought, "plan");
    assert_eq!(answer, "answer");

    // reasoning_effort resolution via chat_template_kwargs and top-level field
    assert!(!resolve_request_reasoning(
        true,
        None,
        Some(&json!({"reasoning_effort": "no_think"}))
    ));
    assert!(resolve_request_reasoning(
        false,
        None,
        Some(&json!({"reasoning_effort": "high"}))
    ));
    assert!(!resolve_request_reasoning(true, Some("no_think"), None));
    assert!(!resolve_request_reasoning(true, Some("off"), None));
    assert!(resolve_request_reasoning(false, Some("high"), None));
}

#[test]
fn all_seven_tool_call_families_parse_and_stream() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    let cases: &[(&str, &str, &str, &str)] = &[
        (
            "minimax",
            "<minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Seoul</parameter></invoke></minimax:tool_call>",
            "get_weather",
            "Seoul",
        ),
        (
            "hy4",
            "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Seoul</arg_value:opensource></tool_call:opensource></tool_calls:opensource>",
            "get_weather",
            "Seoul",
        ),
        (
            "qwen",
            "Sure.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>",
            "get_weather",
            "Seoul",
        ),
        (
            "llama3",
            "<|python_tag|>{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Seoul\"}}<|eom_id|>",
            "get_weather",
            "Seoul",
        ),
        (
            "mistral",
            "[TOOL_CALLS][{\"id\":\"c1\",\"name\":\"get_weather\",\"arguments\":{\"city\":\"Seoul\"}}]</s>",
            "get_weather",
            "Seoul",
        ),
        (
            "deepseek",
            "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\":\"Seoul\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
            "get_weather",
            "Seoul",
        ),
        (
            "gemma4",
            "<|tool_call>call:get_weather{city:<|\"|>Seoul<|\"|>,days:2}<tool_call|>",
            "get_weather",
            "Seoul",
        ),
    ];

    for &(family, raw, expected_name, expected_city) in cases {
        let parsed = parse_assistant_output(raw, false);
        assert_eq!(parsed.tool_calls.len(), 1, "family={family} raw={raw}");
        assert_eq!(
            parsed.tool_calls[0]["function"]["name"], expected_name,
            "family={family}"
        );
        let args: Value = serde_json::from_str(
            parsed.tool_calls[0]["function"]["arguments"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(args["city"], expected_city, "family={family}");

        // Stream character-by-character and ensure zero raw tag leakage + tool delta emission.
        let mut sp = SseStreamParser::new(vec![]);
        let mut visible = String::new();
        let mut deltas = Vec::new();
        let chars: Vec<String> = raw.chars().map(|c| c.to_string()).collect();
        for ch in chars {
            let step = sp.push_step(&ch, false);
            visible.push_str(&step.content);
            deltas.extend(step.tool_deltas);
        }
        let tail = sp.push_step("", true);
        visible.push_str(&tail.content);
        deltas.extend(tail.tool_deltas);
        assert_eq!(deltas.len(), 1, "stream family={family} visible={visible}");
        assert_eq!(deltas[0].name, expected_name, "stream family={family}");
        assert!(
            !visible.contains('<') && !visible.contains("[TOOL_CALLS]"),
            "leaked tag for {family}: {visible}"
        );
    }
}

#[test]
fn utf8_stream_guard_handles_split_multibyte_sequences() {
    use crate::tool_parsers::Utf8StreamGuard;

    let sample = "안녕世界🦀!";
    let bytes = sample.as_bytes();
    let mut guard = Utf8StreamGuard::default();
    let mut out = String::new();
    for b in bytes {
        out.push_str(&guard.push_bytes(std::slice::from_ref(b), false));
    }
    out.push_str(&guard.push_bytes(&[], true));
    assert_eq!(out, sample);
    assert!(!out.contains('\u{FFFD}'));
}

#[test]
fn response_format_validation_and_tool_prompt_injection() {
    use crate::tool_parsers::{
        build_tool_prompt_instruction, normalize_tools, validate_response_format,
    };

    assert!(validate_response_format(None).unwrap().is_none());
    assert!(
        validate_response_format(Some(&json!({"type": "text"})))
            .unwrap()
            .is_none()
    );
    assert!(
        validate_response_format(Some(&json!({"type": "json_object"})))
            .unwrap()
            .is_some()
    );
    assert!(
        validate_response_format(Some(&json!({
            "type": "json_schema",
            "json_schema": {"name": "user", "schema": {"type": "object"}}
        })))
        .unwrap()
        .is_some()
    );
    assert!(validate_response_format(Some(&json!({"type": "json_schema"}))).is_err());
    assert!(validate_response_format(Some(&json!({"type": "bogus"}))).is_err());

    let tools = normalize_tools(Some(&[json!({
        "type": "function",
        "function": {"name": "ping", "description": "pong", "parameters": {"type": "object"}}
    })]));
    let instr = build_tool_prompt_instruction(
        &tools,
        Some(&json!({"type": "function", "function": {"name": "ping"}})),
        Some(false),
    )
    .unwrap();
    assert!(instr.contains("ping"));
    assert!(instr.contains("at most one tool call"));
    assert!(build_tool_prompt_instruction(&tools, Some(&json!("none")), None).is_none());
}

#[test]
fn ling3_parsing_streaming_and_xml_tool_calls() {
    use crate::parsing::{SseStreamParser, parse_assistant_output};

    let raw = "checking weather</think>Calling now.\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Seoul</arg_value>\n<arg_key>days</arg_key>\n<arg_value>2</arg_value>\n</tool_call><|role_end|>";
    let parsed = parse_assistant_output(raw, true);
    assert_eq!(
        parsed.reasoning_content.as_deref(),
        Some("checking weather")
    );
    assert_eq!(parsed.content, "Calling now.");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0]["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(
        parsed.tool_calls[0]["function"]["arguments"]
            .as_str()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(args["city"], "Seoul");
    assert_eq!(args["days"], 2);

    // Explicit <think>...</think> with starts_in_think=false and <|role_end|> suffix
    let p2 = parse_assistant_output("<think>2+2</think>4<|role_end|>", false);
    assert_eq!(p2.reasoning_content.as_deref(), Some("2+2"));
    assert_eq!(p2.content, "4");
    assert!(p2.tool_calls.is_empty());

    // Streaming split across </think> and <|role_end|> stop string
    let mut sp = SseStreamParser::new_with_think(vec!["<|role_end|>".into()], true);
    let mut thought = String::new();
    let mut answer = String::new();
    for piece in [
        "step ", "one", "</th", "ink>", "done", "<|role_", "end|>", "",
    ] {
        let (r, c, _) = sp.push(piece, piece.is_empty());
        thought.push_str(&r);
        answer.push_str(&c);
    }
    assert_eq!(thought, "step one");
    assert_eq!(answer, "done");

    for marker in [
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "</think>",
    ] {
        assert!(
            sp.is_channel_marker(marker),
            "expected is_channel_marker({marker:?}) to be true"
        );
    }
}
