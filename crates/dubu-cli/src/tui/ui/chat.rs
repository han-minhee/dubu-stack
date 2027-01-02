use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, Wrap};
use unicode_width::UnicodeWidthStr;

use crate::tui::state::{AppState, InputMode};
use crate::tui::theme;
use crate::tui::ui::{spinner, wrapped_line_count};

pub(super) fn render(frame: &mut Frame, app: &AppState, area: Rect) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(3)])
        .split(area);

    let model_label = app.chat_model.as_deref().unwrap_or("none");
    let think_tag = match app.chat_reasoning {
        Some(true) => " · think:on",
        Some(false) => " · think:off",
        None => "",
    };
    let kv_tag = app
        .kv_cache_usage()
        .filter(|_| area.width >= 68)
        .map(|(u, m)| format!(" · KV {:.0}%", (u as f64 / m as f64) * 100.0))
        .unwrap_or_default();
    let scroll_tag = if app.chat_scroll_from_bottom > 0 {
        if app.chat_streaming {
            " · ↓ new".to_owned()
        } else {
            format!(" · ↑{}", app.chat_scroll_from_bottom)
        }
    } else {
        String::new()
    };
    let stats_tag = app
        .last_chat_stats
        .as_deref()
        .filter(|_| area.width >= 90)
        .map(|s| format!(" · {s}"))
        .unwrap_or_default();
    let title = format!(" Chat · {model_label}{think_tag}{kv_tag}{scroll_tag}{stats_tag} ");

    let transcript_lines: Vec<Line> = if app.chat_messages.is_empty() {
        if !app.server.reachable {
            vec![
                Line::from(Span::styled(
                    if app.managed_server_pid.is_some() {
                        format!("{} Starting local server…", spinner(app.tick))
                    } else {
                        "No Dubu server is running.".to_owned()
                    },
                    theme::badge_warn(),
                )),
                Line::raw(""),
                Line::from(vec![
                    Span::styled("Press ", theme::label()),
                    Span::styled("Esc", theme::key_hint()),
                    Span::styled(" then ", theme::label()),
                    Span::styled("s", theme::key_hint()),
                    Span::styled(" to launch locally, or run `dubu serve`.", theme::label()),
                ]),
            ]
        } else {
            vec![
                Line::from(vec![
                    Span::styled("Connected to ", theme::label()),
                    Span::styled(&app.server.url, theme::value()),
                    Span::styled(". Type a message and press ", theme::label()),
                    Span::styled("Enter", theme::key_hint()),
                    Span::styled(".", theme::label()),
                ]),
                Line::from(Span::styled(
                    "Slash: /think on|off|auto · /model [id] · /clear · /help",
                    theme::label(),
                )),
            ]
        }
    } else {
        let mut lines = Vec::new();
        for msg in &app.chat_messages {
            let (role_span, bar_style) = if msg.role == "user" {
                (
                    Span::styled("You", theme::title()),
                    Style::default().fg(theme::ACCENT),
                )
            } else if msg.is_error {
                (
                    Span::styled("Error", theme::badge_err()),
                    Style::default().fg(theme::ERROR),
                )
            } else {
                (
                    Span::styled("Dubu", theme::badge_ok()),
                    Style::default().fg(theme::OK),
                )
            };
            lines.push(Line::from(vec![Span::styled("│ ", bar_style), role_span]));
            if !msg.reasoning.is_empty() {
                if app.show_reasoning {
                    for rline in msg.reasoning.lines() {
                        lines.push(Line::from(vec![
                            Span::styled("│ ", theme::label()),
                            Span::styled(rline, theme::reasoning()),
                        ]));
                    }
                } else {
                    lines.push(Line::from(vec![
                        Span::styled("│ ", theme::label()),
                        Span::styled(
                            format!("… reasoning hidden ({} chars, h)", msg.reasoning.len()),
                            theme::reasoning(),
                        ),
                    ]));
                }
            }
            let content_style = if msg.is_error {
                theme::badge_err()
            } else {
                theme::value()
            };
            for cline in msg.content.lines() {
                lines.push(Line::from(vec![
                    Span::styled("│ ", bar_style),
                    Span::styled(cline, content_style),
                ]));
            }
            if msg.content.is_empty() && app.chat_streaming && msg.role == "assistant" {
                lines.push(Line::from(vec![
                    Span::styled("│ ", bar_style),
                    Span::styled(spinner(app.tick), theme::badge_warn()),
                ]));
            }
            if let Some(ref meta) = msg.meta {
                lines.push(Line::from(vec![
                    Span::styled("  ", theme::label()),
                    Span::styled(meta.as_str(), theme::label()),
                ]));
            }
            lines.push(Line::raw(""));
        }
        lines
    };

    let transcript_block = theme::rounded_block(title, false);
    let inner = transcript_block.inner(chunks[0]);
    let total_lines = wrapped_line_count(&transcript_lines, inner.width);
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let scroll_y = max_scroll
        .saturating_sub(usize::from(app.chat_scroll_from_bottom))
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(
        Paragraph::new(transcript_lines)
            .wrap(Wrap { trim: false })
            .block(transcript_block)
            .scroll((scroll_y, 0)),
        chunks[0],
    );
    if max_scroll > 0 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(usize::from(scroll_y));
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight),
            chunks[0],
            &mut sb_state,
        );
    }

    let input_focused = app.input_mode == InputMode::ChatInput;
    let input_title = if app.chat_streaming {
        let elapsed_s = app
            .chat_stream_start_tick
            .map(|t| app.tick.saturating_sub(t) as f64 * 0.25)
            .unwrap_or(0.0);
        format!(
            " {} Streaming ({elapsed_s:.1}s)… (Esc cancel) ",
            spinner(app.tick)
        )
    } else {
        " Prompt ".to_owned()
    };
    let input_block = theme::rounded_block(input_title, input_focused);
    let input_inner_w = usize::from(input_block.inner(chunks[1]).width).max(4);
    let prompt_text = if input_focused {
        let byte_idx = app.chat_cursor_byte();
        let before = &app.chat_input[..byte_idx];
        let after = &app.chat_input[byte_idx..];
        let prefix = "> ";
        let before_w = UnicodeWidthStr::width(before);
        let avail = input_inner_w.saturating_sub(prefix.len() + 1);
        if before_w <= avail {
            format!("{prefix}{before}▏{after}")
        } else {
            let mut drop_w = before_w.saturating_sub(avail);
            let mut slice_start = 0usize;
            for (idx, ch) in before.char_indices() {
                if drop_w == 0 {
                    slice_start = idx;
                    break;
                }
                let cw = UnicodeWidthStr::width(ch.encode_utf8(&mut [0u8; 4]) as &str);
                drop_w = drop_w.saturating_sub(cw);
                slice_start = idx + ch.len_utf8();
            }
            format!("{prefix}{}▏{after}", &before[slice_start..])
        }
    } else if app.chat_input.is_empty() {
        "Press i or Enter to type a message…".to_owned()
    } else {
        format!("> {}", app.chat_input)
    };
    frame.render_widget(
        Paragraph::new(prompt_text)
            .style(if input_focused {
                theme::value()
            } else {
                theme::label()
            })
            .block(input_block),
        chunks[1],
    );
}
