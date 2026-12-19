use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Row, Scrollbar, ScrollbarOrientation,
    ScrollbarState, Table, TableState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::fit::FitVerdict;
use crate::output;
use crate::tui::state::{AppState, InputMode, ModelPrimaryAction, Tab};
use crate::tui::theme;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

fn spinner(tick: u64) -> &'static str {
    SPINNER[(tick as usize) % SPINNER.len()]
}

fn wrapped_line_count(lines: &[Line<'_>], max_width: u16) -> usize {
    let width = usize::from(max_width).max(1);
    let mut total = 0usize;
    for line in lines {
        let mut text = String::new();
        for span in &line.spans {
            text.push_str(span.content.as_ref());
        }
        let line_w = UnicodeWidthStr::width(text.as_str());
        if line_w <= width {
            total += 1;
            continue;
        }
        let mut col = 0usize;
        let mut rows = 1usize;
        for word in text.split_inclusive(' ') {
            let ww = UnicodeWidthStr::width(word);
            if col == 0 {
                if ww > width {
                    rows += ww.saturating_sub(1) / width;
                    col = ((ww.saturating_sub(1)) % width) + 1;
                } else {
                    col = ww;
                }
            } else if col + ww <= width {
                col += ww;
            } else {
                rows += 1;
                let trimmed = word.trim_start();
                let tw = UnicodeWidthStr::width(trimmed);
                if tw > width {
                    rows += tw.saturating_sub(1) / width;
                    col = ((tw.saturating_sub(1)) % width) + 1;
                } else {
                    col = tw;
                }
            }
        }
        total += rows;
    }
    total
}

pub(crate) fn render(frame: &mut Frame, app: &AppState) {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(2),
            Constraint::Min(8),
            Constraint::Length(1),
        ])
        .split(frame.area());

    render_header(frame, app, root[0]);
    match app.tab {
        Tab::Overview => render_overview(frame, app, root[1]),
        Tab::Models => render_models(frame, app, root[1]),
        Tab::Chat => render_chat(frame, app, root[1]),
        Tab::Hardware => render_sections_view(
            frame,
            &app.hardware_sections,
            "Hardware",
            app.hardware_scroll,
            root[1],
        ),
        Tab::Config => render_sections_view(
            frame,
            &app.stack_summary,
            "Configuration",
            app.config_scroll,
            root[1],
        ),
    }
    render_footer(frame, app, root[2]);

    if app.show_help {
        render_help_modal(frame, app.help_scroll);
    }
}

fn render_header(frame: &mut Frame, app: &AppState, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .split(area);

    let (badge_text, badge_style) = if app.server.reachable && app.server.healthy {
        let short_url = if area.width < 88 {
            app.server
                .url
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .to_owned()
        } else {
            app.server.url.clone()
        };
        (format!(" ● Live {short_url} "), theme::badge_ok())
    } else if app.server.reachable {
        (" ● Degraded ".to_owned(), theme::badge_warn())
    } else if app.managed_server_pid.is_some() {
        (
            format!(" {} Starting… ", spinner(app.tick)),
            theme::badge_warn(),
        )
    } else {
        (" ○ Offline ".to_owned(), theme::label())
    };
    let badge_w = (UnicodeWidthStr::width(badge_text.as_str()) as u16).min(rows[0].width);

    let top_cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Min(8), Constraint::Length(badge_w)])
        .split(rows[0]);

    let hw_info = format!(
        "  {} ({}) · {:.0} GiB UMA · tier {}",
        app.hardware.adapter,
        app.hardware.backend,
        app.hardware.total_ram_gib,
        app.hardware.size_tier
    );
    let left_line = Line::from(vec![
        Span::styled(" DUBU ", theme::tab_active()),
        Span::styled(hw_info, theme::label()),
    ]);
    frame.render_widget(Paragraph::new(left_line), top_cols[0]);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(badge_text, badge_style))),
        top_cols[1],
    );

    let mut tab_spans = Vec::new();
    for tab in Tab::ALL {
        let label = tab.label();
        if tab == app.tab {
            tab_spans.push(Span::styled(label, theme::tab_active()));
        } else {
            tab_spans.push(Span::styled(label, theme::tab_inactive()));
        }
        tab_spans.push(Span::raw(" "));
    }
    if let Some(ref pulling) = app.pulling_model {
        tab_spans.push(Span::styled(
            format!(" {} Pulling {pulling}…", spinner(app.tick)),
            theme::badge_warn(),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), rows[1]);
}

fn render_overview(frame: &mut Frame, app: &AppState, area: Rect) {
    let wide = area.width >= 90;
    let main_chunks = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints(if wide {
            [Constraint::Percentage(52), Constraint::Percentage(48)]
        } else {
            [Constraint::Percentage(50), Constraint::Percentage(50)]
        })
        .split(area);

    // Left: Hardware & UMA Memory gauge
    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(4)])
        .split(main_chunks[0]);

    let total = app.hardware.total_ram_gib.max(0.1);
    let ratio = (app.hardware.allocatable_gib / total).clamp(0.0, 1.0);
    let mem_gauge = Gauge::default()
        .block(
            Block::default()
                .title(Span::styled(" UMA Memory Budget ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .gauge_style(Style::default().fg(theme::ACCENT))
        .ratio(ratio)
        .label(format!(
            "{:.1} / {:.1} GiB allocatable ({:.1} GiB reserve)",
            app.hardware.allocatable_gib, app.hardware.total_ram_gib, app.hardware.reserve_gib
        ));
    frame.render_widget(mem_gauge, left_chunks[0]);

    let installed_count = app.models.iter().filter(|m| m.installed).count();
    let rec = app.recommended_model();
    let compact = left_chunks[1].height < 8;
    let mut rec_lines = if compact {
        vec![
            Line::from(vec![
                Span::styled("Adapter     ", theme::label()),
                Span::styled(
                    format!("{} ({})", app.hardware.adapter, app.hardware.backend),
                    theme::value(),
                ),
            ]),
            Line::from(vec![
                Span::styled("Installed   ", theme::label()),
                Span::styled(
                    format!(
                        "{installed_count} · NPU: {}",
                        if app.hardware.npu_ready {
                            "ready"
                        } else {
                            "fallback"
                        }
                    ),
                    theme::value(),
                ),
            ]),
        ]
    } else {
        vec![
            Line::from(vec![
                Span::styled("Adapter     ", theme::label()),
                Span::styled(&app.hardware.adapter, theme::value()),
            ]),
            Line::from(vec![
                Span::styled("Backend     ", theme::label()),
                Span::styled(
                    format!(
                        "{} · {:.0} GB/s est. BW",
                        app.hardware.backend, app.hardware.peak_bandwidth_gbs
                    ),
                    theme::value(),
                ),
            ]),
            Line::from(vec![
                Span::styled("NPU         ", theme::label()),
                Span::styled(
                    if app.hardware.npu_ready {
                        format!(
                            "{} ({:.0} TOPS)",
                            app.hardware.npu_device, app.hardware.npu_tops
                        )
                    } else {
                        "GPU fallback".to_owned()
                    },
                    theme::value(),
                ),
            ]),
            Line::from(vec![
                Span::styled("Installed   ", theme::label()),
                Span::styled(format!("{installed_count} model(s)"), theme::value()),
            ]),
            Line::raw(""),
        ]
    };
    if let Some(m) = rec {
        let fit_style = match m.verdict {
            FitVerdict::FitsInUma => theme::badge_ok(),
            FitVerdict::StreamsFromSsd { .. } => theme::badge_warn(),
            FitVerdict::DoesNotFit { .. } => theme::badge_err(),
        };
        rec_lines.push(Line::from(vec![
            Span::styled("Recommended ", theme::label()),
            Span::styled(&m.id, theme::title()),
            Span::raw("  "),
            Span::styled(&m.placement_label, fit_style),
        ]));
        let mut actions = Vec::new();
        if !m.installed {
            actions.push("[p] Pull");
        }
        if app.managed_server_pid.is_some() {
            actions.push("[s] Stop server");
        } else if installed_count > 0 {
            actions.push("[s] Serve");
        }
        actions.push("[c] Chat");
        rec_lines.push(Line::from(vec![
            Span::styled("Est. speed  ", theme::label()),
            Span::styled(output::format_speed(m.est_decode_tok_s), theme::value()),
            Span::raw("  "),
            Span::styled(actions.join("  "), theme::key_hint()),
        ]));
    }
    let hw_card = Paragraph::new(rec_lines)
        .block(
            Block::default()
                .title(Span::styled(" Machine & Spotlight ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(hw_card, left_chunks[1]);

    // Right: Live Server & Active Models
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(4)])
        .split(main_chunks[1]);

    let (kv_ratio, kv_label) = app
        .server
        .models
        .iter()
        .find_map(|m| match (m.kv_used_blocks, m.kv_max_blocks) {
            (Some(u), Some(max)) if max > 0 => Some((
                (u as f64 / max as f64).clamp(0.0, 1.0),
                format!("{u}/{max} KV blocks ({})", m.id),
            )),
            _ => None,
        })
        .unwrap_or_else(|| {
            if app.server.reachable {
                (0.0, "KV cache idle".to_owned())
            } else {
                (0.0, "Server offline — press s to start".to_owned())
            }
        });
    let kv_gauge = Gauge::default()
        .block(
            Block::default()
                .title(Span::styled(" Server KV Cache ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .gauge_style(Style::default().fg(if app.server.reachable {
            theme::OK
        } else {
            theme::MUTED
        }))
        .ratio(kv_ratio)
        .label(kv_label);
    frame.render_widget(kv_gauge, right_chunks[0]);

    let server_items: Vec<ListItem> = if !app.server.reachable {
        vec![
            ListItem::new(Line::from(Span::styled(
                if app.managed_server_pid.is_some() {
                    format!("{} Starting local server…", spinner(app.tick))
                } else {
                    "No live server detected.".to_owned()
                },
                if app.managed_server_pid.is_some() {
                    theme::badge_warn()
                } else {
                    theme::label()
                },
            ))),
            ListItem::new(Line::from(vec![
                Span::styled("  s ", theme::key_hint()),
                Span::raw(if app.managed_server_pid.is_some() {
                    "Stop managed server"
                } else if installed_count > 0 {
                    "Start local server (`dubu up`)"
                } else {
                    "Pull a model first (`p`)"
                }),
            ])),
            ListItem::new(Line::from(vec![
                Span::styled("  m ", theme::key_hint()),
                Span::raw("Browse & pull models"),
            ])),
            ListItem::new(Line::from(vec![
                Span::styled("  c ", theme::key_hint()),
                Span::raw("Open streaming chat"),
            ])),
            ListItem::new(Line::from(vec![
                Span::styled("  r ", theme::key_hint()),
                Span::raw("Refresh status"),
            ])),
        ]
    } else {
        let mut items = vec![
            ListItem::new(Line::from(vec![
                Span::styled("Endpoint   ", theme::label()),
                Span::styled(&app.server.url, theme::value()),
            ])),
            ListItem::new(Line::from(vec![
                Span::styled("Slots      ", theme::label()),
                Span::styled(
                    format!(
                        "{}/{} free · {} in flight · {} total",
                        app.server.available_request_slots,
                        app.server.max_concurrent_requests,
                        app.server.requests_in_flight,
                        app.server.requests_total
                    ),
                    theme::value(),
                ),
            ])),
            ListItem::new(Line::from(vec![
                Span::styled("Tokens     ", theme::label()),
                Span::styled(app.server.tokens_generated.to_string(), theme::value()),
            ])),
            ListItem::new(Line::raw("")),
        ];
        for m in &app.server.models {
            let st_style = if m.failed {
                theme::badge_err()
            } else if m.state == "loaded" {
                theme::badge_ok()
            } else {
                theme::label()
            };
            items.push(ListItem::new(Line::from(vec![
                Span::styled(format!("  {} ", m.id), theme::value()),
                Span::styled(&m.state, st_style),
                Span::styled(
                    format!("  ctx {}", output::format_context(m.context_length)),
                    theme::label(),
                ),
            ])));
        }
        items
    };
    let server_card = List::new(server_items).block(
        Block::default()
            .title(Span::styled(" Live Server ", theme::title()))
            .borders(Borders::ALL)
            .border_style(theme::border()),
    );
    frame.render_widget(server_card, right_chunks[1]);
}

fn render_models(frame: &mut Frame, app: &AppState, area: Rect) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(6)])
        .split(area);

    let filter_line = match &app.input_mode {
        InputMode::ConfirmDelete(id) => Line::from(vec![
            Span::styled(
                format!(" Delete '{id}' and cached files? "),
                theme::badge_err(),
            ),
            Span::styled("[y] Confirm  [n/Esc] Cancel", theme::key_hint()),
        ]),
        InputMode::Search => Line::from(vec![
            Span::styled(" Search: ", theme::title()),
            Span::styled(&app.search_query, theme::value()),
            Span::styled("▏", theme::title()),
            Span::styled("   (Enter keep · Esc clear)", theme::label()),
        ]),
        _ => Line::from(vec![
            Span::styled(" Filter: ", theme::label()),
            Span::styled(app.model_filter.label(), theme::key_hint()),
            Span::raw("   "),
            Span::styled("Search: ", theme::label()),
            Span::styled(
                if app.search_query.is_empty() {
                    "(press /)"
                } else {
                    app.search_query.as_str()
                },
                theme::value(),
            ),
        ]),
    };
    frame.render_widget(Paragraph::new(filter_line), outer[0]);

    let wide = outer[1].width >= 96;
    let body = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints(if wide {
            [Constraint::Percentage(62), Constraint::Percentage(38)]
        } else {
            [Constraint::Percentage(58), Constraint::Percentage(42)]
        })
        .split(outer[1]);

    let filtered = app.filtered_models();
    let header = Row::new(vec!["MODEL ID", "SIZE", "FIT", "EST. SPEED", "STATE"])
        .style(theme::label().add_modifier(Modifier::BOLD));
    let rows: Vec<Row> = filtered
        .iter()
        .map(|m| {
            let id = if m.recommended {
                format!("{} *", m.id)
            } else {
                m.id.clone()
            };
            let size = m
                .size_gib
                .map(|g| format!("{g:.1} GiB"))
                .unwrap_or_else(|| "—".to_owned());
            let fit_label = match &m.verdict {
                FitVerdict::FitsInUma => "Fits UMA",
                FitVerdict::StreamsFromSsd { .. } => "SSD stream",
                FitVerdict::DoesNotFit { .. } => "Too large",
            };
            let state = if m.loaded {
                "loaded"
            } else if m.installed {
                "installed"
            } else {
                "catalog"
            };
            Row::new(vec![
                id,
                size,
                fit_label.to_owned(),
                output::format_speed(m.est_decode_tok_s),
                state.to_owned(),
            ])
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Min(18),
            Constraint::Length(10),
            Constraint::Length(12),
            Constraint::Length(12),
            Constraint::Length(10),
        ],
    )
    .header(header)
    .row_highlight_style(theme::row_selected())
    .highlight_symbol("▸ ")
    .block(
        Block::default()
            .title(Span::styled(
                format!(" Models ({}) ", filtered.len()),
                theme::title(),
            ))
            .borders(Borders::ALL)
            .border_style(theme::border_focused()),
    );
    let mut table_state = TableState::default().with_selected(if filtered.is_empty() {
        None
    } else {
        Some(app.selected_model.min(filtered.len() - 1))
    });
    frame.render_stateful_widget(table, body[0], &mut table_state);

    // Inspector pane
    let inspector_block = Block::default()
        .title(Span::styled(" Inspector ", theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border());
    let inspector_inner = inspector_block.inner(body[1]);
    frame.render_widget(inspector_block, body[1]);

    if let Some(m) = app.selected_model_assessment() {
        let fit_color = match m.verdict {
            FitVerdict::FitsInUma => theme::OK,
            FitVerdict::StreamsFromSsd { .. } => theme::WARN,
            FitVerdict::DoesNotFit { .. } => theme::ERROR,
        };
        let fit_style = match m.verdict {
            FitVerdict::FitsInUma => theme::badge_ok(),
            FitVerdict::StreamsFromSsd { .. } => theme::badge_warn(),
            FitVerdict::DoesNotFit { .. } => theme::badge_err(),
        };
        let show_bar = inspector_inner.height >= 7;
        let parts = Layout::default()
            .direction(Direction::Vertical)
            .constraints(if show_bar {
                [Constraint::Length(1), Constraint::Min(4)]
            } else {
                [Constraint::Length(0), Constraint::Min(1)]
            })
            .split(inspector_inner);

        if show_bar {
            let need = m.weights_gib + m.kv_est_gib + m.overhead_gib;
            let avail = app.hardware.allocatable_gib.max(0.1);
            let bar_ratio = (need / avail).clamp(0.0, 1.0);
            let gauge = Gauge::default()
                .gauge_style(Style::default().fg(fit_color))
                .ratio(bar_ratio)
                .label(format!("{need:.1} / {avail:.1} GiB UMA"));
            frame.render_widget(gauge, parts[0]);
        }

        let mut lines = vec![
            Line::from(vec![Span::styled(&m.id, theme::title())]),
            Line::from(vec![
                Span::styled("Placement   ", theme::label()),
                Span::styled(&m.placement_label, fit_style),
            ]),
            Line::from(vec![
                Span::styled("Weights     ", theme::label()),
                Span::styled(format!("{:.2} GiB", m.weights_gib), theme::value()),
                Span::styled("  KV ", theme::label()),
                Span::styled(format!("{:.2} GiB", m.kv_est_gib), theme::value()),
                Span::styled("  OH ", theme::label()),
                Span::styled(format!("{:.2} GiB", m.overhead_gib), theme::value()),
            ]),
            Line::from(vec![
                Span::styled("Context     ", theme::label()),
                Span::styled(
                    m.context
                        .map(output::format_context)
                        .unwrap_or_else(|| "default".to_owned()),
                    theme::value(),
                ),
            ]),
            Line::from(vec![
                Span::styled("Source      ", theme::label()),
                Span::styled(&m.source, theme::value()),
            ]),
        ];
        if let Some(ref p) = m.primary_path {
            lines.push(Line::from(vec![
                Span::styled("Path        ", theme::label()),
                Span::styled(p.display().to_string(), theme::label()),
            ]));
        }
        let primary_hint = match app.model_primary_action(m) {
            ModelPrimaryAction::OpenChat => "Enter: Chat  u: Unload",
            ModelPrimaryAction::LoadOnServer => "Enter: Load on server",
            ModelPrimaryAction::StartServer => "Enter: Start server",
            ModelPrimaryAction::Pull => "Enter: Pull model",
        };
        let extra = if m.installed { "  d: Delete" } else { "" };
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            format!("{primary_hint}  p: Pull{extra}"),
            theme::key_hint(),
        )));
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }), parts[1]);
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "No models match the current filter.",
                theme::label(),
            ))),
            inspector_inner,
        );
    }
}

fn render_chat(frame: &mut Frame, app: &AppState, area: Rect) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(3)])
        .split(area);

    let model_label = app.chat_model.as_deref().unwrap_or("none");
    let scroll_tag = if app.chat_scroll_from_bottom > 0 {
        format!(" [scrolled ↑{}]", app.chat_scroll_from_bottom)
    } else {
        String::new()
    };
    let cycle_tag = if app.server.models.len() > 1 {
        " · m: model"
    } else {
        ""
    };
    let title = format!(" Chat · {model_label}{scroll_tag}{cycle_tag} ");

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
                    Span::styled("s", theme::key_hint()),
                    Span::styled(
                        " to launch a local server, or start one with `dubu up`.",
                        theme::label(),
                    ),
                ]),
            ]
        } else {
            vec![Line::from(vec![
                Span::styled("Connected to ", theme::label()),
                Span::styled(&app.server.url, theme::value()),
                Span::styled(". Press ", theme::label()),
                Span::styled("i", theme::key_hint()),
                Span::styled(" or Enter to type a message.", theme::label()),
            ])]
        }
    } else {
        let mut lines = Vec::new();
        for msg in &app.chat_messages {
            let role_span = if msg.role == "user" {
                Span::styled("You", theme::title())
            } else if msg.is_error {
                Span::styled("Error", theme::badge_err())
            } else {
                Span::styled("Dubu", theme::badge_ok())
            };
            lines.push(Line::from(role_span));
            if !msg.reasoning.is_empty() {
                for rline in msg.reasoning.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {rline}"),
                        theme::reasoning(),
                    )));
                }
            }
            let content_style = if msg.is_error {
                theme::badge_err()
            } else {
                theme::value()
            };
            for cline in msg.content.lines() {
                lines.push(Line::from(Span::styled(
                    format!("  {cline}"),
                    content_style,
                )));
            }
            if msg.content.is_empty() && app.chat_streaming && msg.role == "assistant" {
                lines.push(Line::from(Span::styled(
                    format!("  {}", spinner(app.tick)),
                    theme::badge_warn(),
                )));
            }
            if let Some(ref meta) = msg.meta {
                lines.push(Line::from(Span::styled(
                    format!("  [{meta}]"),
                    theme::label(),
                )));
            }
            lines.push(Line::raw(""));
        }
        lines
    };

    let transcript_block = Block::default()
        .title(Span::styled(title, theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border());
    let inner = transcript_block.inner(chunks[0]);
    let total_lines = wrapped_line_count(&transcript_lines, inner.width);
    let base_para = Paragraph::new(transcript_lines).wrap(Wrap { trim: false });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let scroll_y = max_scroll
        .saturating_sub(usize::from(app.chat_scroll_from_bottom))
        .min(usize::from(u16::MAX)) as u16;
    let transcript = base_para.block(transcript_block).scroll((scroll_y, 0));
    frame.render_widget(transcript, chunks[0]);

    if max_scroll > 0 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(usize::from(scroll_y));
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight),
            chunks[0],
            &mut sb_state,
        );
    }

    // Input box with horizontal cursor window so `▏` is always visible.
    let input_focused = app.input_mode == InputMode::ChatInput;
    let input_block = Block::default()
        .title(Span::styled(
            if app.chat_streaming {
                format!(" {} Streaming… (Esc to cancel) ", spinner(app.tick))
            } else {
                " Prompt ".to_owned()
            },
            theme::title(),
        ))
        .borders(Borders::ALL)
        .border_style(if input_focused {
            theme::border_focused()
        } else {
            theme::border()
        });
    let input_inner_w = usize::from(input_block.inner(chunks[1]).width).max(4);
    let prompt_text = if input_focused {
        let byte_idx = app.chat_cursor_byte();
        let before = &app.chat_input[..byte_idx];
        let after = &app.chat_input[byte_idx..];
        let prefix = "> ";
        let prefix_w = prefix.len();
        let before_w = UnicodeWidthStr::width(before);
        let avail_for_input = input_inner_w.saturating_sub(prefix_w + 1);
        if before_w <= avail_for_input {
            format!("{prefix}{before}▏{after}")
        } else {
            let mut drop_w = before_w.saturating_sub(avail_for_input);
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
        "Press i or Enter to type a message (x to clear)…".to_owned()
    } else {
        format!("> {}", app.chat_input)
    };
    let input_widget = Paragraph::new(prompt_text)
        .style(if input_focused {
            theme::value()
        } else {
            theme::label()
        })
        .block(input_block);
    frame.render_widget(input_widget, chunks[1]);
}

fn render_sections_view(
    frame: &mut Frame,
    sections: &[(String, Vec<(String, String)>)],
    title: &str,
    scroll: u16,
    area: Rect,
) {
    let mut lines = Vec::new();
    for (idx, (section, fields)) in sections.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::raw(""));
        }
        lines.push(Line::from(Span::styled(section.as_str(), theme::title())));
        let width = fields.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
        for (k, v) in fields {
            let pad = width.saturating_sub(k.len());
            lines.push(Line::from(vec![
                Span::styled(format!("  {k}{}  ", " ".repeat(pad)), theme::label()),
                Span::styled(v.as_str(), theme::value()),
            ]));
        }
    }
    let block = Block::default()
        .title(Span::styled(format!(" {title} "), theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border());
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let base_para = Paragraph::new(lines).wrap(Wrap { trim: true });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    let widget = base_para.block(block).scroll((clamped, 0));
    frame.render_widget(widget, area);

    if max_scroll > 0 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(usize::from(clamped));
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight),
            area,
            &mut sb_state,
        );
    }
}

fn render_footer(frame: &mut Frame, app: &AppState, area: Rect) {
    if let Some(ref toast) = app.toast {
        let style = if toast.is_error {
            theme::badge_err()
        } else {
            theme::badge_ok()
        };
        let line = Line::from(vec![
            Span::styled(" ", style),
            Span::styled(toast.message.as_str(), style),
        ]);
        frame.render_widget(Paragraph::new(line), area);
        return;
    }

    let hints = match app.input_mode {
        InputMode::Search => "Enter keep  Esc clear  Backspace delete",
        InputMode::ChatInput => "Enter send  ←/→/Home/End/Ctrl+U edit  Esc exit/cancel",
        InputMode::ConfirmDelete(_) => "y/Enter confirm delete  n/Esc cancel",
        InputMode::Normal => match app.tab {
            Tab::Overview => {
                "1-5/Tab switch  p pull rec  s start/stop server  c chat  r refresh  ? help  q quit"
            }
            Tab::Models => {
                "j/k move  / search  f filter  Enter act  p pull  u unload  d delete  ? help  q quit"
            }
            Tab::Chat => {
                "i/Enter type  m model  s server  x clear  j/k/PgUp/End scroll  ? help  q quit"
            }
            Tab::Hardware | Tab::Config => {
                "1-5/Tab switch  j/k/PgUp/PgDn/g scroll  r refresh  ? help  q quit"
            }
        },
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!(" {hints}"),
            theme::label(),
        ))),
        area,
    );
}

fn render_help_modal(frame: &mut Frame, scroll: u16) {
    let outer = frame.area();
    let w = 66u16.min(outer.width.saturating_sub(4)).max(24);
    let h = 22u16.min(outer.height.saturating_sub(2)).max(10);
    let x = outer.x + outer.width.saturating_sub(w) / 2;
    let y = outer.y + outer.height.saturating_sub(h) / 2;
    let area = Rect::new(x, y, w, h);

    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Global", theme::title())),
        Line::from("  1-5 / Tab / Shift+Tab   Switch views (or click tab)"),
        Line::from("  r                       Refresh hardware & server status"),
        Line::from("  ? / q / Ctrl+C          Help / Quit (or cancel stream)"),
        Line::from(Span::styled("Overview", theme::title())),
        Line::from("  p / s                   Pull recommended / Start-stop server"),
        Line::from("  c / m                   Jump to Chat / Models"),
        Line::from(Span::styled("Models", theme::title())),
        Line::from("  j/k or Up/Down / Wheel  Select model"),
        Line::from("  / / f                   Search / cycle filter"),
        Line::from("  Enter / l               Chat, Load, Start server, or Pull"),
        Line::from("  p / u / d               Pull / Unload / Delete"),
        Line::from(Span::styled("Chat", theme::title())),
        Line::from("  i / Enter               Focus prompt (←/→/Home/End/Ctrl+U)"),
        Line::from("  m                       Cycle active server model"),
        Line::from("  j/k / PgUp/PgDn / End   Scroll history / pin to bottom"),
        Line::from("  x / Esc                 Clear transcript / cancel stream"),
        Line::raw(""),
        Line::from(Span::styled("Press Esc or ? to close.", theme::label())),
    ];
    let block = Block::default()
        .title(Span::styled(" DUBU Keyboard Shortcuts ", theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border_focused());
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let para = Paragraph::new(lines).wrap(Wrap { trim: true });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(para.block(block).scroll((clamped, 0)), area);
}
