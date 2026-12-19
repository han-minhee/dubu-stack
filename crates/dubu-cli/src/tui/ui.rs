use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Gauge, List, ListItem, Paragraph, Row, Table, Wrap};

use crate::fit::FitVerdict;
use crate::output;
use crate::tui::state::{AppState, InputMode, Tab};
use crate::tui::theme;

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
        Tab::Hardware => render_sections_view(frame, &app.hardware_sections, "Hardware", root[1]),
        Tab::Config => render_sections_view(frame, &app.stack_summary, "Configuration", root[1]),
    }
    render_footer(frame, app, root[2]);

    if app.show_help {
        render_help_modal(frame);
    }
}

fn render_header(frame: &mut Frame, app: &AppState, area: Rect) {
    let server_badge = if app.server.reachable && app.server.healthy {
        Span::styled(format!(" ● Live {} ", app.server.url), theme::badge_ok())
    } else if app.server.reachable {
        Span::styled(
            format!(" ● Degraded {} ", app.server.url),
            theme::badge_warn(),
        )
    } else if app.managed_server_pid.is_some() {
        Span::styled(" ◐ Starting local server… ", theme::badge_warn())
    } else {
        Span::styled(" ○ Offline ", theme::label())
    };

    let hw_info = format!(
        "  {} ({}) · {:.0} GiB UMA · tier {}",
        app.hardware.adapter,
        app.hardware.backend,
        app.hardware.total_ram_gib,
        app.hardware.size_tier
    );
    let top_line = Line::from(vec![
        Span::styled(" DUBU ", theme::tab_active()),
        Span::styled(hw_info, theme::label()),
        Span::raw("  "),
        server_badge,
    ]);

    let mut tab_spans = Vec::new();
    for tab in Tab::ALL {
        let label = format!(" {} {} ", tab.index() + 1, tab.title());
        if tab == app.tab {
            tab_spans.push(Span::styled(label, theme::tab_active()));
        } else {
            tab_spans.push(Span::styled(label, theme::tab_inactive()));
        }
        tab_spans.push(Span::raw(" "));
    }
    if let Some(ref pulling) = app.pulling_model {
        tab_spans.push(Span::styled(
            format!("  ↓ Pulling {pulling}…"),
            theme::badge_warn(),
        ));
    }

    let header = Paragraph::new(vec![top_line, Line::from(tab_spans)]);
    frame.render_widget(header, area);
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
            [Constraint::Length(10), Constraint::Min(6)]
        })
        .split(area);

    // Left: Hardware & UMA Memory gauge
    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(4), Constraint::Min(4)])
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
    let mut rec_lines = vec![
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
    ];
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
        rec_lines.push(Line::from(vec![
            Span::styled("Est. speed  ", theme::label()),
            Span::styled(output::format_speed(m.est_decode_tok_s), theme::value()),
            Span::raw("  "),
            Span::styled("[p] Pull  [s] Serve  [c] Chat", theme::key_hint()),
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
        .constraints([Constraint::Length(4), Constraint::Min(4)])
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
                "No live server detected.",
                theme::label(),
            ))),
            ListItem::new(Line::raw("")),
            ListItem::new(Line::from(vec![
                Span::styled("  s ", theme::key_hint()),
                Span::raw("Start local server (`dubu up`)"),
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
            [Constraint::Percentage(60), Constraint::Percentage(40)]
        })
        .split(outer[1]);

    let filtered = app.filtered_models();
    let header = Row::new(vec!["MODEL ID", "SIZE", "FIT", "EST. SPEED", "STATE"])
        .style(theme::label().add_modifier(Modifier::BOLD));
    let rows: Vec<Row> = filtered
        .iter()
        .enumerate()
        .map(|(idx, m)| {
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
            let style = if idx == app.selected_model {
                theme::row_selected()
            } else {
                theme::value()
            };
            Row::new(vec![
                id,
                size,
                fit_label.to_owned(),
                output::format_speed(m.est_decode_tok_s),
                state.to_owned(),
            ])
            .style(style)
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
    .block(
        Block::default()
            .title(Span::styled(
                format!(" Models ({}) ", filtered.len()),
                theme::title(),
            ))
            .borders(Borders::ALL)
            .border_style(theme::border_focused()),
    );
    frame.render_widget(table, body[0]);

    // Inspector pane
    let inspector_lines = if let Some(m) = app.selected_model_assessment() {
        let fit_style = match m.verdict {
            FitVerdict::FitsInUma => theme::badge_ok(),
            FitVerdict::StreamsFromSsd { .. } => theme::badge_warn(),
            FitVerdict::DoesNotFit { .. } => theme::badge_err(),
        };
        let mut lines = vec![
            Line::from(vec![Span::styled(&m.id, theme::title())]),
            Line::raw(""),
            Line::from(vec![
                Span::styled("Placement   ", theme::label()),
                Span::styled(&m.placement_label, fit_style),
            ]),
            Line::from(vec![
                Span::styled("Weights     ", theme::label()),
                Span::styled(format!("{:.2} GiB", m.weights_gib), theme::value()),
            ]),
            Line::from(vec![
                Span::styled("KV est.     ", theme::label()),
                Span::styled(format!("{:.2} GiB", m.kv_est_gib), theme::value()),
            ]),
            Line::from(vec![
                Span::styled("Overhead    ", theme::label()),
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
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            "Enter: Chat/Load/Serve/Pull  p: Pull  u: Unload  d: Delete",
            theme::key_hint(),
        )));
        lines
    } else {
        vec![Line::from(Span::styled(
            "No models match the current filter.",
            theme::label(),
        ))]
    };
    let inspector = Paragraph::new(inspector_lines)
        .block(
            Block::default()
                .title(Span::styled(" Inspector ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(inspector, body[1]);
}

fn render_chat(frame: &mut Frame, app: &AppState, area: Rect) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(3)])
        .split(area);

    let model_label = app.chat_model.as_deref().unwrap_or("none");
    let title = format!(" Chat · {model_label} ");

    let transcript_lines: Vec<Line> = if app.chat_messages.is_empty() {
        if !app.server.reachable {
            vec![
                Line::from(Span::styled(
                    "No Dubu server is running.",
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
            for cline in msg.content.lines() {
                lines.push(Line::from(Span::styled(
                    format!("  {cline}"),
                    theme::value(),
                )));
            }
            if msg.content.is_empty() && app.chat_streaming && msg.role == "assistant" {
                lines.push(Line::from(Span::styled("  …", theme::label())));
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

    let transcript = Paragraph::new(transcript_lines)
        .block(
            Block::default()
                .title(Span::styled(title, theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: false })
        .scroll((app.chat_scroll, 0));
    frame.render_widget(transcript, chunks[0]);

    let input_focused = app.input_mode == InputMode::ChatInput;
    let prompt_text = if input_focused {
        format!("> {}▏", app.chat_input)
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
        .block(
            Block::default()
                .title(Span::styled(
                    if app.chat_streaming {
                        " Streaming… (Esc to cancel) "
                    } else {
                        " Prompt "
                    },
                    theme::title(),
                ))
                .borders(Borders::ALL)
                .border_style(if input_focused {
                    theme::border_focused()
                } else {
                    theme::border()
                }),
        );
    frame.render_widget(input_widget, chunks[1]);
}

fn render_sections_view(
    frame: &mut Frame,
    sections: &[(String, Vec<(String, String)>)],
    title: &str,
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
    let widget = Paragraph::new(lines)
        .block(
            Block::default()
                .title(Span::styled(format!(" {title} "), theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(widget, area);
}

fn render_footer(frame: &mut Frame, app: &AppState, area: Rect) {
    if let Some((ref msg, is_err)) = app.toast {
        let style = if is_err {
            theme::badge_err()
        } else {
            theme::badge_ok()
        };
        let line = Line::from(vec![
            Span::styled(" ", style),
            Span::styled(msg.as_str(), style),
        ]);
        frame.render_widget(Paragraph::new(line), area);
        return;
    }

    let hints = match app.input_mode {
        InputMode::Search => "Enter keep  Esc clear  Backspace delete",
        InputMode::ChatInput => "Enter send  Esc exit input  Ctrl+C cancel",
        InputMode::ConfirmDelete(_) => "y/Enter confirm delete  n/Esc cancel",
        InputMode::Normal => match app.tab {
            Tab::Overview => {
                "1-5/Tab switch  p pull rec  s start/stop server  c chat  r refresh  ? help  q quit"
            }
            Tab::Models => {
                "j/k move  / search  f filter  Enter act  p pull  u unload  d delete  ? help  q quit"
            }
            Tab::Chat => {
                "i/Enter type  s start/stop server  x clear  j/k scroll  Esc cancel  ? help  q quit"
            }
            Tab::Hardware | Tab::Config => "1-5/Tab switch  r refresh  ? help  q quit",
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

fn render_help_modal(frame: &mut Frame) {
    let area = centered_rect(64, 62, frame.area());
    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Global", theme::title())),
        Line::from("  1-5 / Tab / Shift+Tab   Switch views"),
        Line::from("  r                       Refresh hardware & server status"),
        Line::from("  ?                       Toggle this help"),
        Line::from("  q / Ctrl+C              Quit"),
        Line::raw(""),
        Line::from(Span::styled("Overview", theme::title())),
        Line::from("  p                       Pull recommended model"),
        Line::from("  s                       Start / stop local server"),
        Line::from("  c / m                   Jump to Chat / Models"),
        Line::raw(""),
        Line::from(Span::styled("Models", theme::title())),
        Line::from("  j/k or Up/Down          Select model"),
        Line::from("  / / f                   Search / cycle filter"),
        Line::from("  Enter / l               Chat (if loaded), Load, Serve, or Pull"),
        Line::from("  p / u / d               Pull / Unload / Delete"),
        Line::raw(""),
        Line::from(Span::styled("Chat", theme::title())),
        Line::from("  i / Enter               Focus prompt box"),
        Line::from("  Esc                     Leave input / cancel stream"),
        Line::from("  x                       Clear transcript"),
        Line::raw(""),
        Line::from(Span::styled("Press Esc or ? to close.", theme::label())),
    ];
    let modal = Paragraph::new(lines)
        .block(
            Block::default()
                .title(Span::styled(" DUBU Keyboard Shortcuts ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border_focused()),
        )
        .wrap(Wrap { trim: true });
    frame.render_widget(modal, area);
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vertical = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vertical[1])[1]
}
