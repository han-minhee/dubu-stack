use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Clear, Gauge, Paragraph, Row, Scrollbar, ScrollbarOrientation, ScrollbarState,
    Table, TableState, Wrap,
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

pub(super) fn clean_adapter_name(raw: &str) -> String {
    raw.replace("(R)", "")
        .replace("(TM)", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn short_port_label(url: &str) -> String {
    let stripped = url
        .trim_start_matches("http://")
        .trim_start_matches("https://");
    if let Some((_, port)) = stripped
        .split('/')
        .next()
        .unwrap_or(stripped)
        .rsplit_once(':')
        && port.chars().all(|c| c.is_ascii_digit())
    {
        return format!(":{port}");
    }
    stripped.to_owned()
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

fn spec_line(size_gib: Option<f64>, context: Option<usize>, speed: Option<f64>) -> String {
    let mut parts = Vec::new();
    if let Some(g) = size_gib {
        parts.push(format!("{g:.1} GiB"));
    }
    if let Some(ctx) = context {
        parts.push(format!("{} ctx", output::format_context(ctx)));
    }
    if let Some(s) = speed
        && s.is_finite()
        && s > 0.0
    {
        parts.push(format!("~{:.0} tok/s", s.max(1.0)));
    }
    if parts.is_empty() {
        "—".to_owned()
    } else {
        parts.join(" · ")
    }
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
        Tab::Home => render_home(frame, app, root[1]),
        Tab::Models => render_models(frame, app, root[1]),
        Tab::Chat => render_chat(frame, app, root[1]),
        Tab::System => render_system(frame, app, root[1]),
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
        let loc = if area.width < 92 {
            short_port_label(&app.server.url)
        } else {
            app.server.url.clone()
        };
        (format!(" ● Live {loc} "), theme::badge_ok())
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

    let adapter = clean_adapter_name(&app.hardware.adapter);
    let hw_info = format!("  {adapter} · {:.0} GiB UMA", app.hardware.total_ram_gib);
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

fn render_home(frame: &mut Frame, app: &AppState, area: Rect) {
    let show_catalog = area.height >= 16;
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(if show_catalog {
            vec![
                Constraint::Length(3),
                Constraint::Length(7),
                Constraint::Min(6),
            ]
        } else {
            vec![Constraint::Length(3), Constraint::Min(6)]
        })
        .split(area);

    // Single sleek memory gauge
    let total = app.hardware.total_ram_gib.max(0.1);
    let ratio = (app.hardware.allocatable_gib / total).clamp(0.0, 1.0);
    let mem_gauge = Gauge::default()
        .block(
            Block::default()
                .title(Span::styled(" Memory ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .gauge_style(Style::default().fg(theme::ACCENT))
        .ratio(ratio)
        .label(format!(
            "{:.1} / {:.1} GiB usable",
            app.hardware.allocatable_gib, app.hardware.total_ram_gib
        ));
    frame.render_widget(mem_gauge, rows[0]);

    let wide = rows[1].width >= 84;
    let cards = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(rows[1]);

    // Left card: Active Model (when loaded) or Recommended
    let installed_count = app.models.iter().filter(|m| m.installed).count();
    let (card_title, model_lines) = if let Some((m, is_active)) = app.spotlight_model() {
        let title = if is_active {
            " Active Model "
        } else {
            " Recommended "
        };
        let (fit_text, fit_style) = match m.verdict {
            FitVerdict::FitsInUma => ("Fits in memory", theme::badge_ok()),
            FitVerdict::StreamsFromSsd { .. } => ("Streams from SSD", theme::badge_warn()),
            FitVerdict::DoesNotFit { .. } => ("Too large", theme::badge_err()),
        };
        let action_line = if is_active {
            Line::from(vec![
                Span::styled("c", theme::key_hint()),
                Span::styled(" Open chat", theme::value()),
            ])
        } else if m.installed {
            Line::from(vec![
                Span::styled("s", theme::key_hint()),
                Span::styled(
                    if app.managed_server_pid.is_some() {
                        " Stop server"
                    } else {
                        " Start server"
                    },
                    theme::value(),
                ),
                Span::styled("   m", theme::key_hint()),
                Span::styled(" Models", theme::value()),
            ])
        } else {
            Line::from(vec![
                Span::styled("p", theme::key_hint()),
                Span::styled(format!(" Pull {}", m.id), theme::value()),
                Span::styled("   m", theme::key_hint()),
                Span::styled(" Models", theme::value()),
            ])
        };
        let lines = vec![
            Line::from(vec![
                Span::styled(&m.id, theme::title()),
                Span::raw("  "),
                Span::styled(fit_text, fit_style),
            ]),
            Line::from(Span::styled(
                spec_line(m.size_gib, m.context, m.est_decode_tok_s),
                theme::label(),
            )),
            Line::raw(""),
            action_line,
        ];
        (title, lines)
    } else {
        (
            " Recommended ",
            vec![Line::from(Span::styled(
                "No models in catalog.",
                theme::label(),
            ))],
        )
    };
    let left_card = Paragraph::new(model_lines)
        .block(
            Block::default()
                .title(Span::styled(card_title, theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(left_card, cards[0]);

    // Right card: Server
    let server_lines = if !app.server.reachable {
        let status_line = if app.managed_server_pid.is_some() {
            Line::from(Span::styled(
                format!("{} Starting local server…", spinner(app.tick)),
                theme::badge_warn(),
            ))
        } else {
            Line::from(Span::styled("Offline", theme::label()))
        };
        let next_step = if app.managed_server_pid.is_some() {
            Line::from(vec![
                Span::styled("s", theme::key_hint()),
                Span::styled(" Stop server", theme::value()),
            ])
        } else if installed_count == 0 {
            Line::from(Span::styled(
                "Press p to pull a model, then s to serve.",
                theme::label(),
            ))
        } else {
            Line::from(vec![
                Span::styled("Press ", theme::label()),
                Span::styled("s", theme::key_hint()),
                Span::styled(" to start serving.", theme::label()),
            ])
        };
        let model_noun = if installed_count == 1 {
            "model"
        } else {
            "models"
        };
        vec![
            status_line,
            Line::from(Span::styled(
                format!("{installed_count} {model_noun} installed"),
                theme::value(),
            )),
            Line::raw(""),
            next_step,
        ]
    } else {
        let mut lines = vec![Line::from(vec![
            Span::styled("Endpoint  ", theme::label()),
            Span::styled(&app.server.url, theme::value()),
        ])];
        if !app.server.models.is_empty() {
            let names: Vec<String> = app
                .server
                .models
                .iter()
                .map(|m| {
                    if m.context_length > 0 {
                        format!("{} ({})", m.id, output::format_context(m.context_length))
                    } else {
                        m.id.clone()
                    }
                })
                .collect();
            lines.push(Line::from(vec![
                Span::styled("Active    ", theme::label()),
                Span::styled(names.join(", "), theme::badge_ok()),
            ]));
        }
        if let Some((used, max)) =
            app.server
                .models
                .iter()
                .find_map(|m| match (m.kv_used_blocks, m.kv_max_blocks) {
                    (Some(u), Some(max)) if max > 0 => Some((u, max)),
                    _ => None,
                })
        {
            let pct = (used as f64 / max as f64) * 100.0;
            lines.push(Line::from(vec![
                Span::styled("KV cache  ", theme::label()),
                Span::styled(format!("{pct:.0}% ({used}/{max} blocks)"), theme::value()),
            ]));
        }
        lines.push(Line::from(vec![
            Span::styled("Activity  ", theme::label()),
            Span::styled(
                format!(
                    "{} in flight · {} total",
                    app.server.requests_in_flight, app.server.requests_total
                ),
                theme::value(),
            ),
        ]));
        lines
    };
    let right_card = Paragraph::new(server_lines)
        .block(
            Block::default()
                .title(Span::styled(" Server ", theme::title()))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        )
        .wrap(Wrap { trim: false });
    frame.render_widget(right_card, cards[1]);

    if show_catalog {
        let header = Row::new(vec!["MODEL", "SIZE", "FIT", "SPEED", "STATUS"])
            .style(theme::label().add_modifier(Modifier::BOLD));
        let catalog_rows: Vec<Row> = app
            .models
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
                    FitVerdict::FitsInUma => "Fits",
                    FitVerdict::StreamsFromSsd { .. } => "SSD",
                    FitVerdict::DoesNotFit { .. } => "Too big",
                };
                let state = if m.loaded {
                    "Loaded"
                } else if m.installed {
                    "Ready"
                } else {
                    "—"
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
            catalog_rows,
            [
                Constraint::Min(22),
                Constraint::Length(10),
                Constraint::Length(8),
                Constraint::Length(12),
                Constraint::Length(8),
            ],
        )
        .header(header)
        .block(
            Block::default()
                .title(Span::styled(
                    format!(" Catalog · {} ({}) ", app.catalog_label, app.models.len()),
                    theme::title(),
                ))
                .borders(Borders::ALL)
                .border_style(theme::border()),
        );
        frame.render_widget(table, rows[2]);
    }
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
        _ => {
            let mut spans = Vec::new();
            if outer[0].width >= 80 {
                spans.push(Span::styled(" Catalog: ", theme::label()));
                spans.push(Span::styled(&app.catalog_label, theme::value()));
                spans.push(Span::raw("   "));
            }
            spans.push(Span::styled(" Filter: ", theme::label()));
            spans.push(Span::styled(app.model_filter.label(), theme::key_hint()));
            spans.push(Span::raw("   "));
            spans.push(Span::styled("Search: ", theme::label()));
            spans.push(Span::styled(
                if app.search_query.is_empty() {
                    "(press /)"
                } else {
                    app.search_query.as_str()
                },
                theme::value(),
            ));
            Line::from(spans)
        }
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
    let header = Row::new(vec!["MODEL", "SIZE", "FIT", "SPEED", "STATUS"])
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
                FitVerdict::FitsInUma => "Fits",
                FitVerdict::StreamsFromSsd { .. } => "SSD",
                FitVerdict::DoesNotFit { .. } => "Too big",
            };
            let state = if m.loaded {
                "Loaded"
            } else if m.installed {
                "Ready"
            } else {
                "—"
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
            Constraint::Min(22),
            Constraint::Length(10),
            Constraint::Length(8),
            Constraint::Length(12),
            Constraint::Length(8),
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

    // Concise Inspector pane
    let inspector_block = Block::default()
        .title(Span::styled(" Details ", theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border());
    let inspector_inner = inspector_block.inner(body[1]);
    frame.render_widget(inspector_block, body[1]);

    if let Some(m) = app.selected_model_assessment() {
        let (fit_text, fit_color, fit_style) = match m.verdict {
            FitVerdict::FitsInUma => ("Fits in memory", theme::OK, theme::badge_ok()),
            FitVerdict::StreamsFromSsd { .. } => {
                ("Streams from SSD", theme::WARN, theme::badge_warn())
            }
            FitVerdict::DoesNotFit { .. } => ("Too large", theme::ERROR, theme::badge_err()),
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
                .label(format!("{need:.1} / {avail:.1} GiB"));
            frame.render_widget(gauge, parts[0]);
        }

        let mut lines = vec![
            Line::from(vec![Span::styled(&m.id, theme::title())]),
            Line::from(vec![
                Span::styled("Fit     ", theme::label()),
                Span::styled(fit_text, fit_style),
            ]),
            Line::from(vec![
                Span::styled("Spec    ", theme::label()),
                Span::styled(
                    spec_line(m.size_gib, m.context, m.est_decode_tok_s),
                    theme::value(),
                ),
            ]),
            Line::from(vec![
                Span::styled("Source  ", theme::label()),
                Span::styled(&m.source, theme::value()),
            ]),
        ];
        if let Some(ref p) = m.primary_path {
            lines.push(Line::from(vec![
                Span::styled("Path    ", theme::label()),
                Span::styled(p.display().to_string(), theme::label()),
            ]));
        }
        let primary_hint = match app.model_primary_action(m) {
            ModelPrimaryAction::OpenChat => "Enter: Chat  u: Unload",
            ModelPrimaryAction::LoadOnServer => "Enter: Load",
            ModelPrimaryAction::StartServer => "Enter: Start server",
            ModelPrimaryAction::Pull => "Enter: Pull",
        };
        let extra = if m.installed { "  d: Delete" } else { "" };
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            format!("{primary_hint}{extra}"),
            theme::key_hint(),
        )));
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), parts[1]);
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
                        " to launch a local server, or start one with `dubu serve`.",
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
        "Press i or Enter to type a message…".to_owned()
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

fn render_system(frame: &mut Frame, app: &AppState, area: Rect) {
    let mut lines = Vec::new();
    for (idx, (section, fields)) in app.system_sections.iter().enumerate() {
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
    lines.push(Line::raw(""));
    lines.push(Line::from(Span::styled(
        "Run `dubu doctor` or `dubu config` for full diagnostics.",
        theme::label(),
    )));

    let block = Block::default()
        .title(Span::styled(" System ", theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border());
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let base_para = Paragraph::new(lines).wrap(Wrap { trim: false });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(app.system_scroll)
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
        InputMode::Search => "Enter keep  Esc clear",
        InputMode::ChatInput => "Enter send  Esc exit  Ctrl+U clear",
        InputMode::ConfirmDelete(_) => "y confirm  n/Esc cancel",
        InputMode::Normal => match app.tab {
            Tab::Home => "1-4 tabs  Enter act  p pull  s serve  c chat  ? help  q quit",
            Tab::Models => "j/k move  / search  f filter  Enter act  d delete  q quit",
            Tab::Chat => "i type  m model  x clear  j/k scroll  q quit",
            Tab::System => "1-4 tabs  j/k scroll  r refresh  ? help  q quit",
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
    let w = 60u16.min(outer.width.saturating_sub(4)).max(24);
    let h = 17u16.min(outer.height.saturating_sub(2)).max(9);
    let x = outer.x + outer.width.saturating_sub(w) / 2;
    let y = outer.y + outer.height.saturating_sub(h) / 2;
    let area = Rect::new(x, y, w, h);

    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Global", theme::title())),
        Line::from("  1-4 / Tab        Switch tabs (or click)"),
        Line::from("  r / ? / q        Refresh / Help / Quit"),
        Line::from(Span::styled("Home", theme::title())),
        Line::from("  p / s / c / m    Pull / Serve / Chat / Models"),
        Line::from(Span::styled("Models", theme::title())),
        Line::from("  j/k / / / f      Move / Search / Filter"),
        Line::from("  Enter / p / d    Act / Pull / Delete"),
        Line::from(Span::styled("Chat", theme::title())),
        Line::from("  i / m / x        Type / Model / Clear"),
        Line::from("  PgUp / End / Esc Scroll / Bottom / Cancel"),
        Line::raw(""),
        Line::from(Span::styled("Press Esc or ? to close.", theme::label())),
    ];
    let block = Block::default()
        .title(Span::styled(" Shortcuts ", theme::title()))
        .borders(Borders::ALL)
        .border_style(theme::border_focused());
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let para = Paragraph::new(lines).wrap(Wrap { trim: false });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(para.block(block).scroll((clamped, 0)), area);
}
