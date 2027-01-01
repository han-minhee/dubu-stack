use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Cell, Clear, Gauge, Paragraph, Row, Scrollbar, ScrollbarOrientation, ScrollbarState, Table,
    TableState, Wrap,
};
use unicode_width::UnicodeWidthStr;

use crate::fit::{FitVerdict, ModelAssessment};
use crate::output;
use crate::tui::state::{AppState, InputMode, ModelFilter, ModelPrimaryAction, Tab};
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

fn fit_cell(verdict: &FitVerdict) -> Cell<'static> {
    match verdict {
        FitVerdict::FitsInUma => Cell::from(Span::styled("Fits", theme::badge_ok())),
        FitVerdict::StreamsFromSsd { .. } => Cell::from(Span::styled("SSD", theme::badge_warn())),
        FitVerdict::DoesNotFit { .. } => Cell::from(Span::styled("Too big", theme::badge_err())),
    }
}

fn status_cell(m: &ModelAssessment, pulling: Option<&str>, tick: u64) -> Cell<'static> {
    if pulling == Some(m.id.as_str()) {
        Cell::from(Span::styled(
            format!("{} Pull", spinner(tick)),
            theme::badge_warn(),
        ))
    } else if m.loaded {
        Cell::from(Span::styled("● Loaded", theme::badge_ok()))
    } else if m.installed {
        Cell::from(Span::styled("✓ Ready", theme::badge_info()))
    } else {
        Cell::from(Span::styled("○ Hub", theme::label()))
    }
}

fn model_row(m: &ModelAssessment, pulling: Option<&str>, tick: u64) -> Row<'static> {
    let id = if m.recommended {
        format!("{} ★", m.id)
    } else {
        m.id.clone()
    };
    let size = m
        .size_gib
        .map(|g| format!("{g:.1} GiB"))
        .unwrap_or_else(|| "—".to_owned());
    Row::new(vec![
        Cell::from(id),
        Cell::from(Span::styled(size, theme::value())),
        fit_cell(&m.verdict),
        Cell::from(Span::styled(
            output::format_speed(m.est_decode_tok_s),
            theme::label(),
        )),
        status_cell(m, pulling, tick),
    ])
}

pub(crate) fn render(frame: &mut Frame, app: &mut AppState) {
    app.home_table_area = Rect::default();
    app.models_table_area = Rect::default();
    app.models_filter_area = Rect::default();

    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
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

    if app.input_mode == InputMode::PullCustom {
        render_pull_modal(frame, &app.pull_input);
    } else if let Some(ref palette) = app.palette {
        render_palette_modal(frame, palette);
    } else if app.show_help {
        render_help_modal(frame, app.help_scroll);
    }
}

fn render_header(frame: &mut Frame, app: &AppState, area: Rect) {
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ])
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
    let npu_tag = if app.hardware.npu_ready && area.width >= 96 {
        format!(" · NPU {:.0} TOPS", app.hardware.npu_tops)
    } else {
        String::new()
    };
    let hw_info = format!(
        "  {adapter} · {:.0} GiB UMA{npu_tag}",
        app.hardware.total_ram_gib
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

    let rule = "─".repeat(usize::from(rows[2].width));
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(rule, theme::divider()))),
        rows[2],
    );
}

fn render_home(frame: &mut Frame, app: &mut AppState, area: Rect) {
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

    let total = app.hardware.total_ram_gib.max(0.1);
    let ratio = (app.hardware.allocatable_gib / total).clamp(0.0, 1.0);
    let mem_gauge = Gauge::default()
        .block(theme::rounded_block(" Memory ", false))
        .gauge_style(Style::default().fg(theme::ACCENT).bg(theme::SURFACE_PILL))
        .ratio(ratio)
        .label(format!(
            "{:.1} / {:.1} GiB usable  ·  ssd.offload={}",
            app.hardware.allocatable_gib,
            app.hardware.total_ram_gib,
            app.ssd_offload_label()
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
                Span::styled("   m", theme::key_hint()),
                Span::styled(" Models", theme::value()),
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
    frame.render_widget(
        Paragraph::new(model_lines)
            .block(theme::rounded_block(card_title, false))
            .wrap(Wrap { trim: false }),
        cards[0],
    );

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
                    "{} in flight · {} total · {} tok",
                    app.server.requests_in_flight,
                    app.server.requests_total,
                    app.server.tokens_generated
                ),
                theme::value(),
            ),
        ]));
        lines
    };
    frame.render_widget(
        Paragraph::new(server_lines)
            .block(theme::rounded_block(" Server ", false))
            .wrap(Wrap { trim: false }),
        cards[1],
    );

    if show_catalog {
        app.home_table_area = rows[2];
        let header = Row::new(vec!["MODEL", "SIZE", "FIT", "SPEED", "STATUS"])
            .style(theme::label().add_modifier(Modifier::BOLD));
        let catalog_rows: Vec<Row> = app
            .models
            .iter()
            .map(|m| model_row(m, app.pulling_model.as_deref(), app.tick))
            .collect();
        let table = Table::new(
            catalog_rows,
            [
                Constraint::Min(22),
                Constraint::Length(10),
                Constraint::Length(9),
                Constraint::Length(12),
                Constraint::Length(10),
            ],
        )
        .header(header)
        .row_highlight_style(theme::row_selected())
        .highlight_symbol("▸ ")
        .block(theme::rounded_block(
            format!(" Catalog · {} ({}) ", app.catalog_label, app.models.len()),
            true,
        ));
        let mut tstate = TableState::default().with_selected(if app.models.is_empty() {
            None
        } else {
            Some(app.home_selected.min(app.models.len() - 1))
        });
        frame.render_stateful_widget(table, rows[2], &mut tstate);
    }
}

fn render_models(frame: &mut Frame, app: &mut AppState, area: Rect) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(6)])
        .split(area);
    app.models_filter_area = outer[0];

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
            let mut spans = vec![Span::raw(" ")];
            for filter in ModelFilter::ALL {
                let text = format!(" {} ", filter.label());
                if filter == app.model_filter {
                    spans.push(Span::styled(text, theme::pill_active()));
                } else {
                    spans.push(Span::styled(text, theme::pill_inactive()));
                }
                spans.push(Span::raw(" "));
            }
            if outer[0].width >= 80 {
                spans.push(Span::styled(
                    format!(" Catalog: {}  ", app.catalog_label),
                    theme::label(),
                ));
            }
            if !app.search_query.is_empty() {
                spans.push(Span::styled(
                    format!("/{}/", app.search_query),
                    theme::badge_info(),
                ));
            }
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
    app.models_table_area = body[0];

    let filtered = app.filtered_models();
    let header = Row::new(vec!["MODEL", "SIZE", "FIT", "SPEED", "STATUS"])
        .style(theme::label().add_modifier(Modifier::BOLD));
    let rows: Vec<Row> = filtered
        .iter()
        .map(|m| model_row(m, app.pulling_model.as_deref(), app.tick))
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Min(22),
            Constraint::Length(10),
            Constraint::Length(9),
            Constraint::Length(12),
            Constraint::Length(10),
        ],
    )
    .header(header)
    .row_highlight_style(theme::row_selected())
    .highlight_symbol("▸ ")
    .block(theme::rounded_block(
        format!(" Models ({}) ", filtered.len()),
        true,
    ));
    let mut table_state = TableState::default().with_selected(if filtered.is_empty() {
        None
    } else {
        Some(app.selected_model.min(filtered.len() - 1))
    });
    frame.render_stateful_widget(table, body[0], &mut table_state);

    let inspector_block = theme::rounded_block(" Details ", false);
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
                .gauge_style(Style::default().fg(fit_color).bg(theme::SURFACE_PILL))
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
        let extra = if m.installed {
            "  d: Delete"
        } else {
            "  P: Pull HF"
        };
        lines.push(Line::raw(""));
        lines.push(Line::from(Span::styled(
            format!("{primary_hint}{extra}"),
            theme::key_hint(),
        )));
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), parts[1]);
    } else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "No models match the current filter. Press P to pull an HF repo.",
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
    let think_tag = match app.chat_reasoning {
        Some(true) => " · think:on",
        Some(false) => " · think:off",
        None => "",
    };
    let scroll_tag = if app.chat_scroll_from_bottom > 0 {
        if app.chat_streaming {
            " · ↓ New output".to_owned()
        } else {
            format!(" · ↑{}", app.chat_scroll_from_bottom)
        }
    } else {
        String::new()
    };
    let cycle_tag = if app.server.models.len() > 1 {
        " · m: model"
    } else {
        ""
    };
    let stats_tag = app
        .last_chat_stats
        .as_deref()
        .filter(|_| area.width >= 88)
        .map(|s| format!(" · {s}"))
        .unwrap_or_default();
    let title = format!(" Chat · {model_label}{think_tag}{scroll_tag}{cycle_tag}{stats_tag} ");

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
                    Span::styled(
                        " to launch a local server, or start one with `dubu serve`.",
                        theme::label(),
                    ),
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
                    "Slash commands: /think on|off|auto · /model [id] · /clear · /help",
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
                            format!(
                                "… reasoning hidden ({} chars, h to show)",
                                msg.reasoning.len()
                            ),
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
    let input_title = if app.chat_streaming {
        let elapsed_s = app
            .chat_stream_start_tick
            .map(|t| app.tick.saturating_sub(t) as f64 * 0.25)
            .unwrap_or(0.0);
        format!(
            " {} Streaming ({elapsed_s:.1}s)… (Esc to cancel) ",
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
    let wide = area.width >= 92;
    let panes = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints(if wide {
            [Constraint::Percentage(52), Constraint::Percentage(48)]
        } else {
            [Constraint::Percentage(46), Constraint::Percentage(54)]
        })
        .split(area);

    // Left/Top: Read-only Hardware, Server, Workspace summary
    let mut lines = Vec::new();
    let live_npu_suffix = if app.server.reachable
        && (app.server.npu_gemm_ops > 0
            || app.server.npu_fallbacks > 0
            || app.server.npu_measured_gflops > 0.0
            || app.server.npu_zero_copy_ops > 0
            || app.server.npu_quant_ops > 0
            || app.server.npu_fused_ffn_ops > 0
            || app.server.npu_cpu_moe_ops > 0)
    {
        let mut s = format!(
            " · {} ops · {:.2} TF/s",
            app.server.npu_gemm_ops,
            app.server.npu_measured_gflops / 1000.0
        );
        if app.server.npu_zero_copy_ops > 0 {
            s.push_str(&format!(" · zc {}", app.server.npu_zero_copy_ops));
        }
        if app.server.npu_quant_ops > 0 {
            s.push_str(&format!(" · q {}", app.server.npu_quant_ops));
        }
        if app.server.npu_fused_ffn_ops > 0 {
            s.push_str(&format!(" · ffn {}", app.server.npu_fused_ffn_ops));
        }
        if app.server.npu_cpu_moe_ops > 0 {
            s.push_str(&format!(" · moe {}", app.server.npu_cpu_moe_ops));
        }
        Some(s)
    } else {
        None
    };
    for (idx, (section, fields)) in app.system_sections.iter().enumerate() {
        if idx > 0 {
            lines.push(Line::raw(""));
        }
        lines.push(Line::from(Span::styled(section.as_str(), theme::title())));
        let width = fields.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
        for (k, v) in fields {
            let pad = width.saturating_sub(k.len());
            let mut spans = vec![
                Span::styled(format!("  {k}{}  ", " ".repeat(pad)), theme::label()),
                Span::styled(v.as_str(), theme::value()),
            ];
            if k == "NPU"
                && let Some(ref suffix) = live_npu_suffix
            {
                spans.push(Span::styled(suffix.as_str(), theme::badge_info()));
            }
            lines.push(Line::from(spans));
        }
    }
    lines.push(Line::raw(""));
    lines.push(Line::from(Span::styled(
        "Run `dubu doctor` or `dubu config` for full diagnostics.",
        theme::label(),
    )));

    let info_block = theme::rounded_block(" System ", false);
    let inner = info_block.inner(panes[0]);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let base_para = Paragraph::new(lines).wrap(Wrap { trim: false });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(app.system_scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(base_para.block(info_block).scroll((clamped, 0)), panes[0]);

    if max_scroll > 0 {
        let mut sb_state = ScrollbarState::new(max_scroll).position(usize::from(clamped));
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight),
            panes[0],
            &mut sb_state,
        );
    }

    // Right/Bottom: Interactive Quick Settings
    let right_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(5), Constraint::Length(5)])
        .split(panes[1]);

    let setting_rows: Vec<Row> = app
        .settings
        .iter()
        .map(|s| {
            Row::new(vec![
                Cell::from(Span::styled(s.label, theme::value())),
                Cell::from(Span::styled(
                    format!("◀ {} ▶", s.value),
                    theme::badge_info(),
                )),
            ])
        })
        .collect();
    let table = Table::new(setting_rows, [Constraint::Min(16), Constraint::Length(18)])
        .row_highlight_style(theme::row_selected())
        .highlight_symbol("▸ ")
        .block(theme::rounded_block(" Quick Settings (Enter / ←→) ", true));
    let mut sstate = TableState::default().with_selected(if app.settings.is_empty() {
        None
    } else {
        Some(app.selected_setting.min(app.settings.len() - 1))
    });
    frame.render_stateful_widget(table, right_rows[0], &mut sstate);

    let desc_lines = if let Some(item) = app.settings.get(app.selected_setting) {
        vec![
            Line::from(vec![
                Span::styled(item.key, theme::title()),
                Span::styled(" = ", theme::label()),
                Span::styled(&item.value, theme::badge_ok()),
            ]),
            Line::from(Span::styled(item.value_description(), theme::value())),
        ]
    } else {
        vec![Line::from(Span::styled(
            "No settings available.",
            theme::label(),
        ))]
    };
    frame.render_widget(
        Paragraph::new(desc_lines)
            .block(theme::rounded_block(" About Setting ", false))
            .wrap(Wrap { trim: false }),
        right_rows[1],
    );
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
        InputMode::PullCustom => "Enter pull  Esc cancel  Ctrl+U clear",
        InputMode::ChatInput => "Enter send  Esc exit  Alt+1-4 tabs  Ctrl+U clear",
        InputMode::ConfirmDelete(_) => "y confirm  n/Esc cancel",
        InputMode::Normal => match app.tab {
            Tab::Home => {
                "1-4 tabs  Ctrl+K palette  j/k move  Enter act  p pull  s serve  ? help  q quit"
            }
            Tab::Models => {
                "Ctrl+K palette  j/k move  / search  f filter  P pull  Enter act  d del  q quit"
            }
            Tab::Chat => {
                "Ctrl+K palette  i type  m model  t think  h hide  x clear  j/k scroll  q quit"
            }
            Tab::System => {
                "Ctrl+K palette  1-4 tabs  j/k select  ←/→/Enter change  r refresh  q quit"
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

pub(super) fn render_exit_modal(frame: &mut Frame, remember: bool) {
    let outer = frame.area();
    let w = outer.width.min(54);
    let h = outer.height.min(9);
    let dialog = Rect::new(
        (outer.width.saturating_sub(w)) / 2,
        (outer.height.saturating_sub(h)) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, dialog);
    let mark = if remember { "x" } else { " " };
    let lines = vec![
        Line::raw(""),
        Line::from(vec![
            Span::styled("  K  ", theme::key_hint()),
            Span::styled("Keep serving in the background", theme::value()),
        ]),
        Line::from(vec![
            Span::styled("  S  ", theme::key_hint()),
            Span::styled("Stop the server and release memory", theme::value()),
        ]),
        Line::from(vec![
            Span::styled("  Esc", theme::key_hint()),
            Span::styled(" Cancel", theme::value()),
        ]),
        Line::raw(""),
        Line::from(vec![
            Span::styled("  R  ", theme::key_hint()),
            Span::styled(format!("[{mark}] Remember my choice"), theme::label()),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(theme::rounded_block(" Exit dubu ", true)),
        dialog,
    );
}

fn render_pull_modal(frame: &mut Frame, input: &str) {
    let outer = frame.area();
    let w = 62u16.min(outer.width.saturating_sub(4)).max(30);
    let h = 7u16.min(outer.height.saturating_sub(2)).max(5);
    let area = Rect::new(
        outer.x + outer.width.saturating_sub(w) / 2,
        outer.y + outer.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled(
            "Enter an alias, owner/repo, or owner/repo:file.gguf",
            theme::label(),
        )),
        Line::raw(""),
        Line::from(vec![
            Span::styled("> ", theme::title()),
            Span::styled(input, theme::value()),
            Span::styled("▏", theme::title()),
        ]),
    ];
    frame.render_widget(
        Paragraph::new(lines).block(theme::rounded_block(" Pull Model ", true)),
        area,
    );
}

fn render_palette_modal(frame: &mut Frame, palette: &super::palette::PaletteState) {
    let outer = frame.area();
    let w = 60u16.min(outer.width.saturating_sub(4)).max(30);
    let items = palette.filtered();
    let max_rows = items.len().clamp(1, 12) as u16;
    let h = (max_rows + 5).min(outer.height.saturating_sub(2)).max(6);
    let area = Rect::new(
        outer.x + outer.width.saturating_sub(w) / 2,
        outer.y + outer.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, area);
    let mut lines = vec![
        Line::from(vec![
            Span::styled("> ", theme::title()),
            Span::styled(&palette.query, theme::value()),
            Span::styled("▏", theme::title()),
        ]),
        Line::from(Span::styled(
            "─".repeat(usize::from(w.saturating_sub(4))),
            theme::divider(),
        )),
    ];
    if items.is_empty() {
        lines.push(Line::from(Span::styled(
            "  No matching commands",
            theme::label(),
        )));
    } else {
        let sel = palette.selected.min(items.len().saturating_sub(1));
        for (idx, item) in items.iter().take(usize::from(max_rows)).enumerate() {
            let style = if idx == sel {
                theme::row_selected()
            } else {
                theme::value()
            };
            lines.push(Line::from(vec![
                Span::styled(format!(" {:<36}", item.label), style),
                Span::styled(format!("{:>8}", item.hint), theme::key_hint()),
            ]));
        }
    }
    frame.render_widget(
        Paragraph::new(lines).block(theme::rounded_block(" Command Palette (Ctrl+K) ", true)),
        area,
    );
}

fn render_help_modal(frame: &mut Frame, scroll: u16) {
    let outer = frame.area();
    let w = 62u16.min(outer.width.saturating_sub(4)).max(24);
    let h = 19u16.min(outer.height.saturating_sub(2)).max(9);
    let x = outer.x + outer.width.saturating_sub(w) / 2;
    let y = outer.y + outer.height.saturating_sub(h) / 2;
    let area = Rect::new(x, y, w, h);

    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Global", theme::title())),
        Line::from("  1-4 / Tab        Switch tabs (Alt+1-4 in input)"),
        Line::from("  Ctrl+K           Open fuzzy command palette"),
        Line::from("  r / ? / q        Refresh / Help / Quit"),
        Line::from(Span::styled("Status", theme::title())),
        Line::from("  j/k / Enter      Select / Act on catalog row"),
        Line::from("  p / s / c / m    Pull / Serve / Console / Models"),
        Line::from(Span::styled("Models", theme::title())),
        Line::from("  j/k / / / f      Move / Search / Filter"),
        Line::from("  Enter / p / P /d Act / Pull / Pull HF / Delete"),
        Line::from(Span::styled("Console", theme::title())),
        Line::from("  i / m / t / h    Type / Model / Think / Hide"),
        Line::from("  /clear /think    Inline slash commands"),
        Line::from(Span::styled("System", theme::title())),
        Line::from("  j/k / ←/→/Enter  Browse & save quick settings"),
        Line::raw(""),
        Line::from(Span::styled("Press Esc or ? to close.", theme::label())),
    ];
    let block = theme::rounded_block(" Shortcuts ", true);
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let para = Paragraph::new(lines).wrap(Wrap { trim: false });
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(para.block(block).scroll((clamped, 0)), area);
}
