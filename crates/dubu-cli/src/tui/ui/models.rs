use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Gauge, Paragraph, Row, Table, TableState, Wrap};

use crate::cmd::models_matrix::ModelVariant;
use crate::fit::{FitVerdict, ModelAssessment};
use crate::tui::state::{AppState, InputMode, ModelFilter, ModelPrimaryAction, model_variant};
use crate::tui::theme;
use crate::tui::ui::{spec_line, spinner};

fn fit_cell(verdict: &FitVerdict, variant: ModelVariant) -> Cell<'static> {
    if variant == ModelVariant::Media {
        return Cell::from(Span::styled("MEDIA", theme::badge_info()));
    }
    match verdict {
        FitVerdict::FitsInUma => Cell::from(Span::styled("UMA", theme::badge_ok())),
        FitVerdict::StreamsFromSsd { .. } => Cell::from(Span::styled("SSD", theme::badge_warn())),
        FitVerdict::DoesNotFit { .. } => Cell::from(Span::styled("Too big", theme::badge_err())),
    }
}

fn type_cell(variant: ModelVariant) -> Cell<'static> {
    match variant {
        ModelVariant::Standard => Cell::from(Span::styled("std", theme::label())),
        ModelVariant::Uncensored => Cell::from(Span::styled("uncens", theme::badge_warn())),
        ModelVariant::Media => Cell::from(Span::styled("media", theme::badge_info())),
    }
}

fn status_cell(
    m: &ModelAssessment,
    pulling: Option<&str>,
    benching: Option<&str>,
    tick: u64,
) -> Cell<'static> {
    if pulling == Some(m.id.as_str()) {
        Cell::from(Span::styled(
            format!("{} Pull", spinner(tick)),
            theme::badge_warn(),
        ))
    } else if benching == Some(m.id.as_str()) {
        Cell::from(Span::styled(
            format!("{} Bench", spinner(tick)),
            theme::badge_info(),
        ))
    } else if m.loaded {
        Cell::from(Span::styled("● Live", theme::badge_ok()))
    } else if m.installed {
        Cell::from(Span::styled("✓ Local", theme::badge_ok()))
    } else {
        Cell::from(Span::styled("Hub", theme::label()))
    }
}

pub(super) fn model_row(
    m: &ModelAssessment,
    pulling: Option<&str>,
    tick: u64,
    compact: bool,
) -> Row<'static> {
    model_row_with_bench(m, pulling, None, tick, compact)
}

fn model_row_with_bench(
    m: &ModelAssessment,
    pulling: Option<&str>,
    benching: Option<&str>,
    tick: u64,
    compact: bool,
) -> Row<'static> {
    let variant = model_variant(m);
    let name = if m.recommended {
        format!("{} ★", m.id)
    } else {
        m.id.clone()
    };
    let speed = match m.est_decode_tok_s {
        Some(s) if s.is_finite() && s > 0.0 => format!("~{:.0} t/s", s.max(1.0)),
        _ => "—".to_owned(),
    };
    if compact {
        Row::new(vec![
            Cell::from(name),
            type_cell(variant),
            fit_cell(&m.verdict, variant),
            Cell::from(speed),
            status_cell(m, pulling, benching, tick),
        ])
    } else {
        let size = m
            .size_gib
            .map(|g| format!("{g:.1}G"))
            .unwrap_or_else(|| "—".to_owned());
        Row::new(vec![
            Cell::from(name),
            type_cell(variant),
            Cell::from(size),
            fit_cell(&m.verdict, variant),
            Cell::from(speed),
            status_cell(m, pulling, benching, tick),
        ])
    }
}

pub(super) fn render(frame: &mut Frame, app: &mut AppState, area: Rect) {
    let outer = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(4)])
        .split(area);
    app.models_filter_area = outer[0];

    let filter_line = match &app.input_mode {
        InputMode::ConfirmDelete(id) => Line::from(vec![
            Span::styled(
                format!(" Delete '{id}' and cached files? "),
                theme::badge_err(),
            ),
            Span::styled("[y] Yes  [n/Esc] Cancel", theme::key_hint()),
        ]),
        InputMode::Search => Line::from(vec![
            Span::styled(" Search: ", theme::title()),
            Span::styled(&app.search_query, theme::value()),
            Span::styled("▏", theme::title()),
            Span::styled("  (Enter keep · Esc clear)", theme::label()),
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
    let show_inspector = outer[1].width >= 72 || outer[1].height >= 12;
    let body = if !show_inspector {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Min(4)])
            .split(outer[1])
    } else if wide {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(63), Constraint::Percentage(37)])
            .split(outer[1])
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Percentage(56), Constraint::Percentage(44)])
            .split(outer[1])
    };
    app.models_table_area = body[0];

    let filtered = app.filtered_models();
    let compact = body[0].width < 68;
    let header = if compact {
        Row::new(vec!["MODEL", "TYPE", "FIT", "SPEED", "STATUS"])
    } else {
        Row::new(vec!["MODEL", "TYPE", "SIZE", "FIT", "SPEED", "STATUS"])
    }
    .style(theme::label().add_modifier(Modifier::BOLD));

    let rows: Vec<Row> = filtered
        .iter()
        .map(|m| {
            model_row_with_bench(
                m,
                app.pulling_model.as_deref(),
                app.benching_model.as_deref(),
                app.tick,
                compact,
            )
        })
        .collect();

    let widths: Vec<Constraint> = if compact {
        vec![
            Constraint::Min(16),
            Constraint::Length(7),
            Constraint::Length(8),
            Constraint::Length(9),
            Constraint::Length(9),
        ]
    } else {
        vec![
            Constraint::Min(20),
            Constraint::Length(7),
            Constraint::Length(7),
            Constraint::Length(8),
            Constraint::Length(10),
            Constraint::Length(9),
        ]
    };

    let table = Table::new(rows, widths)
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

    if body.len() >= 2 {
        render_inspector(frame, app, body[1]);
    }
}

fn render_inspector(frame: &mut Frame, app: &AppState, area: Rect) {
    let block = theme::rounded_block(" Details & Actions ", false);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let Some(m) = app.selected_model_assessment() else {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(
                "No matching models. Press P to pull an HF repo.",
                theme::label(),
            ))),
            inner,
        );
        return;
    };

    let variant = model_variant(m);
    let (fit_text, fit_color, fit_style) = match m.verdict {
        FitVerdict::FitsInUma => ("Fits in UMA", theme::OK, theme::badge_ok()),
        FitVerdict::StreamsFromSsd { .. } => ("Streams from SSD", theme::WARN, theme::badge_warn()),
        FitVerdict::DoesNotFit { .. } => ("Too large", theme::ERROR, theme::badge_err()),
    };
    let show_bar = inner.height >= 6;
    let parts = Layout::default()
        .direction(Direction::Vertical)
        .constraints(if show_bar {
            [Constraint::Length(1), Constraint::Min(3)]
        } else {
            [Constraint::Length(0), Constraint::Min(1)]
        })
        .split(inner);

    if show_bar {
        let need = m.weights_gib + m.kv_est_gib + m.overhead_gib;
        let avail = app.hardware.allocatable_gib.max(0.1);
        let ratio = (need / avail).clamp(0.0, 1.0);
        frame.render_widget(
            Gauge::default()
                .gauge_style(Style::default().fg(fit_color).bg(theme::SURFACE_PILL))
                .ratio(ratio)
                .label(format!("{need:.1} / {avail:.1} GiB")),
            parts[0],
        );
    }

    let mut lines = vec![
        Line::from(vec![
            Span::styled(&m.id, theme::title()),
            Span::styled(format!("  [{}]", variant.short_label()), theme::label()),
        ]),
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
        ModelPrimaryAction::OpenChat => "Enter:Chat  u:Unload",
        ModelPrimaryAction::LoadOnServer => "Enter:Load",
        ModelPrimaryAction::StartServer => "Enter:Serve",
        ModelPrimaryAction::Pull => "Enter:Pull",
    };
    let tail = if m.installed {
        "  b:Bench  Q:Quant  d:Del"
    } else {
        "  P:Pull HF  b:Bench  Q:Quant"
    };
    lines.push(Line::raw(""));
    lines.push(Line::from(Span::styled(
        format!("{primary_hint}{tail}"),
        theme::key_hint(),
    )));
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), parts[1]);
}
