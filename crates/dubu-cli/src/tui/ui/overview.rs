use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, Paragraph, Row, Sparkline, Table, TableState, Wrap};

use crate::fit::FitVerdict;
use crate::output;
use crate::tui::state::AppState;
use crate::tui::theme;
use crate::tui::ui::models::model_row;
use crate::tui::ui::{spec_line, spinner};

pub(super) fn render(frame: &mut Frame, app: &mut AppState, area: Rect) {
    let show_catalog = area.height >= 17;
    let show_gauges = area.height >= 10;
    let constraints = if show_catalog {
        vec![
            Constraint::Length(3),
            Constraint::Length(6),
            Constraint::Min(5),
        ]
    } else if show_gauges {
        vec![Constraint::Length(3), Constraint::Min(4)]
    } else {
        vec![Constraint::Min(4)]
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);

    let (cards_area, catalog_area) = if show_catalog {
        render_telemetry_strip(frame, app, rows[0]);
        (rows[1], Some(rows[2]))
    } else if show_gauges {
        render_telemetry_strip(frame, app, rows[0]);
        (rows[1], None)
    } else {
        (rows[0], None)
    };

    let wide = cards_area.width >= 76;
    let cards = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints([Constraint::Percentage(52), Constraint::Percentage(48)])
        .split(cards_area);

    render_spotlight_card(frame, app, cards[0]);
    render_server_card(frame, app, cards[1]);

    if let Some(cat_area) = catalog_area {
        app.home_table_area = cat_area;
        let header = Row::new(vec!["MODEL", "TYPE", "FIT", "SPEED", "STATUS"])
            .style(theme::label().add_modifier(Modifier::BOLD));
        let catalog_rows: Vec<Row> = app
            .models
            .iter()
            .map(|m| model_row(m, app.pulling_model.as_deref(), app.tick, true))
            .collect();
        let table = Table::new(
            catalog_rows,
            [
                Constraint::Min(18),
                Constraint::Length(7),
                Constraint::Length(8),
                Constraint::Length(11),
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
        frame.render_stateful_widget(table, cat_area, &mut tstate);
    }
}

fn render_telemetry_strip(frame: &mut Frame, app: &AppState, area: Rect) {
    let cols = if area.width >= 100 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Percentage(34),
                Constraint::Percentage(22),
                Constraint::Percentage(22),
                Constraint::Percentage(22),
            ])
            .split(area)
    } else if area.width >= 66 {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([
                Constraint::Percentage(46),
                Constraint::Percentage(27),
                Constraint::Percentage(27),
            ])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(100)])
            .split(area)
    };

    let total = app.hardware.total_ram_gib.max(0.1);
    let mem_ratio = app.telemetry.ram_ratio(app.hardware.allocatable_gib, total);
    let mem_label = match (app.telemetry.ram_used_gib, app.telemetry.ram_total_gib) {
        (Some(u), Some(t)) if t > 0.0 => format!(
            "RAM {u:.0}/{t:.0}G · UMA {:.0}G",
            app.hardware.allocatable_gib
        ),
        _ => format!(
            "{:.1}/{:.1} GiB usable",
            app.hardware.allocatable_gib, app.hardware.total_ram_gib
        ),
    };
    let mem_gauge = Gauge::default()
        .block(theme::rounded_block(" Memory / UMA ", false))
        .gauge_style(
            Style::default()
                .fg(theme::meter_color(mem_ratio))
                .bg(theme::SURFACE_PILL),
        )
        .ratio(mem_ratio)
        .label(mem_label);
    frame.render_widget(mem_gauge, cols[0]);

    if cols.len() >= 2 {
        let cpu_pct = app.telemetry.cpu_pct.unwrap_or(0.0);
        let cpu_ratio = (cpu_pct / 100.0).clamp(0.0, 1.0);
        let cpu_label = match app.telemetry.cpu_pct {
            Some(p) => format!("{p:.0}%"),
            None => "—".to_owned(),
        };
        let cpu_gauge = Gauge::default()
            .block(theme::rounded_block(" CPU ", false))
            .gauge_style(
                Style::default()
                    .fg(theme::meter_color(cpu_ratio))
                    .bg(theme::SURFACE_PILL),
            )
            .ratio(cpu_ratio)
            .label(cpu_label);
        frame.render_widget(cpu_gauge, cols[1]);
    }

    if cols.len() >= 3 {
        let watts_text = app
            .telemetry
            .effective_watts()
            .map(|w| format!("{w:.1}W"))
            .unwrap_or_else(|| "—W".to_owned());
        let temp_text = app
            .telemetry
            .temp_c
            .map(|t| format!("{t:.0}°C"))
            .unwrap_or_else(|| "—°C".to_owned());
        let throttle = if app.telemetry.thermal_throttled {
            " THROT"
        } else {
            ""
        };
        let power_style = if app.telemetry.thermal_throttled {
            theme::badge_err()
        } else {
            theme::value()
        };
        frame.render_widget(
            Paragraph::new(Line::from(vec![Span::styled(
                format!(" {watts_text} · {temp_text}{throttle}"),
                power_style,
            )]))
            .block(theme::rounded_block(" Power / Thermal ", false)),
            cols[2],
        );
    }

    if cols.len() >= 4 {
        let data: Vec<u64> = if !app.telemetry.watts_history.is_empty() {
            app.telemetry.watts_history.iter().copied().collect()
        } else {
            app.telemetry.cpu_history.iter().copied().collect()
        };
        let spark_title = if !app.telemetry.watts_history.is_empty() {
            " Watts Trend "
        } else {
            " CPU Trend "
        };
        let spark = Sparkline::default()
            .block(theme::rounded_block(spark_title, false))
            .style(Style::default().fg(theme::ACCENT))
            .data(&data);
        frame.render_widget(spark, cols[3]);
    }
}

fn render_spotlight_card(frame: &mut Frame, app: &AppState, area: Rect) {
    let (card_title, model_lines) = if let Some((m, is_active)) = app.spotlight_model() {
        let title = if is_active {
            " Active Model "
        } else {
            " Recommended "
        };
        let (fit_text, fit_style) = match m.verdict {
            FitVerdict::FitsInUma => ("Fits UMA", theme::badge_ok()),
            FitVerdict::StreamsFromSsd { .. } => ("SSD stream", theme::badge_warn()),
            FitVerdict::DoesNotFit { .. } => ("Too big", theme::badge_err()),
        };
        let action_line = if is_active {
            Line::from(vec![
                Span::styled("c", theme::key_hint()),
                Span::styled(" Chat  ", theme::value()),
                Span::styled("m", theme::key_hint()),
                Span::styled(" Models  ", theme::value()),
                Span::styled("S", theme::key_hint()),
                Span::styled(" Settings", theme::value()),
            ])
        } else if m.installed {
            Line::from(vec![
                Span::styled("s", theme::key_hint()),
                Span::styled(
                    if app.managed_server_pid.is_some() {
                        " Stop  "
                    } else {
                        " Serve  "
                    },
                    theme::value(),
                ),
                Span::styled("m", theme::key_hint()),
                Span::styled(" Models", theme::value()),
            ])
        } else {
            Line::from(vec![
                Span::styled("p", theme::key_hint()),
                Span::styled(format!(" Pull {}  ", m.id), theme::value()),
                Span::styled("m", theme::key_hint()),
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
        area,
    );
}

fn render_server_card(frame: &mut Frame, app: &AppState, area: Rect) {
    let installed_count = app.models.iter().filter(|m| m.installed).count();
    let npu_line = if app.hardware.npu_ready {
        let live = if app.server.npu_gemm_ops > 0 {
            format!(
                " · {} ops · {:.1} TF/s",
                app.server.npu_gemm_ops,
                app.server.npu_measured_gflops / 1000.0
            )
        } else {
            String::new()
        };
        Line::from(vec![
            Span::styled("NPU  ", theme::label()),
            Span::styled(
                format!("{:.0} TOPS{live}", app.hardware.npu_tops),
                theme::badge_info(),
            ),
        ])
    } else {
        Line::from(vec![
            Span::styled("NPU  ", theme::label()),
            Span::styled("none (GPU fallback)", theme::label()),
        ])
    };
    let lines = if !app.server.reachable {
        let st = if app.managed_server_pid.is_some() {
            Line::from(Span::styled(
                format!("{} Starting local server…", spinner(app.tick)),
                theme::badge_warn(),
            ))
        } else {
            Line::from(Span::styled(
                format!(
                    "Offline · {installed_count} installed · {} USB4",
                    app.cluster.usb4_links.len()
                ),
                theme::label(),
            ))
        };
        vec![
            st,
            npu_line,
            Line::from(vec![
                Span::styled("s", theme::key_hint()),
                Span::styled(" serve  ·  ", theme::label()),
                Span::styled("S", theme::key_hint()),
                Span::styled(format!(" ssd={}", app.ssd_offload_label()), theme::label()),
            ]),
        ]
    } else {
        let mut v = vec![Line::from(vec![
            Span::styled("Live ", theme::badge_ok()),
            Span::styled(&app.server.url, theme::value()),
        ])];
        if let Some((used, max)) = app.kv_cache_usage() {
            let pct = (used as f64 / max as f64) * 100.0;
            v.push(Line::from(vec![
                Span::styled("KV   ", theme::label()),
                Span::styled(format!("{pct:.0}% ({used}/{max})"), theme::value()),
                Span::styled(
                    format!(" · {} in flight", app.server.requests_in_flight),
                    theme::label(),
                ),
            ]));
        } else {
            v.push(Line::from(vec![
                Span::styled("Req  ", theme::label()),
                Span::styled(
                    format!(
                        "{} live · {} total · {} tok",
                        app.server.requests_in_flight,
                        app.server.requests_total,
                        app.server.tokens_generated
                    ),
                    theme::value(),
                ),
            ]));
        }
        v.push(npu_line);
        if !app.server.models.is_empty() && area.height >= 6 {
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
            v.push(Line::from(Span::styled(
                names.join(", "),
                theme::badge_ok(),
            )));
        }
        v
    };
    frame.render_widget(
        Paragraph::new(lines)
            .block(theme::rounded_block(" Telemetry & Server ", false))
            .wrap(Wrap { trim: false }),
        area,
    );
}
