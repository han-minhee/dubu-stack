use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::Modifier;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, Table, Wrap};

use crate::tui::state::AppState;
use crate::tui::theme;

pub(super) fn render(frame: &mut Frame, app: &AppState, area: Rect) {
    let wide = area.width >= 88;
    let panes = Layout::default()
        .direction(if wide {
            Direction::Horizontal
        } else {
            Direction::Vertical
        })
        .constraints(if wide {
            [Constraint::Percentage(46), Constraint::Percentage(54)]
        } else {
            [Constraint::Percentage(48), Constraint::Percentage(52)]
        })
        .split(area);

    let role = if app.cluster.world_size <= 1 {
        "standalone".to_owned()
    } else if app.cluster.rank == 0 {
        format!("head (rank 0/{})", app.cluster.world_size)
    } else {
        format!(
            "worker (rank {}/{})",
            app.cluster.rank, app.cluster.world_size
        )
    };
    let profile = app.cluster.profile.as_deref().unwrap_or("auto");
    let split = app
        .cluster
        .layer_split
        .as_ref()
        .map(|v| format!("{v:?}"))
        .unwrap_or_else(|| "auto".to_owned());

    let mut topo_lines = vec![
        Line::from(vec![
            Span::styled("Role       ", theme::label()),
            Span::styled(role, theme::title()),
        ]),
        Line::from(vec![
            Span::styled("Mode       ", theme::label()),
            Span::styled(&app.cluster.mode, theme::value()),
            Span::styled("  ·  Transport ", theme::label()),
            Span::styled(&app.cluster.transport, theme::badge_info()),
        ]),
        Line::from(vec![
            Span::styled("Profile    ", theme::label()),
            Span::styled(profile, theme::value()),
            Span::styled("  ·  Wire ", theme::label()),
            Span::styled(&app.cluster.wire_dtype, theme::value()),
        ]),
        Line::from(vec![
            Span::styled("Bootstrap  ", theme::label()),
            Span::styled(&app.cluster.bootstrap, theme::value()),
        ]),
        Line::from(vec![
            Span::styled("TP/PP      ", theme::label()),
            Span::styled(
                format!("world={} split={split}", app.cluster.world_size),
                theme::value(),
            ),
        ]),
        Line::raw(""),
        Line::from(vec![
            Span::styled("Gateway    ", theme::label()),
            Span::styled(
                if app.server.reachable {
                    format!(
                        "● {} ({}/{} slots free)",
                        app.server.url,
                        app.server.available_request_slots,
                        app.server.max_concurrent_requests
                    )
                } else {
                    "○ offline (press s to serve)".to_owned()
                },
                if app.server.reachable {
                    theme::badge_ok()
                } else {
                    theme::label()
                },
            ),
        ]),
    ];
    if area.height >= 18 {
        topo_lines.push(Line::raw(""));
        topo_lines.push(Line::from(Span::styled(
            "API: /v1/chat/completions · /v1/responses · /v1/models",
            theme::badge_info(),
        )));
        topo_lines.push(Line::from(Span::styled(
            "Media: /v1/{images,videos,3d}/generations · /v1/audio/*",
            theme::label(),
        )));
        topo_lines.push(Line::from(Span::styled(
            "CLI: dubu cluster status | gateway | worker | init",
            theme::label(),
        )));
    }
    frame.render_widget(
        Paragraph::new(topo_lines)
            .block(theme::rounded_block(" Topology & Gateway ", false))
            .wrap(Wrap { trim: false }),
        panes[0],
    );

    if app.cluster.usb4_links.is_empty() {
        frame.render_widget(
            Paragraph::new(vec![
                Line::from(Span::styled(
                    "No USB4 / Thunderbolt links detected.",
                    theme::label(),
                )),
                Line::raw(""),
                Line::from(Span::styled(
                    "Connect a USB4/TB4 cable or override via DUBU_CLUSTER__USB4_ADDR.",
                    theme::label(),
                )),
            ])
            .block(theme::rounded_block(" USB4 / RDMA Links (0) ", true))
            .wrap(Wrap { trim: false }),
            panes[1],
        );
    } else {
        let header = Row::new(vec!["IFACE", "IPv4", "SPEED", "MTU", "KIND"])
            .style(theme::label().add_modifier(Modifier::BOLD));
        let rows: Vec<Row> = app
            .cluster
            .usb4_links
            .iter()
            .map(|l| {
                Row::new(vec![
                    Cell::from(Span::styled(l.name.clone(), theme::value())),
                    Cell::from(Span::styled(l.ipv4.to_string(), theme::badge_info())),
                    Cell::from(format!("{:.0}G", l.link_speed_gbps)),
                    Cell::from(l.mtu.to_string()),
                    Cell::from(format!("{:?}", l.kind)),
                ])
            })
            .collect();
        let table = Table::new(
            rows,
            [
                Constraint::Min(10),
                Constraint::Length(16),
                Constraint::Length(6),
                Constraint::Length(6),
                Constraint::Length(10),
            ],
        )
        .header(header)
        .block(theme::rounded_block(
            format!(" USB4 / RDMA Links ({}) ", app.cluster.usb4_links.len()),
            true,
        ));
        frame.render_widget(table, panes[1]);
    }
}
