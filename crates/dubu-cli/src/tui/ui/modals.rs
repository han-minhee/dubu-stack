use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Clear, Paragraph, Row, Table, TableState, Wrap};

use crate::tui::palette::PaletteState;
use crate::tui::state::AppState;
use crate::tui::theme;
use crate::tui::ui::wrapped_line_count;

pub(crate) fn render_exit_modal(frame: &mut Frame, remember: bool) {
    let outer = frame.area();
    let w = outer.width.min(52);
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

pub(super) fn render_pull_modal(frame: &mut Frame, input: &str) {
    let outer = frame.area();
    let w = 60u16.min(outer.width.saturating_sub(2)).max(24);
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
            "Alias, owner/repo, or owner/repo:file.gguf",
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

pub(super) fn render_settings_modal(frame: &mut Frame, app: &AppState) {
    let outer = frame.area();
    let w = 66u16.min(outer.width.saturating_sub(2)).max(32);
    let h = 15u16.min(outer.height.saturating_sub(2)).max(8);
    let area = Rect::new(
        outer.x + outer.width.saturating_sub(w) / 2,
        outer.y + outer.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, area);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(3)])
        .split(area);

    let rows: Vec<Row> = app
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
    let table = Table::new(rows, [Constraint::Min(14), Constraint::Length(18)])
        .row_highlight_style(theme::row_selected())
        .highlight_symbol("▸ ")
        .block(theme::rounded_block(
            " Quick Settings (←/→/Enter save, Esc close) ",
            true,
        ));
    let mut sstate = TableState::default().with_selected(if app.settings.is_empty() {
        None
    } else {
        Some(app.selected_setting.min(app.settings.len() - 1))
    });
    frame.render_stateful_widget(table, chunks[0], &mut sstate);

    let desc = if let Some(item) = app.settings.get(app.selected_setting) {
        Line::from(vec![
            Span::styled(format!("{} = ", item.key), theme::title()),
            Span::styled(item.value_description(), theme::value()),
        ])
    } else {
        Line::from(Span::styled("No settings available.", theme::label()))
    };
    frame.render_widget(
        Paragraph::new(desc)
            .block(theme::rounded_block(" About ", false))
            .wrap(Wrap { trim: false }),
        chunks[1],
    );
}

pub(super) fn render_palette_modal(frame: &mut Frame, palette: &PaletteState) {
    let outer = frame.area();
    let w = 58u16.min(outer.width.saturating_sub(2)).max(26);
    let items = palette.filtered();
    let max_rows = items.len().clamp(1, 10) as u16;
    let h = (max_rows + 4).min(outer.height.saturating_sub(2)).max(6);
    let area = Rect::new(
        outer.x + outer.width.saturating_sub(w) / 2,
        outer.y + outer.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, area);
    let label_w = usize::from(w.saturating_sub(14)).max(12);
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
                Span::styled(format!(" {:<width$}", item.label, width = label_w), style),
                Span::styled(format!("{:>8}", item.hint), theme::key_hint()),
            ]));
        }
    }
    frame.render_widget(
        Paragraph::new(lines).block(theme::rounded_block(" Command Palette (Ctrl+K) ", true)),
        area,
    );
}

pub(super) fn render_help_modal(frame: &mut Frame, scroll: u16) {
    let outer = frame.area();
    let w = 60u16.min(outer.width.saturating_sub(2)).max(24);
    let h = 21u16.min(outer.height.saturating_sub(2)).max(9);
    let area = Rect::new(
        outer.x + outer.width.saturating_sub(w) / 2,
        outer.y + outer.height.saturating_sub(h) / 2,
        w,
        h,
    );
    frame.render_widget(Clear, area);
    let lines = vec![
        Line::from(Span::styled("Global", theme::title())),
        Line::from("  1-5 / Tab        Switch tabs (Alt+1-5 in input)"),
        Line::from("  Ctrl+K / S       Command palette / Quick Settings"),
        Line::from("  r / ? / q        Refresh / Help / Quit"),
        Line::from(Span::styled("Overview", theme::title())),
        Line::from("  j/k / Enter      Select / Act on catalog row"),
        Line::from("  p / s / c / m    Pull / Serve / Chat / Models"),
        Line::from(Span::styled("Models", theme::title())),
        Line::from("  / / f            Search / Filter (All/Fit/Uncens/Media)"),
        Line::from("  Enter / p / P    Act / Pull / Pull custom HF"),
        Line::from("  b / Q / u / d    Bench / Quant hint / Unload / Delete"),
        Line::from(Span::styled("Chat", theme::title())),
        Line::from("  i / m / t / h    Type / Model / Think / Hide"),
        Line::from("  /clear /think    Inline slash commands"),
        Line::from(Span::styled("Cluster & Logs", theme::title())),
        Line::from("  s (Cluster)      Start or stop local server"),
        Line::from("  f / x / j/k      Filter / Clear / Scroll logs"),
        Line::raw(""),
        Line::from(Span::styled("Press Esc or ? to close.", theme::label())),
    ];
    let block = theme::rounded_block(" Shortcuts ", true);
    let inner = block.inner(area);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let clamped = usize::from(scroll)
        .min(max_scroll)
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .block(block)
            .scroll((clamped, 0)),
        area,
    );
}
