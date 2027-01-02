use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, Wrap};

use crate::tui::state::{AppState, LogLevel};
use crate::tui::theme;
use crate::tui::ui::wrapped_line_count;

pub(super) fn render(frame: &mut Frame, app: &AppState, area: Rect) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Min(3)])
        .split(area);

    let filtered = app.filtered_logs();
    let header = Line::from(vec![
        Span::styled(" Filter: ", theme::label()),
        Span::styled(
            format!(" {} ", app.log_filter.label()),
            theme::pill_active(),
        ),
        Span::styled(
            format!("   {} entries   (f filter · x clear)", filtered.len()),
            theme::label(),
        ),
    ]);
    frame.render_widget(Paragraph::new(header), chunks[0]);

    let lines: Vec<Line> = if filtered.is_empty() {
        vec![Line::from(Span::styled(
            "No log entries match the current filter.",
            theme::label(),
        ))]
    } else {
        filtered
            .iter()
            .map(|e| {
                let (lvl, style) = match e.level {
                    LogLevel::Info => ("INFO", theme::badge_info()),
                    LogLevel::Warn => ("WARN", theme::badge_warn()),
                    LogLevel::Error => ("ERR ", theme::badge_err()),
                };
                Line::from(vec![
                    Span::styled(format!("[{:>5}] ", e.tick), theme::label()),
                    Span::styled(format!("{lvl} "), style),
                    Span::styled(e.message.as_str(), theme::value()),
                ])
            })
            .collect()
    };

    let block = theme::rounded_block(" Logs & Console ", true);
    let inner = block.inner(chunks[1]);
    let total_lines = wrapped_line_count(&lines, inner.width);
    let max_scroll = total_lines.saturating_sub(usize::from(inner.height));
    let scroll_y = max_scroll
        .saturating_sub(usize::from(app.log_scroll))
        .min(usize::from(u16::MAX)) as u16;
    frame.render_widget(
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .block(block)
            .scroll((scroll_y, 0)),
        chunks[1],
    );
    if max_scroll > 0 {
        let mut sb = ScrollbarState::new(max_scroll).position(usize::from(scroll_y));
        frame.render_stateful_widget(
            Scrollbar::new(ScrollbarOrientation::VerticalRight),
            chunks[1],
            &mut sb,
        );
    }
}
