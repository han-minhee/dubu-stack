mod chat;
mod cluster;
mod logs;
mod modals;
mod models;
mod overview;

pub(crate) use self::modals::render_exit_modal;

use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use unicode_width::UnicodeWidthStr;

use crate::tui::state::{AppState, InputMode, Tab};
use crate::tui::theme;

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

pub(super) fn spinner(tick: u64) -> &'static str {
    SPINNER[(tick as usize) % SPINNER.len()]
}

pub(super) fn clean_adapter_name(raw: &str) -> String {
    raw.replace("(R)", "")
        .replace("(TM)", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

pub(super) fn short_port_label(url: &str) -> String {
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

pub(super) fn wrapped_line_count(lines: &[Line<'_>], max_width: u16) -> usize {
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

pub(super) fn spec_line(
    size_gib: Option<f64>,
    context: Option<usize>,
    speed: Option<f64>,
) -> String {
    let mut parts = Vec::new();
    if let Some(g) = size_gib {
        parts.push(format!("{g:.1} GiB"));
    }
    if let Some(ctx) = context {
        parts.push(format!("{} ctx", crate::output::format_context(ctx)));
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

pub(crate) fn render(frame: &mut Frame, app: &mut AppState) {
    app.home_table_area = Rect::default();
    app.models_table_area = Rect::default();
    app.models_filter_area = Rect::default();

    let outer = frame.area();
    let header_h = if outer.height >= 12 { 3 } else { 2 };
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(header_h),
            Constraint::Min(4),
            Constraint::Length(1),
        ])
        .split(outer);

    render_header(frame, app, root[0]);
    match app.tab {
        Tab::Overview => overview::render(frame, app, root[1]),
        Tab::Models => models::render(frame, app, root[1]),
        Tab::Chat => chat::render(frame, app, root[1]),
        Tab::Cluster => cluster::render(frame, app, root[1]),
        Tab::Logs => logs::render(frame, app, root[1]),
    }
    render_footer(frame, app, root[2]);

    if app.input_mode == InputMode::PullCustom {
        modals::render_pull_modal(frame, &app.pull_input);
    } else if app.input_mode == InputMode::Settings {
        modals::render_settings_modal(frame, app);
    } else if let Some(ref palette) = app.palette {
        modals::render_palette_modal(frame, palette);
    } else if app.show_help {
        modals::render_help_modal(frame, app.help_scroll);
    }
}

fn render_header(frame: &mut Frame, app: &AppState, area: Rect) {
    let constraints = if area.height >= 3 {
        vec![
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Length(1),
        ]
    } else {
        vec![Constraint::Length(1), Constraint::Length(1)]
    };
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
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
        .constraints([Constraint::Min(6), Constraint::Length(badge_w)])
        .split(rows[0]);

    let adapter = clean_adapter_name(&app.hardware.adapter);
    let hw_info = if top_cols[0].width >= 60 {
        let npu_tag = if app.hardware.npu_ready && top_cols[0].width >= 82 {
            format!(" · NPU {:.0}T", app.hardware.npu_tops)
        } else {
            String::new()
        };
        let usb_tag = if !app.cluster.usb4_links.is_empty() && top_cols[0].width >= 96 {
            format!(" · {}×USB4", app.cluster.usb4_links.len())
        } else {
            String::new()
        };
        format!(
            "  {adapter} · {:.0} GiB{npu_tag}{usb_tag}",
            app.hardware.total_ram_gib
        )
    } else {
        format!("  {:.0} GiB", app.hardware.total_ram_gib)
    };
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(" DUBU ", theme::tab_active()),
            Span::styled(hw_info, theme::label()),
        ])),
        top_cols[0],
    );
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(badge_text, badge_style))),
        top_cols[1],
    );

    let compact_tabs = rows[1].width < 68;
    let mut tab_spans = Vec::new();
    for tab in Tab::ALL {
        let label = if compact_tabs {
            format!(
                "{} {}",
                tab.index() + 1,
                &tab.title()[..3.min(tab.title().len())]
            )
        } else {
            tab.label()
        };
        if tab == app.tab {
            tab_spans.push(Span::styled(label, theme::tab_active()));
        } else {
            tab_spans.push(Span::styled(label, theme::tab_inactive()));
        }
        tab_spans.push(Span::raw(" "));
    }
    if let Some(ref pulling) = app.pulling_model {
        tab_spans.push(Span::styled(
            format!(" {} {pulling}…", spinner(app.tick)),
            theme::badge_warn(),
        ));
    } else if let Some(ref benching) = app.benching_model {
        tab_spans.push(Span::styled(
            format!(" {} bench {benching}…", spinner(app.tick)),
            theme::badge_info(),
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(tab_spans)), rows[1]);

    if rows.len() >= 3 {
        let rule = "─".repeat(usize::from(rows[2].width));
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(rule, theme::divider()))),
            rows[2],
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
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                Span::styled(" ", style),
                Span::styled(toast.message.as_str(), style),
            ])),
            area,
        );
        return;
    }

    let hints = match app.input_mode {
        InputMode::Search => "Enter keep  Esc clear",
        InputMode::PullCustom => "Enter pull  Esc cancel  Ctrl+U clear",
        InputMode::Settings => "j/k move  ←/→/Enter change & save  Esc close",
        InputMode::ChatInput => "Enter send  Esc exit  Alt+1-5 tabs  Ctrl+U clear",
        InputMode::ConfirmDelete(_) => "y confirm  n/Esc cancel",
        InputMode::Normal => {
            if area.width < 72 {
                "1-5 tabs  Ctrl+K palette  S cfg  ? help  q quit"
            } else {
                match app.tab {
                    Tab::Overview => {
                        "1-5 tabs  Ctrl+K palette  j/k move  Enter act  p pull  s serve  S cfg  ? help  q quit"
                    }
                    Tab::Models => {
                        "Ctrl+K  / search  f filter  p/P pull  Enter act  b bench  Q quant  d del  q quit"
                    }
                    Tab::Chat => {
                        "Ctrl+K  i type  m model  t think  h hide  x clear  j/k scroll  S cfg  q quit"
                    }
                    Tab::Cluster => {
                        "1-5 tabs  Ctrl+K palette  s start/stop server  r refresh  S cfg  ? help  q quit"
                    }
                    Tab::Logs => {
                        "1-5 tabs  Ctrl+K palette  f filter  x clear  j/k scroll  r refresh  q quit"
                    }
                }
            }
        }
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!(" {hints}"),
            theme::label(),
        ))),
        area,
    );
}
