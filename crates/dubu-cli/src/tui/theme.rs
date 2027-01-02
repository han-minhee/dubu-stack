use ratatui::style::{Color, Modifier, Style};
use ratatui::widgets::{Block, BorderType, Borders};

pub(crate) const ACCENT: Color = Color::Cyan;
pub(crate) const ACCENT_SOFT: Color = Color::Rgb(110, 210, 225);
pub(crate) const OK: Color = Color::Green;
pub(crate) const WARN: Color = Color::Yellow;
pub(crate) const ERROR: Color = Color::Red;
pub(crate) const MUTED: Color = Color::DarkGray;
pub(crate) const TEXT: Color = Color::White;
pub(crate) const SURFACE_SEL: Color = Color::Rgb(26, 52, 68);
pub(crate) const SURFACE_PILL: Color = Color::Rgb(34, 46, 56);

pub(crate) fn title() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(crate) fn label() -> Style {
    Style::default().fg(MUTED)
}

pub(crate) fn value() -> Style {
    Style::default().fg(TEXT)
}

pub(crate) fn border() -> Style {
    Style::default().fg(MUTED)
}

pub(crate) fn border_focused() -> Style {
    Style::default().fg(ACCENT)
}

pub(crate) fn divider() -> Style {
    Style::default().fg(Color::Rgb(62, 74, 86))
}

pub(crate) fn tab_active() -> Style {
    Style::default()
        .fg(Color::Black)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}

pub(crate) fn tab_inactive() -> Style {
    Style::default().fg(TEXT)
}

pub(crate) fn pill_active() -> Style {
    Style::default()
        .fg(Color::Black)
        .bg(ACCENT_SOFT)
        .add_modifier(Modifier::BOLD)
}

pub(crate) fn pill_inactive() -> Style {
    Style::default().fg(MUTED).bg(SURFACE_PILL)
}

pub(crate) fn row_selected() -> Style {
    Style::default()
        .bg(SURFACE_SEL)
        .fg(TEXT)
        .add_modifier(Modifier::BOLD)
}

pub(crate) fn badge_ok() -> Style {
    Style::default().fg(OK).add_modifier(Modifier::BOLD)
}

pub(crate) fn badge_warn() -> Style {
    Style::default().fg(WARN).add_modifier(Modifier::BOLD)
}

pub(crate) fn badge_err() -> Style {
    Style::default().fg(ERROR).add_modifier(Modifier::BOLD)
}

pub(crate) fn badge_info() -> Style {
    Style::default().fg(ACCENT_SOFT)
}

pub(crate) fn key_hint() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(crate) fn reasoning() -> Style {
    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC)
}

pub(crate) fn meter_color(ratio: f64) -> Color {
    if ratio >= 0.90 {
        ERROR
    } else if ratio >= 0.72 {
        WARN
    } else {
        OK
    }
}

pub(crate) fn rounded_block<'a>(heading: impl Into<String>, focused: bool) -> Block<'a> {
    Block::default()
        .title(heading.into())
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(if focused { border_focused() } else { border() })
        .title_style(if focused { title() } else { label() })
}
