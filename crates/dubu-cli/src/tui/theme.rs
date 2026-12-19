use ratatui::style::{Color, Modifier, Style};

pub(crate) const ACCENT: Color = Color::Cyan;
pub(crate) const OK: Color = Color::Green;
pub(crate) const WARN: Color = Color::Yellow;
pub(crate) const ERROR: Color = Color::Red;
pub(crate) const MUTED: Color = Color::DarkGray;
pub(crate) const TEXT: Color = Color::White;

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

pub(crate) fn tab_active() -> Style {
    Style::default()
        .fg(Color::Black)
        .bg(ACCENT)
        .add_modifier(Modifier::BOLD)
}

pub(crate) fn tab_inactive() -> Style {
    Style::default().fg(MUTED)
}

pub(crate) fn row_selected() -> Style {
    Style::default()
        .fg(TEXT)
        .bg(Color::Rgb(30, 58, 72))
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

pub(crate) fn key_hint() -> Style {
    Style::default().fg(ACCENT).add_modifier(Modifier::BOLD)
}

pub(crate) fn reasoning() -> Style {
    Style::default().fg(MUTED).add_modifier(Modifier::ITALIC)
}
