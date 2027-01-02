use std::io::IsTerminal;

use clap::builder::Styles;
use clap::builder::styling::{AnsiColor, Effects};
use serde_json::json;
use unicode_width::UnicodeWidthStr;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) enum BadgeLevel {
    Ok,
    Warn,
    Error,
    Muted,
}

pub(crate) fn use_color() -> bool {
    if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return false;
    }
    if std::env::var("CLICOLOR").ok().as_deref() == Some("0") {
        return false;
    }
    std::io::stdout().is_terminal()
}

pub(crate) fn clap_styles() -> Styles {
    Styles::styled()
        .header(AnsiColor::Cyan.on_default() | Effects::BOLD)
        .usage(AnsiColor::Cyan.on_default() | Effects::BOLD)
        .literal(AnsiColor::White.on_default() | Effects::BOLD)
        .placeholder(AnsiColor::Green.on_default())
        .error(AnsiColor::Red.on_default() | Effects::BOLD)
        .valid(AnsiColor::Green.on_default() | Effects::BOLD)
        .invalid(AnsiColor::Yellow.on_default() | Effects::BOLD)
}

fn paint(code: &str, text: &str) -> String {
    if use_color() && !text.is_empty() {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

pub(crate) fn bold(text: &str) -> String {
    paint("1", text)
}

pub(crate) fn dim(text: &str) -> String {
    paint("2", text)
}

pub(crate) fn cyan(text: &str) -> String {
    paint("36", text)
}

pub(crate) fn green(text: &str) -> String {
    paint("32", text)
}

pub(crate) fn yellow(text: &str) -> String {
    paint("33", text)
}

pub(crate) fn red(text: &str) -> String {
    paint("31", text)
}

pub(crate) fn status_badge(level: BadgeLevel, label: &str) -> String {
    match level {
        BadgeLevel::Ok => green(label),
        BadgeLevel::Warn => yellow(label),
        BadgeLevel::Error => red(label),
        BadgeLevel::Muted => dim(label),
    }
}

pub(crate) fn format_context(tokens: usize) -> String {
    if tokens >= 1_048_576 && tokens.is_multiple_of(1_048_576) {
        format!("{}M", tokens / 1_048_576)
    } else if tokens >= 1_000_000 && tokens.is_multiple_of(1_000_000) {
        format!("{}M", tokens / 1_000_000)
    } else if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}K", tokens / 1024)
    } else if tokens >= 1000 {
        format!("{:.0}K", tokens as f64 / 1000.0)
    } else {
        tokens.to_string()
    }
}

pub(crate) fn format_speed(tok_s: Option<f64>) -> String {
    match tok_s {
        Some(v) if v.is_finite() && v > 0.0 => format!("~{:.0} tok/s", v.max(1.0)),
        _ => "—".to_owned(),
    }
}

pub(crate) fn strip_ansi(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for next in chars.by_ref() {
                if ('@'..='~').contains(&next) {
                    break;
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn visual_width(input: &str) -> usize {
    UnicodeWidthStr::width(strip_ansi(input).as_str())
}

pub(crate) struct TableColumn<'a, Row> {
    pub heading: &'a str,
    pub value: Box<dyn Fn(&Row) -> String + 'a>,
}

impl<'a, Row> TableColumn<'a, Row> {
    pub fn new(heading: &'a str, value: impl Fn(&Row) -> String + 'a) -> Self {
        Self {
            heading,
            value: Box::new(value),
        }
    }
}

pub(crate) fn terminal_width() -> usize {
    #[cfg(feature = "tui")]
    if std::io::stdout().is_terminal() {
        return crossterm::terminal::size()
            .map(|(w, _)| usize::from(w))
            .unwrap_or(120);
    }
    #[cfg(not(feature = "tui"))]
    if std::io::stdout().is_terminal() {
        return 120;
    }
    usize::MAX
}

/// Borderless, two-space-separated table matching Magnitude's layout.
/// Automatically collapses to indented labeled fields when narrower than `max_width`.
pub(crate) fn render_table<Row>(
    rows: &[Row],
    columns: &[TableColumn<'_, Row>],
    max_width: usize,
) -> String {
    if rows.is_empty() || columns.is_empty() {
        return String::new();
    }
    let values: Vec<Vec<String>> = rows
        .iter()
        .map(|row| columns.iter().map(|col| (col.value)(row)).collect())
        .collect();
    let widths: Vec<usize> = columns
        .iter()
        .enumerate()
        .map(|(i, col)| {
            let max_cell = values
                .iter()
                .map(|r| visual_width(&r[i]))
                .max()
                .unwrap_or(0);
            col.heading.len().max(max_cell)
        })
        .collect();
    let total_width: usize =
        widths.iter().sum::<usize>() + columns.len().saturating_sub(1).saturating_mul(2);

    if total_width > max_width {
        let label_width = columns.iter().map(|c| c.heading.len()).max().unwrap_or(0);
        let mut blocks = Vec::with_capacity(values.len());
        for row in &values {
            let mut lines = Vec::with_capacity(columns.len());
            for (i, col) in columns.iter().enumerate() {
                let pad = label_width.saturating_sub(col.heading.len());
                let heading = dim(&format!("{}{}", col.heading, " ".repeat(pad)));
                lines.push(format!("  {heading}  {}", row[i]));
            }
            blocks.push(lines.join("\n"));
        }
        return format!("{}\n", blocks.join("\n\n"));
    }

    let format_line = |cells: &[String], styled_header: bool| -> String {
        let last = cells.len().saturating_sub(1);
        cells
            .iter()
            .enumerate()
            .map(|(i, cell)| {
                let display = if styled_header {
                    dim(cell)
                } else {
                    cell.clone()
                };
                if i == last {
                    display
                } else {
                    let pad = widths[i].saturating_sub(visual_width(cell));
                    format!("{display}{}", " ".repeat(pad))
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
    };

    let headings: Vec<String> = columns.iter().map(|c| c.heading.to_owned()).collect();
    let mut lines = Vec::with_capacity(values.len() + 1);
    lines.push(format_line(&headings, true));
    for row in &values {
        lines.push(format_line(row, false));
    }
    format!("{}\n", lines.join("\n"))
}

pub(crate) fn render_fields(fields: &[(&str, String)]) -> String {
    let width = fields
        .iter()
        .map(|(label, _)| visual_width(label))
        .max()
        .unwrap_or(0);
    let mut out = String::new();
    for (label, value) in fields {
        let pad = width.saturating_sub(visual_width(label));
        out.push_str(&format!("  {}{}  {}\n", label, " ".repeat(pad), value));
    }
    out
}

pub(crate) fn render_section(title: &str, fields: &[(&str, String)]) -> String {
    if fields.is_empty() {
        return String::new();
    }
    format!("{}\n{}", cyan(&bold(title)), render_fields(fields))
}

pub(crate) fn render_progress_bar(ratio: f64, width: usize, label: &str) -> String {
    let clamped = if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let w = width.max(6);
    let filled = (clamped * w as f64).round() as usize;
    let filled = filled.min(w);
    let empty = w.saturating_sub(filled);
    let bar = format!("{}{}", "█".repeat(filled), "░".repeat(empty));
    let colored = if clamped >= 0.90 {
        red(&bar)
    } else if clamped >= 0.72 {
        yellow(&bar)
    } else {
        cyan(&bar)
    };
    if label.is_empty() {
        colored
    } else {
        format!("{colored} {label}")
    }
}

pub(crate) fn actionable_error_hint(err: &anyhow::Error) -> Option<&'static str> {
    let msg = format!("{err:#}").to_ascii_lowercase();
    if msg.contains("connection refused")
        || msg.contains("failed to connect")
        || msg.contains("server is unreachable")
    {
        Some("Start a local server with `dubu serve` (or pass `--url http://<host>:<port>`).")
    } else if msg.contains("model not found")
        || msg.contains("no model installed")
        || msg.contains("not registered")
    {
        Some("Run `dubu models --fit` to pick a fitting model, then `dubu pull <model>`.")
    } else if msg.contains("out of memory") || msg.contains("does not fit") || msg.contains("oom") {
        Some(
            "Try a smaller size tier (`dubu models --fit`), lower `--ctx`, or `-s ssd.offload=always`.",
        )
    } else if msg.contains("unknown backend") || msg.contains("unsupported backend") {
        Some("Use `--backend auto` or check available devices with `dubu doctor`.")
    } else if msg.contains("unauthorized") || msg.contains("401") || msg.contains("api key") {
        Some(
            "Set `DUBU_API_KEY` / `DUBU_ADMIN_KEY` (or configure `server.api_key_file` in dubu.toml).",
        )
    } else if msg.contains("permission denied") && msg.contains("kfd") {
        Some("Add your user to the `render`/`video` groups, then re-login or run `dubu doctor`.")
    } else {
        None
    }
}

pub(crate) fn render_json_error(err: &anyhow::Error, code: &str) -> String {
    let mut error_obj = json!({
        "message": format!("{err:#}"),
        "code": code,
    });
    if let Some(hint) = actionable_error_hint(err)
        && let Some(map) = error_obj.as_object_mut()
    {
        map.insert("hint".to_owned(), json!(hint));
    }
    let doc = json!({ "error": error_obj });
    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| {
        format!(
            "{{\"error\":{{\"message\":\"{}\",\"code\":\"{code}\"}}}}",
            err.to_string().replace('"', "\\\"")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_and_speed_formatting() {
        assert_eq!(format_context(512), "512");
        assert_eq!(format_context(4096), "4K");
        assert_eq!(format_context(32768), "32K");
        assert_eq!(format_context(131072), "128K");
        assert_eq!(format_context(1_048_576), "1M");
        assert_eq!(format_speed(None), "—");
        assert_eq!(format_speed(Some(42.4)), "~42 tok/s");
        assert_eq!(format_speed(Some(0.2)), "~1 tok/s");
    }

    #[test]
    fn table_renders_borderless_and_collapses_when_narrow() {
        let rows = vec![("qwen3-0.6b", "0.6 GiB"), ("gemma-4-31b", "17.1 GiB")];
        let cols = [
            TableColumn::new("MODEL ID", |r: &(&str, &str)| r.0.to_owned()),
            TableColumn::new("SIZE", |r: &(&str, &str)| r.1.to_owned()),
        ];
        let wide = render_table(&rows, &cols, 80);
        assert!(wide.contains("MODEL ID"));
        assert!(wide.contains("qwen3-0.6b"));
        assert!(!wide.contains('|'));
        assert!(!wide.contains("---"));

        let narrow = strip_ansi(&render_table(&rows, &cols, 10));
        assert!(narrow.contains("  MODEL ID"));
        assert!(narrow.contains("  SIZE"));
        assert!(narrow.contains("\n\n"));
    }

    #[test]
    fn strip_ansi_preserves_text_and_width() {
        let styled = "\x1b[32mok\x1b[0m";
        assert_eq!(strip_ansi(styled), "ok");
        assert_eq!(visual_width(styled), 2);
    }

    #[test]
    fn json_error_envelope_is_valid_json() {
        let err = anyhow::anyhow!("model not found");
        let parsed: serde_json::Value =
            serde_json::from_str(&render_json_error(&err, "not_found")).unwrap();
        assert_eq!(parsed["error"]["code"], "not_found");
        assert_eq!(parsed["error"]["message"], "model not found");
    }
}
