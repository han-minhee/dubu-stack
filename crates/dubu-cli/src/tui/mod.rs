mod state;
mod theme;
mod ui;

use std::io::{self, BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind, MouseEvent,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use dubu_ops::{DubuPaths, HubConfig, ModelRegistry, ModelSpec, PullOptions, pull_model};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use tokio::sync::mpsc;

use crate::fit;
use crate::info_cmd;
use crate::server_client::{ChatStreamEvent, LiveServerStatus, ServerClient, resolve_server_url};
use crate::tui::state::{Action, AppState};

enum BgEvent {
    Key(crossterm::event::KeyEvent),
    Mouse(MouseEvent),
    Resize,
    Status(LiveServerStatus),
    PullDone(String, std::result::Result<String, String>),
    RemoveDone(String, std::result::Result<(), String>),
    ModelOpDone(String, std::result::Result<(), String>),
    Chat(ChatStreamEvent),
    Tick,
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        if let Err(err) = execute!(stdout, EnterAlternateScreen, EnableMouseCapture) {
            let _ = disable_raw_mode();
            return Err(err.into());
        }
        let orig_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
            orig_hook(info);
        }));
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
    }
}

fn parse_loopback_host_port(url: &str) -> Option<(String, u16)> {
    let stripped = url
        .trim()
        .strip_prefix("http://")
        .or_else(|| url.trim().strip_prefix("https://"))?;
    let host_port = stripped.split('/').next()?;
    let (host, port_str) = host_port.rsplit_once(':')?;
    let port = port_str.parse::<u16>().ok()?;
    let clean_host = host.trim_matches(['[', ']']);
    if matches!(clean_host, "127.0.0.1" | "localhost" | "::1") {
        Some((clean_host.to_owned(), port))
    } else {
        None
    }
}

fn refresh_status_async(client: ServerClient, tx: mpsc::UnboundedSender<BgEvent>) {
    tokio::spawn(async move {
        let _ = tx.send(BgEvent::Status(client.fetch_status().await));
    });
}

pub(crate) async fn run_tui(
    url_override: Option<String>,
    backend_arg: &str,
    config_path: Option<&Path>,
) -> Result<()> {
    let url = resolve_server_url(url_override.as_deref());
    let client = ServerClient::new(url.clone());

    // Initialize the compute device exactly once and reuse it for snapshot + sections.
    let dev = dubu_kernels::BackendPreference::parse(backend_arg)
        .and_then(dubu_kernels::UmaDevice::init)
        .ok();
    let hw = fit::probe_hardware_snapshot_with_device(dev.as_ref());
    let initial_status = client.fetch_status().await;
    let models = fit::collect_model_assessments(&hw, None, &initial_status.models);

    let (hw_sections, cfg_sections) = match dev.as_ref() {
        Some(dev) => {
            let (stack, npu) = info_cmd::resolve_stack_config(dev, config_path)
                .unwrap_or_else(|_| (dubu_core::StackConfig::default(), dubu_npu::probe_npu()));
            (
                info_cmd::build_hardware_sections(Some(dev), Some(&npu)),
                info_cmd::build_config_sections(dev, &stack),
            )
        }
        None => (
            info_cmd::build_hardware_sections(None, None),
            vec![(
                "Workspace".to_owned(),
                vec![(
                    "Home dir".to_owned(),
                    DubuPaths::resolve().home_dir.display().to_string(),
                )],
            )],
        ),
    };

    let mut app = AppState::new(hw, initial_status, models, cfg_sections, hw_sections);

    let _guard = TerminalGuard::enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend)?;
    terminal.clear()?;

    let (tx, mut rx) = mpsc::unbounded_channel::<BgEvent>();
    let stop_reader = Arc::new(AtomicBool::new(false));
    let reader_flag = Arc::clone(&stop_reader);
    let event_tx = tx.clone();
    std::thread::spawn(move || {
        let mut last_tick = Instant::now();
        while !reader_flag.load(Ordering::Relaxed) {
            if event::poll(Duration::from_millis(50)).unwrap_or(false)
                && let Ok(ev) = event::read()
            {
                match ev {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        let _ = event_tx.send(BgEvent::Key(key));
                    }
                    Event::Mouse(mouse) => {
                        let _ = event_tx.send(BgEvent::Mouse(mouse));
                    }
                    Event::Resize(_, _) => {
                        let _ = event_tx.send(BgEvent::Resize);
                    }
                    _ => {}
                }
            }
            if last_tick.elapsed() >= Duration::from_millis(250) {
                last_tick = Instant::now();
                let _ = event_tx.send(BgEvent::Tick);
            }
        }
    });

    // Periodic server status poller
    let poll_client = client.clone();
    let poll_tx = tx.clone();
    let poller = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(2));
        loop {
            interval.tick().await;
            let st = poll_client.fetch_status().await;
            if poll_tx.send(BgEvent::Status(st)).is_err() {
                break;
            }
        }
    });

    let mut managed_child: Option<Child> = None;
    let managed_stderr: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let mut chat_cancel: Option<Arc<AtomicBool>> = None;
    let backend_owned = backend_arg.to_owned();
    let config_owned = config_path.map(Path::to_path_buf);

    while app.running {
        terminal.draw(|frame| ui::render(frame, &app))?;
        let last_area: Rect = terminal.size().map(Rect::from).unwrap_or_default();

        let Some(ev) = rx.recv().await else {
            break;
        };
        match ev {
            BgEvent::Resize => {}
            BgEvent::Tick => {
                app.on_tick();
                if let Some(child) = managed_child.as_mut()
                    && let Ok(Some(exit)) = child.try_wait()
                {
                    managed_child = None;
                    app.managed_server_pid = None;
                    let last_err = managed_stderr
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .clone();
                    let msg = if !last_err.is_empty() && !exit.success() {
                        format!("Server exited: {last_err}")
                    } else {
                        format!("Local server exited ({exit})")
                    };
                    app.set_toast(msg, !exit.success());
                }
            }
            BgEvent::Status(st) => {
                app.apply_server_status(st);
            }
            BgEvent::PullDone(id, res) => {
                app.pulling_model = None;
                match res {
                    Ok(msg) => {
                        app.set_toast(msg, false);
                        app.models =
                            fit::collect_model_assessments(&app.hardware, None, &app.server.models);
                        app.clamp_selection();
                    }
                    Err(err) => app.set_toast(format!("Pull '{id}' failed: {err}"), true),
                }
            }
            BgEvent::RemoveDone(id, res) => match res {
                Ok(()) => {
                    app.set_toast(format!("Removed '{id}'"), false);
                    app.models =
                        fit::collect_model_assessments(&app.hardware, None, &app.server.models);
                    app.clamp_selection();
                }
                Err(err) => app.set_toast(format!("Remove '{id}' failed: {err}"), true),
            },
            BgEvent::ModelOpDone(label, res) => match res {
                Ok(()) => {
                    app.set_toast(label, false);
                    refresh_status_async(client.clone(), tx.clone());
                }
                Err(err) => app.set_toast(format!("{label} failed: {err}"), true),
            },
            BgEvent::Chat(ev) => {
                app.apply_chat_event(ev);
            }
            BgEvent::Mouse(mouse) => {
                let _ = app.handle_mouse(mouse, last_area);
            }
            BgEvent::Key(key) => {
                if let Some(action) = app.handle_key(key) {
                    match action {
                        Action::Quit => break,
                        Action::Refresh => {
                            refresh_status_async(client.clone(), tx.clone());
                            app.models = fit::collect_model_assessments(
                                &app.hardware,
                                None,
                                &app.server.models,
                            );
                            app.set_toast("Refreshing status…", false);
                        }
                        Action::PullModel(id) => {
                            if app.pulling_model.is_some() {
                                app.set_toast("Another pull is already running", true);
                            } else {
                                app.pulling_model = Some(id.clone());
                                app.set_toast(format!("Pulling '{id}'…"), false);
                                let t = tx.clone();
                                tokio::task::spawn_blocking(move || {
                                    let res = (|| -> Result<String> {
                                        let paths = DubuPaths::resolve();
                                        let hub = HubConfig::from_env(None, None, None, None)?;
                                        let spec = ModelSpec::parse(&id)?;
                                        let out = pull_model(
                                            &spec,
                                            &hub,
                                            &paths,
                                            &PullOptions {
                                                quiet: true,
                                                ..PullOptions::default()
                                            },
                                        )?;
                                        Ok(format!("Installed '{}'", out.id))
                                    })();
                                    let _ = t.send(BgEvent::PullDone(
                                        id,
                                        res.map_err(|e| format!("{e:#}")),
                                    ));
                                });
                            }
                        }
                        Action::RemoveModel(id) => {
                            let t = tx.clone();
                            tokio::task::spawn_blocking(move || {
                                let res = (|| -> Result<()> {
                                    let paths = DubuPaths::resolve();
                                    let mut reg = ModelRegistry::load(&paths.registry_path)?;
                                    reg.remove(&id, true)?;
                                    reg.save(&paths.registry_path)?;
                                    Ok(())
                                })();
                                let _ = t.send(BgEvent::RemoveDone(
                                    id,
                                    res.map_err(|e| format!("{e:#}")),
                                ));
                            });
                        }
                        Action::LoadModel(id) => {
                            app.set_toast(format!("Loading '{id}'…"), false);
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                let res = c.load_model(&id).await.map_err(|e| format!("{e:#}"));
                                let _ = t.send(BgEvent::ModelOpDone(format!("Loaded '{id}'"), res));
                            });
                        }
                        Action::UnloadModel(id) => {
                            app.set_toast(format!("Unloading '{id}'…"), false);
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                let res = c.unload_model(&id).await.map_err(|e| format!("{e:#}"));
                                let _ =
                                    t.send(BgEvent::ModelOpDone(format!("Unloaded '{id}'"), res));
                            });
                        }
                        Action::StartLocalServer(model) => {
                            if managed_child.is_none() {
                                if let Ok(mut buf) = managed_stderr.lock() {
                                    buf.clear();
                                }
                                let spawn_res = std::env::current_exe().and_then(|exe| {
                                    let mut cmd = Command::new(exe);
                                    cmd.args(["--backend", &backend_owned]);
                                    if let Some(ref cfg) = config_owned {
                                        cmd.arg("--config").arg(cfg);
                                    }
                                    cmd.args(["up", &model]);
                                    if let Some((host, port)) = parse_loopback_host_port(&url) {
                                        cmd.args(["--host", &host, "--port", &port.to_string()]);
                                    }
                                    cmd.stdout(Stdio::null()).stderr(Stdio::piped()).spawn()
                                });
                                match spawn_res {
                                    Ok(mut child) => {
                                        if let Some(stderr) = child.stderr.take() {
                                            let err_buf = Arc::clone(&managed_stderr);
                                            std::thread::spawn(move || {
                                                for line in BufReader::new(stderr)
                                                    .lines()
                                                    .map_while(std::result::Result::ok)
                                                {
                                                    let trimmed = line.trim();
                                                    if !trimmed.is_empty()
                                                        && let Ok(mut guard) = err_buf.lock()
                                                    {
                                                        *guard = trimmed.to_owned();
                                                    }
                                                }
                                            });
                                        }
                                        app.managed_server_pid = Some(child.id());
                                        managed_child = Some(child);
                                        app.set_toast(
                                            format!("Starting local server with '{model}'…"),
                                            false,
                                        );
                                    }
                                    Err(err) => {
                                        app.set_toast(
                                            format!("Failed to start server: {err}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        Action::StopLocalServer => {
                            if let Some(mut child) = managed_child.take() {
                                let _ = child.kill();
                                let _ = child.wait();
                            }
                            app.managed_server_pid = None;
                            app.set_toast("Stopped managed local server", false);
                        }
                        Action::SendChat { model, messages } => {
                            let cancel = Arc::new(AtomicBool::new(false));
                            chat_cancel = Some(Arc::clone(&cancel));
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                c.stream_chat(&model, &messages, 0.7, None, cancel, |ev| {
                                    let _ = t.send(BgEvent::Chat(ev));
                                })
                                .await;
                            });
                        }
                        Action::CancelChat => {
                            if let Some(flag) = chat_cancel.take() {
                                flag.store(true, Ordering::Relaxed);
                            }
                            app.set_toast("Stream cancelled", false);
                        }
                    }
                }
            }
        }
    }

    stop_reader.store(true, Ordering::Relaxed);
    poller.abort();
    if let Some(flag) = chat_cancel.take() {
        flag.store(true, Ordering::Relaxed);
    }
    if let Some(mut child) = managed_child.take() {
        let _ = child.kill();
        let _ = child.wait();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crossterm::event::{
        KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind,
    };
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;
    use ratatui::layout::Rect;

    use super::parse_loopback_host_port;
    use super::state::{Action, AppState, InputMode, ModelFilter, Tab, UiChatMessage};
    use super::ui;
    use crate::fit::{HardwareSnapshot, assess_model};
    use crate::server_client::{ChatStreamEvent, LiveModelInfo, LiveServerStatus};

    fn fixture_app() -> AppState {
        let hw = HardwareSnapshot {
            adapter: "AMD Radeon 8060S (Strix Halo)".to_owned(),
            backend: "hip".to_owned(),
            total_ram_gib: 64.0,
            allocatable_gib: 56.0,
            reserve_gib: 8.0,
            peak_bandwidth_gbs: 256.0,
            size_tier: "56gb".to_owned(),
            npu_ready: true,
            npu_device: "AMD XDNA2".to_owned(),
            npu_tops: 50.0,
            ..HardwareSnapshot::default()
        };
        let server = LiveServerStatus {
            url: "http://127.0.0.1:8080".to_owned(),
            reachable: true,
            healthy: true,
            error: None,
            models: vec![LiveModelInfo {
                id: "qwen3-0.6b".to_owned(),
                state: "loaded".to_owned(),
                context_length: 8192,
                kv_used_blocks: Some(12),
                kv_max_blocks: Some(128),
                failed: false,
            }],
            max_concurrent_requests: 8,
            available_request_slots: 7,
            requests_total: 42,
            requests_in_flight: 1,
            tokens_generated: 1234,
            npu_available: true,
            npu_device: "AMD XDNA2".to_owned(),
        };
        let models = vec![
            assess_model(
                &hw,
                "qwen3-0.6b",
                "generation",
                Some(0.6),
                Some(4096),
                "Qwen/Qwen3-0.6B-GGUF",
                true,
                true,
                false,
                None,
            ),
            assess_model(
                &hw,
                "gemma-4-31b",
                "generation",
                Some(17.1),
                Some(32768),
                "dubu-stack/catalog",
                false,
                false,
                true,
                None,
            ),
        ];
        let hw_sections = vec![
            (
                "Device & Compute".to_owned(),
                (0..14)
                    .map(|i| (format!("Field {i}"), format!("value-{i}")))
                    .collect(),
            ),
            (
                "Cluster & USB4".to_owned(),
                vec![("USB4 links".to_owned(), "none detected".to_owned())],
            ),
        ];
        let cfg_sections = vec![
            (
                "Platform".to_owned(),
                (0..14)
                    .map(|i| (format!("Setting {i}"), format!("cfg-{i}")))
                    .collect(),
            ),
            (
                "Server".to_owned(),
                vec![("Request timeout".to_owned(), "300s".to_owned())],
            ),
        ];
        AppState::new(hw, server, models, cfg_sections, hw_sections)
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
        let buf = terminal.backend().buffer();
        let mut out = String::new();
        for y in 0..buf.area.height {
            for x in 0..buf.area.width {
                out.push_str(buf[(x, y)].symbol());
            }
            out.push('\n');
        }
        out
    }

    #[test]
    fn renders_all_tabs_unclipped_at_wide_and_narrow_sizes() {
        let mut app = fixture_app();
        for (w, h) in [(120u16, 36u16), (80, 24), (72, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            app.show_help = false;
            app.input_mode = InputMode::Normal;
            app.tab = Tab::Overview;
            terminal.draw(|f| ui::render(f, &app)).unwrap();
            let text = buffer_text(&terminal);
            assert!(
                text.contains("Live"),
                "expected Live badge unclipped at {w}x{h}:\n{text}"
            );
            assert!(
                text.contains("gemma-4-31b"),
                "expected recommended model visible at {w}x{h}:\n{text}"
            );

            for tab in Tab::ALL {
                app.tab = tab;
                app.show_help = false;
                app.input_mode = InputMode::Normal;
                terminal.draw(|f| ui::render(f, &app)).unwrap();
            }

            app.tab = Tab::Models;
            app.input_mode = InputMode::ConfirmDelete("qwen3-0.6b".to_owned());
            terminal.draw(|f| ui::render(f, &app)).unwrap();
            assert!(buffer_text(&terminal).contains("Delete 'qwen3-0.6b'"));

            app.input_mode = InputMode::Normal;
            app.show_help = true;
            terminal.draw(|f| ui::render(f, &app)).unwrap();
            let help_text = buffer_text(&terminal);
            assert!(
                help_text.contains("Press Esc or ? to close."),
                "help modal clipped at {w}x{h}:\n{help_text}"
            );
        }
    }

    #[test]
    fn models_table_scrolls_statefully_and_guards_actions() {
        let mut app = fixture_app();
        let hw = app.hardware.clone();
        app.models = (0..20)
            .map(|i| {
                assess_model(
                    &hw,
                    format!("model-{i:02}"),
                    "generation",
                    Some(2.0),
                    Some(4096),
                    "test/repo",
                    false,
                    false,
                    i == 0,
                    None,
                )
            })
            .collect();
        app.server.models.clear();
        app.tab = Tab::Models;

        // With zero installed models, pressing s must NOT spawn dubu up.
        assert_eq!(app.handle_key(key(KeyCode::Char('s'))), None);
        assert!(
            app.toast
                .as_ref()
                .is_some_and(|t| t.is_error && t.message.contains("Press p to pull"))
        );

        // Enter on uninstalled catalog model while server is online must Pull, not Load.
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Some(Action::PullModel("model-00".to_owned()))
        );

        // Scroll down to row 18 and confirm stateful table reveals it.
        for _ in 0..18 {
            app.handle_key(key(KeyCode::Char('j')));
        }
        assert_eq!(app.selected_model, 18);
        let mut terminal = Terminal::new(TestBackend::new(100, 16)).unwrap();
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        let text = buffer_text(&terminal);
        assert!(
            text.contains("model-18"),
            "expected stateful table to reveal model-18:\n{text}"
        );
    }

    #[test]
    fn chat_autoscrolls_edits_cursor_and_excludes_errors() {
        let mut app = fixture_app();
        app.tab = Tab::Chat;
        for i in 0..30 {
            app.chat_messages.push(UiChatMessage {
                role: "assistant".to_owned(),
                reasoning: String::new(),
                content: format!("msg-line-{i:02}"),
                meta: None,
                is_error: i == 5,
            });
        }
        let mut terminal = Terminal::new(TestBackend::new(80, 16)).unwrap();
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        let bottom = buffer_text(&terminal);
        assert!(
            bottom.contains("msg-line-29"),
            "expected auto-follow at bottom"
        );

        // Scroll UP far into history
        for _ in 0..90 {
            app.handle_key(key(KeyCode::Up));
        }
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        let top = buffer_text(&terminal);
        assert!(
            top.contains("msg-line-00"),
            "expected Up to scroll into history:\n{top}"
        );

        // End jumps back to bottom
        app.handle_key(key(KeyCode::End));
        assert_eq!(app.chat_scroll_from_bottom, 0);

        // Cursor editing + Ctrl+U + error filtering
        app.handle_key(key(KeyCode::Char('i')));
        app.handle_key(key(KeyCode::Char('a')));
        app.handle_key(key(KeyCode::Char('c')));
        app.handle_key(key(KeyCode::Left));
        app.handle_key(key(KeyCode::Char('b')));
        assert_eq!(app.chat_input, "abc");
        app.handle_key(ctrl('u'));
        assert!(app.chat_input.is_empty());

        for ch in "hello".chars() {
            app.handle_key(key(KeyCode::Char(ch)));
        }
        let Some(Action::SendChat { messages, .. }) = app.handle_key(key(KeyCode::Enter)) else {
            panic!("expected SendChat action");
        };
        assert!(
            messages.iter().all(|m| m.content != "msg-line-05"),
            "error messages must be excluded from chat history sent to server"
        );
        app.apply_chat_event(ChatStreamEvent::Reasoning("thought".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Content("world".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Done {
            tokens: 2,
            elapsed_ms: 100,
        });
        assert!(!app.chat_streaming);
    }

    #[test]
    fn hardware_and_config_views_scroll_and_mouse_switches_tabs() {
        let mut app = fixture_app();
        let mut terminal = Terminal::new(TestBackend::new(80, 20)).unwrap();

        app.tab = Tab::Hardware;
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        assert!(!buffer_text(&terminal).contains("Cluster & USB4"));
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        assert!(buffer_text(&terminal).contains("Cluster & USB4"));

        app.tab = Tab::Config;
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        assert!(!buffer_text(&terminal).contains("Request timeout"));
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        terminal.draw(|f| ui::render(f, &app)).unwrap();
        assert!(buffer_text(&terminal).contains("Request timeout"));

        // Click on tab 2 ("Models") in row 1
        let tab2_col = Tab::Overview.label().len() as u16 + 2;
        app.handle_mouse(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: tab2_col,
                row: 1,
                modifiers: KeyModifiers::NONE,
            },
            Rect::new(0, 0, 80, 20),
        );
        assert_eq!(app.tab, Tab::Models);

        // Delete cancel / filter check
        app.handle_key(key(KeyCode::Char('f')));
        assert_eq!(app.model_filter, ModelFilter::Installed);
        app.handle_key(key(KeyCode::Char('d')));
        assert_eq!(
            app.input_mode,
            InputMode::ConfirmDelete("qwen3-0.6b".to_owned())
        );
        app.handle_key(key(KeyCode::Char('n')));
        assert_eq!(app.input_mode, InputMode::Normal);
    }

    #[test]
    fn parses_loopback_host_and_port() {
        assert_eq!(
            parse_loopback_host_port("http://127.0.0.1:9090"),
            Some(("127.0.0.1".to_owned(), 9090))
        );
        assert_eq!(
            parse_loopback_host_port("http://localhost:8080/v1"),
            Some(("localhost".to_owned(), 8080))
        );
        assert_eq!(parse_loopback_host_port("http://10.0.0.5:8080"), None);
    }
}
