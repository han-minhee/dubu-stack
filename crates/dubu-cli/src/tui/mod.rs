mod state;
mod theme;
mod ui;

use std::io;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{self, Event, KeyEventKind};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use dubu_ops::{DubuPaths, HubConfig, ModelRegistry, ModelSpec, PullOptions, pull_model};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::mpsc;

use crate::fit;
use crate::info_cmd;
use crate::server_client::{ChatStreamEvent, LiveServerStatus, ServerClient, resolve_server_url};
use crate::tui::state::{Action, AppState};

enum BgEvent {
    Key(crossterm::event::KeyEvent),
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
        if let Err(err) = execute!(stdout, EnterAlternateScreen) {
            let _ = disable_raw_mode();
            return Err(err.into());
        }
        let orig_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            let _ = disable_raw_mode();
            let _ = execute!(io::stdout(), LeaveAlternateScreen);
            orig_hook(info);
        }));
        Ok(Self)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
    }
}

pub(crate) async fn run_tui(
    url_override: Option<String>,
    backend_arg: &str,
    config_path: Option<&Path>,
) -> Result<()> {
    let url = resolve_server_url(url_override.as_deref());
    let client = ServerClient::new(url.clone());

    let hw = fit::probe_hardware_snapshot(backend_arg);
    let initial_status = client.fetch_status().await;
    let models = fit::collect_model_assessments(&hw, None, &initial_status.models);

    let (hw_sections, cfg_sections) = match dubu_kernels::BackendPreference::parse(backend_arg)
        .and_then(dubu_kernels::UmaDevice::init)
    {
        Ok(dev) => {
            let (stack, npu) = info_cmd::resolve_stack_config(&dev, config_path)
                .unwrap_or_else(|_| (dubu_core::StackConfig::default(), dubu_npu::probe_npu()));
            (
                info_cmd::build_hardware_sections(Some(&dev), Some(&npu)),
                info_cmd::build_config_sections(&dev, &stack),
            )
        }
        Err(_) => (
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
    let key_tx = tx.clone();
    std::thread::spawn(move || {
        let mut last_tick = Instant::now();
        while !reader_flag.load(Ordering::Relaxed) {
            if event::poll(Duration::from_millis(50)).unwrap_or(false)
                && let Ok(Event::Key(key)) = event::read()
                && key.kind == KeyEventKind::Press
            {
                let _ = key_tx.send(BgEvent::Key(key));
            }
            if last_tick.elapsed() >= Duration::from_millis(250) {
                last_tick = Instant::now();
                let _ = key_tx.send(BgEvent::Tick);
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
    let mut chat_cancel: Option<Arc<AtomicBool>> = None;
    let backend_owned = backend_arg.to_owned();

    while app.running {
        terminal.draw(|frame| ui::render(frame, &app))?;

        let Some(ev) = rx.recv().await else {
            break;
        };
        match ev {
            BgEvent::Tick => {
                app.tick = app.tick.wrapping_add(1);
                if let Some(child) = managed_child.as_mut()
                    && let Ok(Some(exit)) = child.try_wait()
                {
                    managed_child = None;
                    app.managed_server_pid = None;
                    app.set_toast(format!("Local server exited ({exit})"), !exit.success());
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
                    let st = client.fetch_status().await;
                    app.apply_server_status(st);
                }
                Err(err) => app.set_toast(format!("{label} failed: {err}"), true),
            },
            BgEvent::Chat(ev) => {
                app.apply_chat_event(ev);
            }
            BgEvent::Key(key) => {
                app.toast = None;
                if let Some(action) = app.handle_key(key) {
                    match action {
                        Action::Quit => break,
                        Action::Refresh => {
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                let _ = t.send(BgEvent::Status(c.fetch_status().await));
                            });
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
                                match std::env::current_exe().and_then(|exe| {
                                    Command::new(exe)
                                        .args(["--backend", &backend_owned, "up", &model])
                                        .stdout(Stdio::null())
                                        .stderr(Stdio::null())
                                        .spawn()
                                }) {
                                    Ok(child) => {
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
    use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
    use ratatui::Terminal;
    use ratatui::backend::TestBackend;

    use super::state::{Action, AppState, InputMode, ModelFilter, Tab};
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
        AppState::new(
            hw,
            server,
            models,
            vec![(
                "Engine".to_owned(),
                vec![("Default context".to_owned(), "32K".to_owned())],
            )],
            vec![(
                "Memory".to_owned(),
                vec![("System RAM".to_owned(), "64.0 GiB".to_owned())],
            )],
        )
    }

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    #[test]
    fn renders_all_tabs_and_modals_at_wide_and_narrow_sizes() {
        let mut app = fixture_app();
        for (w, h) in [(120u16, 36u16), (72, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            for tab in Tab::ALL {
                app.tab = tab;
                app.show_help = false;
                app.input_mode = InputMode::Normal;
                terminal.draw(|f| ui::render(f, &app)).unwrap();
            }
            app.tab = Tab::Models;
            app.input_mode = InputMode::ConfirmDelete("qwen3-0.6b".to_owned());
            terminal.draw(|f| ui::render(f, &app)).unwrap();

            app.input_mode = InputMode::Normal;
            app.show_help = true;
            terminal.draw(|f| ui::render(f, &app)).unwrap();
        }
    }

    #[test]
    fn state_transitions_tabs_filters_delete_and_chat_stream() {
        let mut app = fixture_app();
        assert_eq!(app.tab, Tab::Overview);
        app.handle_key(key(KeyCode::Char('2')));
        assert_eq!(app.tab, Tab::Models);

        app.handle_key(key(KeyCode::Char('f')));
        assert_eq!(app.model_filter, ModelFilter::Installed);
        assert_eq!(app.filtered_models().len(), 1);

        // Delete confirmation cancel vs confirm
        app.handle_key(key(KeyCode::Char('d')));
        assert_eq!(
            app.input_mode,
            InputMode::ConfirmDelete("qwen3-0.6b".to_owned())
        );
        assert_eq!(app.handle_key(key(KeyCode::Char('n'))), None);
        assert_eq!(app.input_mode, InputMode::Normal);

        app.handle_key(key(KeyCode::Char('d')));
        assert_eq!(
            app.handle_key(key(KeyCode::Char('y'))),
            Some(Action::RemoveModel("qwen3-0.6b".to_owned()))
        );

        // Chat streaming
        app.handle_key(key(KeyCode::Char('3')));
        assert_eq!(app.tab, Tab::Chat);
        app.handle_key(key(KeyCode::Char('i')));
        for ch in "hi".chars() {
            app.handle_key(key(KeyCode::Char(ch)));
        }
        let act = app.handle_key(key(KeyCode::Enter));
        assert!(matches!(act, Some(Action::SendChat { .. })));
        app.apply_chat_event(ChatStreamEvent::Reasoning("thinking".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Content("hello!".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Done {
            tokens: 2,
            elapsed_ms: 100,
        });
        assert!(!app.chat_streaming);
        let last = app.chat_messages.last().unwrap();
        assert_eq!(last.reasoning, "thinking");
        assert_eq!(last.content, "hello!");
        assert!(last.meta.is_some());
    }
}
