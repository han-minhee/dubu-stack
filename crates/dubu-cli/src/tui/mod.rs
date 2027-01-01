mod palette;
mod state;
mod theme;
mod ui;

use std::io;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind, MouseEvent,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use dubu_catalog::catalog::{
    CatalogSnapshot, HubConfig, ModelRegistry, ModelSpec, Paths, PullOptions,
    load_selected_catalog_local, pull_model, refresh_remote_catalog, resolve_selected_hub,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use tokio::sync::mpsc;

use crate::fit::{self, HardwareSnapshot};
use crate::info_cmd;
use crate::output;
use crate::server_client::{ChatStreamEvent, LiveServerStatus, ServerClient, configured_client};
use crate::tui::state::{Action, AppState, SettingItem};

enum BgEvent {
    Key(crossterm::event::KeyEvent),
    Mouse(MouseEvent),
    Resize,
    Status(LiveServerStatus),
    CatalogLoaded(CatalogSnapshot),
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

fn refresh_catalog_async(paths: Paths, hub: HubConfig, tx: mpsc::UnboundedSender<BgEvent>) {
    tokio::task::spawn_blocking(move || {
        if let Ok(snapshot) = refresh_remote_catalog(&paths, &hub) {
            let _ = tx.send(BgEvent::CatalogLoaded(snapshot));
        }
    });
}

fn build_system_sections(
    hw: &HardwareSnapshot,
    stack: &dubu_core::core::DubuConfig,
    url: &str,
    catalog_label: &str,
) -> Vec<(String, Vec<(String, String)>)> {
    let paths = Paths::resolve();
    let gpu_label = format!("{} ({})", ui::clean_adapter_name(&hw.adapter), hw.backend);
    let mut hw_fields = vec![
        ("GPU".to_owned(), gpu_label),
        (
            "Memory".to_owned(),
            format!(
                "{:.1} / {:.1} GiB usable",
                hw.allocatable_gib, hw.total_ram_gib
            ),
        ),
    ];
    if hw.peak_bandwidth_gbs > 0.0 {
        hw_fields.push((
            "Bandwidth".to_owned(),
            format!("~{:.0} GB/s", hw.peak_bandwidth_gbs),
        ));
    }
    hw_fields.push((
        "NPU".to_owned(),
        if hw.npu_ready {
            format!("{} ({:.0} TOPS)", hw.npu_device, hw.npu_tops)
        } else {
            "None (GPU fallback)".to_owned()
        },
    ));

    let defaults = vec![
        (
            "Context".to_owned(),
            output::format_context(stack.engine.ctx),
        ),
        ("Offload".to_owned(), stack.ssd.mode.as_str().to_owned()),
        (
            "KV cache".to_owned(),
            stack.engine.kv_dtype.to_ascii_uppercase(),
        ),
        ("Server".to_owned(), url.to_owned()),
    ];

    let workspace = vec![
        ("Catalog".to_owned(), catalog_label.to_owned()),
        ("Models".to_owned(), paths.model_dir.display().to_string()),
        ("Config".to_owned(), paths.config_path.display().to_string()),
    ];

    vec![
        ("Hardware".to_owned(), hw_fields),
        ("Defaults".to_owned(), defaults),
        ("Workspace".to_owned(), workspace),
    ]
}

fn spawn_local_router(
    backend: &str,
    config: Option<&Path>,
    sets: &[String],
    url: &str,
) -> io::Result<Child> {
    let (_, port) = parse_loopback_host_port(url).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "local server needs a loopback URL",
        )
    })?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["--backend", backend]);
    for expr in sets {
        cmd.arg("-s").arg(expr);
    }
    if let Some(path) = config {
        cmd.arg("--config").arg(path);
    }
    cmd.args(["serve", "--host", "127.0.0.1", "--port", &port.to_string()]);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
}

fn spawn_local(
    model: &str,
    backend: &str,
    config: Option<&Path>,
    sets: &[String],
    url: &str,
) -> io::Result<Child> {
    let (_, port) = parse_loopback_host_port(url).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "local server needs a loopback URL",
        )
    })?;
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["--backend", backend]);
    for expr in sets {
        cmd.arg("-s").arg(expr);
    }
    if let Some(path) = config {
        cmd.arg("--config").arg(path);
    }
    cmd.args([
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
    ]);
    // No dashboard pipes may remain open after the user chooses to keep serving.
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_tui(
    url_override: Option<String>,
    catalog_dir: Option<PathBuf>,
    hf_repo: Option<String>,
    backend_arg: &str,
    config_path: Option<&Path>,
    sets: &[String],
    backend_override: Option<&str>,
    first: Option<(String, Option<String>)>,
) -> Result<()> {
    let (url, client) = configured_client(url_override.as_deref(), config_path, sets)?;
    let mut paths = Paths::resolve();
    if let Some(path) = config_path {
        paths.config_path = path.into();
    }
    let hub = resolve_selected_hub(&paths, hf_repo.as_deref(), None)?;

    let dev = dubu_kernels::kernels::BackendPreference::parse(backend_arg)
        .and_then(dubu_kernels::kernels::Device::init)
        .ok();
    let hw = fit::probe_hardware_snapshot_with_device(dev.as_ref());
    let initial_status = client.fetch_status().await;
    let mut catalog = load_selected_catalog_local(&paths, catalog_dir.as_deref(), &hub);
    let models = fit::assess_catalog_entries(&hw, &catalog.entries, &initial_status.models, true);

    let mut stack = match dev.as_ref() {
        Some(dev) => info_cmd::resolve_stack_config(dev, config_path, sets, backend_override)
            .map(|(s, _, _)| s)
            .unwrap_or_default(),
        None => info_cmd::profile_config(config_path, sets).unwrap_or_default(),
    };
    let system_sections = build_system_sections(&hw, &stack, &url, &catalog.label);
    let settings = SettingItem::from_config(&stack);

    let mut app = AppState::new(
        hw,
        initial_status,
        catalog.label.clone(),
        models,
        system_sections,
        settings,
    );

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

    if catalog_dir.is_none() {
        refresh_catalog_async(paths.clone(), hub.clone(), tx.clone());
    }

    let mut managed_child: Option<Child> = None;
    let mut pending_load_model: Option<String> = None;
    if let Some((model, draft)) = first {
        if !app.server.reachable {
            let child = spawn_local(&model, backend_arg, config_path, sets, &url)?;
            app.managed_server_pid = Some(child.id());
            managed_child = Some(child);
        }
        if let Some(text) = draft {
            app.chat_cursor = text.chars().count();
            app.chat_input = text;
            app.tab = state::Tab::Chat;
            app.input_mode = state::InputMode::ChatInput;
        }
    }
    let preference = paths.config_path.with_extension("exit-choice");
    let mut confirm_exit = false;
    let mut remember = false;
    let mut chat_cancel: Option<Arc<AtomicBool>> = None;
    let backend_owned = backend_arg.to_owned();
    let config_owned = config_path.map(Path::to_path_buf);

    while app.running {
        terminal.draw(|frame| {
            ui::render(frame, &mut app);
            if confirm_exit {
                ui::render_exit_modal(frame, remember);
            }
        })?;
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
                    confirm_exit = false;
                    let msg = format!("Local server exited ({exit})");
                    app.set_toast(msg, !exit.success());
                }
            }
            BgEvent::Status(st) => {
                let became_reachable = st.reachable;
                app.apply_server_status(st);
                if became_reachable
                    && let Some(model_id) = pending_load_model.take()
                    && app
                        .server
                        .models
                        .iter()
                        .any(|m| m.id == model_id && m.state != "loaded")
                {
                    let c = client.clone();
                    let t = tx.clone();
                    tokio::spawn(async move {
                        let res = c.load_model(&model_id).await.map_err(|e| format!("{e:#}"));
                        let _ = t.send(BgEvent::ModelOpDone(format!("Loaded '{model_id}'"), res));
                    });
                }
            }
            BgEvent::CatalogLoaded(snapshot) => {
                catalog = snapshot;
                app.catalog_label = catalog.label.clone();
                app.models = fit::assess_catalog_entries(
                    &app.hardware,
                    &catalog.entries,
                    &app.server.models,
                    true,
                );
                app.system_sections =
                    build_system_sections(&app.hardware, &stack, &url, &catalog.label);
                app.clamp_selection();
            }
            BgEvent::PullDone(id, res) => {
                app.pulling_model = None;
                match res {
                    Ok(msg) => {
                        app.set_toast(msg, false);
                        app.models = fit::assess_catalog_entries(
                            &app.hardware,
                            &catalog.entries,
                            &app.server.models,
                            true,
                        );
                        app.clamp_selection();
                    }
                    Err(err) => app.set_toast(format!("Pull '{id}' failed: {err}"), true),
                }
            }
            BgEvent::RemoveDone(id, res) => match res {
                Ok(()) => {
                    app.set_toast(format!("Removed '{id}'"), false);
                    app.models = fit::assess_catalog_entries(
                        &app.hardware,
                        &catalog.entries,
                        &app.server.models,
                        true,
                    );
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
            BgEvent::Mouse(_) if confirm_exit => {}
            BgEvent::Key(key) if confirm_exit => {
                use event::KeyCode;
                let keep = match key.code {
                    KeyCode::Char('r' | 'R') => {
                        remember = !remember;
                        continue;
                    }
                    KeyCode::Esc => {
                        confirm_exit = false;
                        remember = false;
                        continue;
                    }
                    KeyCode::Char('k' | 'K') => true,
                    KeyCode::Char('s' | 'S') => false,
                    _ => continue,
                };
                if remember
                    && let Err(e) = std::fs::write(&preference, if keep { "keep" } else { "stop" })
                {
                    confirm_exit = false;
                    app.set_toast(format!("Could not save exit preference: {e}"), true);
                    continue;
                }
                if keep {
                    managed_child.take();
                }
                break;
            }
            BgEvent::Mouse(mouse) => {
                let _ = app.handle_mouse(mouse, last_area);
            }
            BgEvent::Key(key) => {
                if let Some(action) = app.handle_key(key) {
                    match action {
                        Action::Quit => {
                            if managed_child.is_some() {
                                match std::fs::read_to_string(&preference).as_deref() {
                                    Ok("keep") => {
                                        managed_child.take();
                                    }
                                    Ok("stop") => {}
                                    _ => {
                                        app.running = true;
                                        confirm_exit = true;
                                        continue;
                                    }
                                }
                            }
                            break;
                        }
                        Action::Refresh => {
                            refresh_status_async(client.clone(), tx.clone());
                            catalog =
                                load_selected_catalog_local(&paths, catalog_dir.as_deref(), &hub);
                            app.catalog_label = catalog.label.clone();
                            app.models = fit::assess_catalog_entries(
                                &app.hardware,
                                &catalog.entries,
                                &app.server.models,
                                true,
                            );
                            app.system_sections =
                                build_system_sections(&app.hardware, &stack, &url, &catalog.label);
                            app.clamp_selection();
                            if catalog_dir.is_none() {
                                refresh_catalog_async(paths.clone(), hub.clone(), tx.clone());
                            }
                            app.set_toast("Refreshing…", false);
                        }
                        Action::PullModel(id) => {
                            if app.pulling_model.is_some() {
                                app.set_toast("Another pull is already running", true);
                            } else {
                                app.pulling_model = Some(id.clone());
                                app.set_toast(format!("Pulling '{id}'…"), false);
                                let t = tx.clone();
                                let pull_paths = paths.clone();
                                let pull_hub = hub.clone();
                                let pull_catalog_dir = catalog_dir.clone();
                                tokio::task::spawn_blocking(move || {
                                    let res = (|| -> Result<String> {
                                        let spec = ModelSpec::parse(&id)?;
                                        let out = pull_model(
                                            &spec,
                                            &pull_hub,
                                            &pull_paths,
                                            &PullOptions {
                                                catalog_dir: pull_catalog_dir,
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
                                    let paths = Paths::resolve();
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
                        Action::SleepModel(id) => {
                            app.set_toast(format!("Sleeping '{id}'…"), false);
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                let path = format!("/admin/v1/models/{id}/sleep?level=1");
                                let res = c
                                    .admin_post_json(&path, &serde_json::json!({}))
                                    .await
                                    .and_then(|(status, body)| {
                                        if status.is_success() {
                                            Ok(())
                                        } else {
                                            Err(anyhow::anyhow!("HTTP {status}: {body}"))
                                        }
                                    })
                                    .map_err(|e| format!("{e:#}"));
                                let _ = t.send(BgEvent::ModelOpDone(format!("Slept '{id}'"), res));
                            });
                        }
                        Action::WakeModel(id) => {
                            app.set_toast(format!("Waking '{id}'…"), false);
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                let path = format!("/admin/v1/models/{id}/wake");
                                let res = c
                                    .admin_post_json(&path, &serde_json::json!({}))
                                    .await
                                    .and_then(|(status, body)| {
                                        if status.is_success() {
                                            Ok(())
                                        } else {
                                            Err(anyhow::anyhow!("HTTP {status}: {body}"))
                                        }
                                    })
                                    .map_err(|e| format!("{e:#}"));
                                let _ = t.send(BgEvent::ModelOpDone(format!("Woke '{id}'"), res));
                            });
                        }
                        Action::StartLocalServer(model) => {
                            if managed_child.is_none() {
                                let is_file = Path::new(&model).is_file();
                                let spawned = if is_file {
                                    spawn_local(
                                        &model,
                                        &backend_owned,
                                        config_owned.as_deref(),
                                        sets,
                                        &url,
                                    )
                                } else {
                                    pending_load_model = Some(model.clone());
                                    spawn_local_router(
                                        &backend_owned,
                                        config_owned.as_deref(),
                                        sets,
                                        &url,
                                    )
                                };
                                match spawned {
                                    Ok(child) => {
                                        app.managed_server_pid = Some(child.id());
                                        managed_child = Some(child);
                                        app.set_toast(
                                            format!("Starting local server with '{model}'…"),
                                            false,
                                        );
                                    }
                                    Err(err) => {
                                        pending_load_model = None;
                                        app.set_toast(
                                            format!("Failed to start server: {err}"),
                                            true,
                                        );
                                    }
                                }
                            }
                        }
                        Action::StopLocalServer => {
                            pending_load_model = None;
                            if let Some(mut child) = managed_child.take() {
                                let _ = child.kill();
                                let _ = child.wait();
                            }
                            app.managed_server_pid = None;
                            app.set_toast("Stopped managed local server", false);
                        }
                        Action::UpdateSetting { key, value } => {
                            let pair = format!("{key}={value}");
                            match info_cmd::save_config_pairs(
                                config_owned.as_deref(),
                                std::slice::from_ref(&pair),
                            ) {
                                Ok(_) => {
                                    let refreshed = match dev.as_ref() {
                                        Some(d) => info_cmd::resolve_stack_config(
                                            d,
                                            config_owned.as_deref(),
                                            sets,
                                            backend_override,
                                        )
                                        .map(|(s, _, _)| s)
                                        .ok(),
                                        None => {
                                            info_cmd::profile_config(config_owned.as_deref(), sets)
                                                .ok()
                                        }
                                    };
                                    if let Some(updated) = refreshed {
                                        stack = updated;
                                        app.settings = SettingItem::from_config(&stack);
                                        app.system_sections = build_system_sections(
                                            &app.hardware,
                                            &stack,
                                            &url,
                                            &catalog.label,
                                        );
                                    }
                                    app.set_toast(
                                        format!("Saved {key}={value} (restart server to apply)"),
                                        false,
                                    );
                                }
                                Err(err) => {
                                    app.set_toast(format!("Failed to save {key}: {err}"), true);
                                }
                            }
                        }
                        Action::SendChat {
                            model,
                            messages,
                            enable_thinking,
                        } => {
                            let cancel = Arc::new(AtomicBool::new(false));
                            chat_cancel = Some(Arc::clone(&cancel));
                            let c = client.clone();
                            let t = tx.clone();
                            tokio::spawn(async move {
                                c.stream_chat(
                                    &model,
                                    &messages,
                                    0.7,
                                    None,
                                    enable_thinking,
                                    cancel,
                                    |ev| {
                                        let _ = t.send(BgEvent::Chat(ev));
                                    },
                                )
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

    use super::state::{Action, AppState, InputMode, ModelFilter, SettingItem, Tab, UiChatMessage};
    use super::{build_system_sections, parse_loopback_host_port, ui};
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
            url: "http://127.0.0.1:13828".to_owned(),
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
            npu_gemm_ops: 48,
            npu_concurrent_ops: 12,
            npu_measured_gflops: 19660.0,
            npu_fallbacks: 0,
            npu_zero_copy_ops: 0,
            npu_quant_ops: 0,
            npu_fused_ffn_ops: 0,
            npu_cpu_moe_ops: 0,
            npu_pack_us: 0,
            npu_handoff_us: 0,
            npu_exec_us: 0,
            npu_unpack_us: 0,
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
            assess_model(
                &hw,
                "nemochonk-nano-95b-a7b-preview",
                "generation",
                Some(64.0),
                Some(32768),
                "dubu-stack/catalog",
                false,
                false,
                false,
                None,
            ),
        ];
        let cfg = dubu_core::core::DubuConfig::default();
        let system_sections =
            build_system_sections(&hw, &cfg, "http://127.0.0.1:13828", "dubu-stack/catalog");
        AppState::new(
            hw,
            server,
            "dubu-stack/catalog".to_owned(),
            models,
            system_sections,
            SettingItem::from_config(&cfg),
        )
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
        for (w, h) in [(120u16, 36u16), (104, 26), (80, 24), (72, 24)] {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            app.show_help = false;
            app.input_mode = InputMode::Normal;
            app.tab = Tab::Home;
            terminal.draw(|f| ui::render(f, &mut app)).unwrap();
            let text = buffer_text(&terminal);
            assert!(
                text.contains("Live"),
                "expected Live badge unclipped at {w}x{h}:\n{text}"
            );
            assert!(
                text.contains("qwen3-0.6b"),
                "expected active model visible at {w}x{h}:\n{text}"
            );
            assert!(
                text.contains("Catalog · dubu-stack/catalog"),
                "expected catalog panel on Home at {w}x{h}:\n{text}"
            );
            if (w, h) == (120, 36) || (w, h) == (104, 26) {
                assert!(
                    text.contains("gemma-4-31b") && text.contains("nemochonk-nano-95b-a7b-preview"),
                    "expected catalog models listed on Home at {w}x{h}:\n{text}"
                );
            }

            for tab in Tab::ALL {
                app.tab = tab;
                app.show_help = false;
                app.input_mode = InputMode::Normal;
                terminal.draw(|f| ui::render(f, &mut app)).unwrap();
                if tab == Tab::Models && w >= 80 {
                    let models_text = buffer_text(&terminal);
                    assert!(
                        models_text.contains("Catalog: dubu-stack/catalog"),
                        "expected catalog header on Models at {w}x{h}:\n{models_text}"
                    );
                }
            }

            app.tab = Tab::Models;
            app.input_mode = InputMode::ConfirmDelete("qwen3-0.6b".to_owned());
            terminal.draw(|f| ui::render(f, &mut app)).unwrap();
            assert!(buffer_text(&terminal).contains("Delete 'qwen3-0.6b'"));

            app.input_mode = InputMode::Normal;
            app.show_help = true;
            terminal.draw(|f| ui::render(f, &mut app)).unwrap();
            let help_text = buffer_text(&terminal);
            assert!(
                help_text.contains("Press Esc or ? to close."),
                "help modal clipped at {w}x{h}:\n{help_text}"
            );
            assert!(
                help_text.contains("  1-4 / Tab"),
                "help modal should preserve indentation:\n{help_text}"
            );
        }
    }

    #[test]
    fn models_table_shows_concise_fit_scrolls_and_guards_actions() {
        let mut app = fixture_app();
        app.tab = Tab::Models;
        let mut terminal = Terminal::new(TestBackend::new(104, 26)).unwrap();
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        let initial = buffer_text(&terminal);
        assert!(initial.contains("SSD"), "expected concise SSD badge");
        assert!(
            !initial.contains("SSD strea"),
            "FIT column must not truncate"
        );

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

        for _ in 0..18 {
            app.handle_key(key(KeyCode::Char('j')));
        }
        assert_eq!(app.selected_model, 18);
        let mut small = Terminal::new(TestBackend::new(100, 16)).unwrap();
        small.draw(|f| ui::render(f, &mut app)).unwrap();
        let text = buffer_text(&small);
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
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("msg-line-29"));

        for _ in 0..90 {
            app.handle_key(key(KeyCode::Up));
        }
        terminal.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&terminal).contains("msg-line-00"));

        app.handle_key(key(KeyCode::End));
        assert_eq!(app.chat_scroll_from_bottom, 0);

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
        assert!(messages.iter().all(|m| m.content != "msg-line-05"));
        app.apply_chat_event(ChatStreamEvent::Reasoning("thought".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Content("world".to_owned()));
        app.apply_chat_event(ChatStreamEvent::Done {
            tokens: 2,
            elapsed_ms: 100,
            usage: None,
        });
        assert!(!app.chat_streaming);
    }

    #[test]
    fn system_view_is_concise_indented_and_scrollable_and_mouse_switches_tabs() {
        let mut app = fixture_app();
        app.tab = Tab::System;

        let mut wide = Terminal::new(TestBackend::new(104, 26)).unwrap();
        wide.draw(|f| ui::render(f, &mut app)).unwrap();
        let text = buffer_text(&wide);
        assert!(
            text.contains("  GPU"),
            "expected 2-space indentation:\n{text}"
        );
        assert!(text.contains("dubu doctor"));
        assert!(text.contains("Quick Settings"));
        assert!(!text.contains("Fingerprint"));
        assert!(!text.contains("CMMA"));

        let mut tiny = Terminal::new(TestBackend::new(80, 12)).unwrap();
        tiny.draw(|f| ui::render(f, &mut app)).unwrap();
        app.handle_key(key(KeyCode::PageDown));
        app.handle_key(key(KeyCode::PageDown));
        tiny.draw(|f| ui::render(f, &mut app)).unwrap();
        assert!(buffer_text(&tiny).contains("dubu doctor"));

        let tab2_col = Tab::Home.label().len() as u16 + 2;
        app.handle_mouse(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: tab2_col,
                row: 1,
                modifiers: KeyModifiers::NONE,
            },
            Rect::new(0, 0, 80, 12),
        );
        assert_eq!(app.tab, Tab::Models);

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
            parse_loopback_host_port("http://localhost:13828/v1"),
            Some(("localhost".to_owned(), 13828))
        );
        assert_eq!(parse_loopback_host_port("http://10.0.0.5:13828"), None);
    }

    #[test]
    fn home_navigation_custom_pull_chat_slash_and_settings_work() {
        let mut app = fixture_app();
        app.tab = Tab::Home;
        assert_eq!(app.home_selected, 0);
        app.handle_key(key(KeyCode::Down));
        assert_eq!(app.home_selected, 1);
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Some(Action::PullModel("gemma-4-31b".to_owned()))
        );

        // Custom HF pull modal
        app.tab = Tab::Models;
        app.handle_key(key(KeyCode::Char('P')));
        assert_eq!(app.input_mode, InputMode::PullCustom);
        for ch in "owner/repo".chars() {
            app.handle_key(key(KeyCode::Char(ch)));
        }
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Some(Action::PullModel("owner/repo".to_owned()))
        );
        assert_eq!(app.input_mode, InputMode::Normal);

        // Mouse tab switch works even while inside ChatInput
        app.tab = Tab::Chat;
        app.input_mode = InputMode::ChatInput;
        let tab2_col = Tab::Home.label().len() as u16 + 2;
        app.handle_mouse(
            MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: tab2_col,
                row: 1,
                modifiers: KeyModifiers::NONE,
            },
            Rect::new(0, 0, 80, 24),
        );
        assert_eq!(app.tab, Tab::Models);
        assert_eq!(app.input_mode, InputMode::Normal);

        // Chat /think and reasoning collapse toggle
        app.tab = Tab::Chat;
        app.handle_key(key(KeyCode::Char('t')));
        assert_eq!(app.chat_reasoning, Some(true));
        app.handle_key(key(KeyCode::Char('h')));
        assert!(!app.show_reasoning);
        app.input_mode = InputMode::ChatInput;
        for ch in "/think off".chars() {
            app.handle_key(key(KeyCode::Char(ch)));
        }
        assert_eq!(app.handle_key(key(KeyCode::Enter)), None);
        assert_eq!(app.chat_reasoning, Some(false));

        // Interactive Quick Settings cycles ssd.offload auto -> always -> off
        app.tab = Tab::System;
        app.input_mode = InputMode::Normal;
        assert_eq!(app.settings[0].key, "ssd.offload");
        assert_eq!(app.settings[0].value, "auto");
        assert_eq!(
            app.handle_key(key(KeyCode::Enter)),
            Some(Action::UpdateSetting {
                key: "ssd.offload".to_owned(),
                value: "always".to_owned(),
            })
        );
        assert_eq!(
            app.handle_key(key(KeyCode::Right)),
            Some(Action::UpdateSetting {
                key: "ssd.offload".to_owned(),
                value: "off".to_owned(),
            })
        );

        // Ctrl+K toggles command palette and Enter switches tabs.
        let ctrl_k = crossterm::event::KeyEvent::new(
            KeyCode::Char('k'),
            crossterm::event::KeyModifiers::CONTROL,
        );
        assert_eq!(app.handle_key(ctrl_k), None);
        assert!(app.palette.is_some());
        for ch in "console".chars() {
            assert_eq!(app.handle_key(key(KeyCode::Char(ch))), None);
        }
        assert_eq!(app.handle_key(key(KeyCode::Enter)), None);
        assert!(app.palette.is_none());
        assert_eq!(app.tab, Tab::Chat);
    }
}
