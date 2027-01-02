mod palette;
mod state;
mod telemetry;
#[cfg(test)]
mod tests;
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

use crate::cmd::info;
use crate::fit;
use crate::server_client::{ChatStreamEvent, LiveServerStatus, ServerClient, configured_client};
use crate::tui::state::{Action, AppState, ClusterSnapshot, LogLevel, SettingItem};

enum BgEvent {
    Key(crossterm::event::KeyEvent),
    Mouse(MouseEvent),
    Resize,
    Status(LiveServerStatus),
    CatalogLoaded(CatalogSnapshot),
    PullDone(String, std::result::Result<String, String>),
    RemoveDone(String, std::result::Result<(), String>),
    BenchDone(String, std::result::Result<String, String>),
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
        cmd.creation_flags(0x08000000);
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
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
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

fn run_quick_bench_bg(model_id: String, backend: String, tx: mpsc::UnboundedSender<BgEvent>) {
    tokio::task::spawn_blocking(move || {
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(err) => {
                let _ = tx.send(BgEvent::BenchDone(model_id, Err(err.to_string())));
                return;
            }
        };
        let out = Command::new(exe)
            .args([
                "--backend",
                &backend,
                "bench",
                "run",
                &model_id,
                "--preset",
                "quick",
            ])
            .output();
        match out {
            Ok(res) if res.status.success() => {
                let _ = tx.send(BgEvent::BenchDone(
                    model_id.clone(),
                    Ok(format!("Quick bench passed for '{model_id}'")),
                ));
            }
            Ok(res) => {
                let stderr = String::from_utf8_lossy(&res.stderr);
                let first_line = stderr.lines().last().unwrap_or("bench failed");
                let _ = tx.send(BgEvent::BenchDone(
                    model_id,
                    Err(first_line.trim().to_owned()),
                ));
            }
            Err(err) => {
                let _ = tx.send(BgEvent::BenchDone(model_id, Err(err.to_string())));
            }
        }
    });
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
        Some(dev) => info::resolve_stack_config(dev, config_path, sets, backend_override)
            .map(|(s, _, _)| s)
            .unwrap_or_default(),
        None => info::profile_config(config_path, sets).unwrap_or_default(),
    };
    let usb4_links = dubu_dist::dist::net::discover_usb4_interfaces_with_override(
        stack.cluster.usb4_addr.as_deref(),
    );
    let cluster = ClusterSnapshot::from_config(&stack.cluster, usb4_links);
    let settings = SettingItem::from_config(&stack);

    let mut app = AppState::new(
        hw,
        initial_status,
        catalog.label.clone(),
        models,
        cluster,
        settings,
    );
    app.telemetry.sample();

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
                if app.tick.is_multiple_of(4) {
                    app.telemetry.sample();
                }
                if let Some(child) = managed_child.as_mut()
                    && let Ok(Some(exit)) = child.try_wait()
                {
                    managed_child = None;
                    app.managed_server_pid = None;
                    confirm_exit = false;
                    app.set_toast(format!("Local server exited ({exit})"), !exit.success());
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
                app.clamp_selection();
                app.push_log(
                    LogLevel::Info,
                    format!(
                        "Catalog loaded: {} ({} entries)",
                        catalog.label,
                        app.models.len()
                    ),
                );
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
            BgEvent::BenchDone(id, res) => {
                app.benching_model = None;
                match res {
                    Ok(msg) => app.set_toast(msg, false),
                    Err(err) => app.set_toast(format!("Bench '{id}' failed: {err}"), true),
                }
            }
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
                            app.telemetry.sample();
                            let usb4_links =
                                dubu_dist::dist::net::discover_usb4_interfaces_with_override(
                                    stack.cluster.usb4_addr.as_deref(),
                                );
                            app.cluster = ClusterSnapshot::from_config(&stack.cluster, usb4_links);
                            catalog =
                                load_selected_catalog_local(&paths, catalog_dir.as_deref(), &hub);
                            app.catalog_label = catalog.label.clone();
                            app.models = fit::assess_catalog_entries(
                                &app.hardware,
                                &catalog.entries,
                                &app.server.models,
                                true,
                            );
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
                        Action::BenchModel(id) => {
                            if app.benching_model.is_some() {
                                app.set_toast("Another benchmark is already running", true);
                            } else {
                                app.benching_model = Some(id.clone());
                                app.set_toast(format!("Benchmarking '{id}'…"), false);
                                run_quick_bench_bg(id, backend_owned.clone(), tx.clone());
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
                            match info::save_config_pairs(
                                config_owned.as_deref(),
                                std::slice::from_ref(&pair),
                            ) {
                                Ok(_) => {
                                    let refreshed = match dev.as_ref() {
                                        Some(d) => info::resolve_stack_config(
                                            d,
                                            config_owned.as_deref(),
                                            sets,
                                            backend_override,
                                        )
                                        .map(|(s, _, _)| s)
                                        .ok(),
                                        None => {
                                            info::profile_config(config_owned.as_deref(), sets).ok()
                                        }
                                    };
                                    if let Some(updated) = refreshed {
                                        stack = updated;
                                        app.settings = SettingItem::from_config(&stack);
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
