#[cfg(target_os = "linux")]
mod appliance {
    use std::collections::BTreeMap;
    use std::env;
    use std::fs;
    use std::os::unix::fs::FileTypeExt;
    use std::os::unix::process::CommandExt;
    use std::path::{Path, PathBuf};
    use std::process::Command as Exec;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use anyhow::{Context, Result, bail, ensure};
    use dubu_appliance::admission::{
        AdmissionDecision, AdmissionLimits, RestartTracker, evaluate_admission,
    };
    use dubu_appliance::backend::Backend;
    use dubu_appliance::catalog::{GIB, Kind, generation_budget};
    use dubu_appliance::gateway::{
        AdmissionHook, GatewayOptions, MediaUpstream, Models, TelemetryHook,
        pingap_config_with_timeout, router_with_options,
    };
    use dubu_appliance::linux::{
        Transport, peers, private_address, render_path, require_device_access,
        sample_memory_snapshot, setting, uid, validate_device_capacity, worker_arguments,
    };
    use dubu_appliance::profile::write_preset;
    use dubu_appliance::staging::{Hub, VerifyMode, stage};
    use tokio::net::TcpListener;
    use tokio::process::{Child, Command};
    use tokio::signal::unix::{SignalKind, signal};

    const RUN: &str = "/run/dubu";
    const CACHE: &str = "/var/cache/dubu/models";
    const DUBU_BIN: &str = "/opt/dubu/bin/dubu";
    const PINGAP: &str = "/opt/dubu/bin/pingap";
    const BACKEND_ADDRESS: &str = "127.0.0.1:13305";
    const ROUTER_ADDRESS: &str = "127.0.0.1:13306";

    fn env_flag(name: &str, fallback: &str) -> Result<bool> {
        match setting(name, fallback).as_str() {
            "0" => Ok(false),
            "1" => Ok(true),
            _ => bail!("{name} must be 0 or 1"),
        }
    }

    fn strip_llama_env(command: &mut Exec) {
        for (name, _) in
            env::vars_os().filter(|(name, _)| name.to_string_lossy().starts_with("LLAMA_ARG_"))
        {
            command.env_remove(name);
        }
    }

    fn transport_env(command: &mut Exec, transport: Transport) -> &mut Exec {
        command.env("DUBU_RPC_TRANSPORT", transport.name()).env(
            "GGML_RPC_USB4",
            if transport == Transport::Usb4 {
                "1"
            } else {
                "0"
            },
        )
    }

    fn worker(transport: Transport) -> Result<()> {
        let source = private_address(&setting("DUBU_RPC_ALLOWED_PEER", "127.0.0.1"))?;
        let args = worker_arguments(
            &setting("RPC_LISTEN_IP", "127.0.0.1"),
            &setting("RPC_PORT", "50052"),
            transport,
        )?;
        Err(transport_env(&mut Exec::new(DUBU_BIN), transport)
            .env("DUBU_RPC_ALLOWED_PEER", source.to_string())
            .arg("worker")
            .args(args)
            .exec()
            .into())
    }

    fn head(capacity: u64, transport: Transport, render: PathBuf) -> Result<()> {
        let run = Path::new(RUN);
        let peers = peers(&setting("RPC_PEERS", ""))?;
        ensure!(
            peers.is_empty() == (transport == Transport::Local),
            "select local for a single node or tcp/usb4 with RPC_PEERS"
        );
        let declared = setting("NODE_GIB_LIST", "");
        let nodes = if declared.is_empty() {
            vec![capacity]
        } else {
            declared
                .split(',')
                .map(str::parse::<u64>)
                .collect::<std::result::Result<_, _>>()
                .context("invalid node capacity")?
        };
        ensure!(
            nodes.len() == 1 + peers.len()
                && !nodes.contains(&0)
                && nodes[0] <= capacity
                && nodes.iter().all(|&size| size <= nodes[0]),
            "NODE_GIB_LIST must be head-first, measured and match peer count"
        );

        let repo = setting("HF_REPO", "");
        let revision = setting("HF_REVISION", "");
        let token = env::var_os("HF_TOKEN_FILE")
            .filter(|value| !value.is_empty())
            .map(fs::read_to_string)
            .transpose()?;
        let hub = Hub {
            repo: &repo,
            revision: &revision,
            token: token.as_deref().unwrap_or_default().trim(),
        };
        let local = env::var_os("DUBU_MANIFEST_FILE")
            .filter(|value| !value.is_empty())
            .map(PathBuf::from);
        let offline = env_flag("DUBU_OFFLINE", "0")?;
        let mut manifest = hub.manifest(
            nodes.len(),
            local.as_deref(),
            env_flag("DUBU_ALLOW_CANDIDATE", "0")?,
            offline,
        )?;
        let default = manifest.select(
            &setting("DUBU_GENERATION_MODEL", ""),
            &setting("DUBU_GENERATION_MODELS", ""),
            &setting("DUBU_OPTIONAL_EMBEDDINGS", ""),
        )?;

        let locked = manifest
            .models
            .iter()
            .map(|model| model.kv_bytes.unwrap_or_default())
            .collect::<Vec<_>>();
        generation_budget(&manifest, &nodes, &locked)?;
        let verify = match setting("DUBU_CACHE_VERIFY_MODE", "buffered").as_str() {
            "buffered" => VerifyMode::Buffered,
            "direct" => VerifyMode::Direct,
            _ => bail!("DUBU_CACHE_VERIFY_MODE must be buffered or direct"),
        };
        let key = fs::read_to_string(setting("API_KEY_FILE", "/run/secrets/api_key"))
            .context("read API key file")?;
        let tls = env_flag("DUBU_TLS", "1")?.then_some((
            Path::new("/run/secrets/tls.crt"),
            Path::new("/run/secrets/tls.key"),
        ));
        let pingap_path = run.join("pingap.toml");
        let generation_timeouts = manifest
            .models
            .iter()
            .filter_map(|model| {
                model
                    .request_timeout_seconds
                    .map(|seconds| (model.id.clone(), Duration::from_secs(seconds)))
            })
            .collect::<BTreeMap<_, _>>();
        fs::write(
            &pingap_path,
            pingap_config_with_timeout(
                "0.0.0.0:8000",
                ROUTER_ADDRESS,
                tls,
                generation_timeouts
                    .values()
                    .copied()
                    .max()
                    .unwrap_or_default(),
            )?,
        )?;
        let status = Exec::new(PINGAP)
            .env("PINGAP_DISABLE_ACME", "1")
            .arg("-t")
            .arg("-c")
            .arg(&pingap_path)
            .status()?;
        ensure!(status.success(), "Pingap configuration validation failed");

        let staged = stage(&manifest, Path::new(CACHE), &hub, offline, verify)?;
        let measured = staged
            .iter()
            .map(|model| model.kv_bytes)
            .collect::<Vec<_>>();
        let budgets = generation_budget(&manifest, &nodes, &measured)?;
        println!("UMA capacity (GiB): {nodes:?}. Generation split: {budgets:?}.");

        let native_logs = env_flag("DUBU_NATIVE_LOGS", "0")?;
        let mut presets = String::new();
        let mut routes = Models::new();
        for (model, staged) in manifest.models.iter().zip(staged) {
            let runtime_model = staged.runtime_model(run, model)?;
            write_preset(
                &mut presets,
                &runtime_model,
                model,
                &peers,
                &budgets,
                native_logs,
            )?;
            routes.insert(model.id.clone(), model.kind);
        }
        let preset = run.join("llama-models.ini");
        fs::write(&preset, presets)?;
        let embeddings = routes
            .iter()
            .filter(|(_, kind)| **kind == Kind::Embedding)
            .map(|(model, _)| model.clone())
            .collect::<Vec<_>>();
        let cache = run.join("llama-cache");
        fs::create_dir_all(&cache)?;
        let reserve_gib = setting("DUBU_OS_RESERVE_GIB", "16")
            .parse::<u64>()
            .context("invalid DUBU_OS_RESERVE_GIB")?;
        let max_junction_c = setting("DUBU_MAX_JUNCTION_C", "95")
            .parse::<f32>()
            .context("invalid DUBU_MAX_JUNCTION_C")?;
        ensure!(
            max_junction_c.is_finite() && max_junction_c > 0.0,
            "DUBU_MAX_JUNCTION_C must be positive"
        );
        let startup_smoke = env_flag("DUBU_STARTUP_SMOKE", "1")?;
        let coordination_file = {
            let value = setting("DUBU_COORDINATION_FILE", "");
            (!value.trim().is_empty()).then(|| PathBuf::from(value))
        };
        let media_upstream = {
            let origin = setting("DUBU_MEDIA_UPSTREAM", "");
            if origin.trim().is_empty() {
                None
            } else {
                let key_path = setting("DUBU_MEDIA_API_KEY_FILE", "");
                let bearer = if key_path.trim().is_empty() {
                    None
                } else {
                    Some(
                        fs::read_to_string(key_path.trim())
                            .context("read DUBU_MEDIA_API_KEY_FILE")?
                            .trim_end_matches(['\r', '\n'])
                            .to_owned(),
                    )
                };
                Some(MediaUpstream {
                    origin: origin.trim().to_owned(),
                    bearer,
                })
            }
        };
        let active_model_watch = Arc::new(Mutex::new(Some(default.clone())));
        let limits = AdmissionLimits {
            reserve_bytes: reserve_gib
                .checked_mul(GIB)
                .context("DUBU_OS_RESERVE_GIB exceeds range")?,
            max_junction_c,
        };
        let render_for_admission = render.clone();
        let admission: AdmissionHook =
            Arc::new(
                move || match sample_memory_snapshot(&render_for_admission) {
                    Ok(snapshot) => evaluate_admission(&snapshot, &limits, 0),
                    Err(error) => {
                        eprintln!("UMA memory snapshot probe failed: {error:#}");
                        AdmissionDecision::Denied {
                            code: "insufficient_headroom",
                            reason: "Unable to verify unified memory headroom".to_owned(),
                            retry_after_s: 5,
                        }
                    }
                },
            );
        let render_for_telemetry = render.clone();
        let telemetry: TelemetryHook =
            Arc::new(move || sample_memory_snapshot(&render_for_telemetry).ok());

        let media_config = {
            let comfy_url = setting("DUBU_COMFY_URL", "");
            if comfy_url.trim().is_empty() {
                None
            } else {
                let state_dir =
                    PathBuf::from(setting("DUBU_MEDIA_STATE_DIR", "/var/cache/dubu/media"));
                let lock_path = PathBuf::from(setting(
                    "DUBU_MEDIA_LOCK",
                    "/opt/dubu/catalog/media/lock.json",
                ));
                let workflows_dir = PathBuf::from(setting(
                    "DUBU_MEDIA_WORKFLOWS_DIR",
                    "/opt/dubu/catalog/media/workflows",
                ));
                let mut cfg = dubu_media::MediaConfig::new(
                    comfy_url.trim(),
                    state_dir,
                    lock_path,
                    workflows_dir,
                );
                cfg.render_device = render.display().to_string();
                let root = setting("DUBU_MEDIA_MODEL_ROOT", "");
                if !root.trim().is_empty() {
                    cfg.model_root = Some(PathBuf::from(root.trim()));
                }
                Some(cfg)
            }
        };
        let render_for_media = render;
        let limits_for_media = limits;
        let media_admission: dubu_media::AdmissionHook =
            Arc::new(
                move |_model| match sample_memory_snapshot(&render_for_media) {
                    Ok(snapshot) => match evaluate_admission(&snapshot, &limits_for_media, 0) {
                        AdmissionDecision::Admitted { .. } => Ok(()),
                        AdmissionDecision::Denied { code, .. } => {
                            Err((code.to_owned(), Some(snapshot.gtt_used_bytes)))
                        }
                    },
                    Err(_) => Err(("insufficient_headroom".to_owned(), None)),
                },
            );
        let media_yield: Option<dubu_media::YieldHook> = coordination_file.clone().map(|coord| {
            Arc::new(move |priority: &str, waited: Duration| {
                let Ok(raw) = fs::read(&coord) else {
                    return false;
                };
                let Ok(state) =
                    serde_json::from_slice::<dubu_appliance::admission::CoordinationState>(&raw)
                else {
                    return false;
                };
                if state.active_generation_requests == 0 {
                    return false;
                }
                let limit = if priority == "P2_image" {
                    Duration::from_secs(30)
                } else {
                    Duration::from_secs(90)
                };
                waited < limit
            }) as dubu_media::YieldHook
        });

        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?
            .block_on(async move {
                let media_service = media_config
                    .map(|cfg| {
                        dubu_media::MediaService::new(cfg, media_yield, Some(media_admission))
                    })
                    .transpose()?;
                let backend = Backend::new(format!("http://{BACKEND_ADDRESS}"))?;
                let app = router_with_options(
                    routes.clone(),
                    default.clone(),
                    key.trim_end_matches(['\r', '\n']),
                    backend.clone(),
                    GatewayOptions {
                        generation_timeouts,
                        admission: Some(admission),
                        coordination_file,
                        telemetry: Some(telemetry),
                        media_service,
                        media_upstream,
                        active_model_watch: Some(active_model_watch.clone()),
                    },
                )?;
                let process = Head {
                    preset,
                    cache,
                    transport,
                    backend,
                    routes,
                    default,
                    embeddings,
                    startup_smoke,
                    active_model_watch,
                    app,
                    pingap_path,
                };
                process.supervise().await
            })
    }

    struct Head {
        preset: PathBuf,
        cache: PathBuf,
        transport: Transport,
        backend: Backend,
        routes: Models,
        default: String,
        embeddings: Vec<String>,
        startup_smoke: bool,
        active_model_watch: Arc<Mutex<Option<String>>>,
        app: axum::Router,
        pingap_path: PathBuf,
    }

    impl Head {
        async fn supervise(self) -> Result<()> {
            let mut interrupt = signal(SignalKind::interrupt())?;
            let mut terminate = signal(SignalKind::terminate())?;
            let mut children = Vec::new();
            let result = tokio::select! {
                result = self.serve(&mut children) => result,
                _ = interrupt.recv() => Ok(()),
                _ = terminate.recv() => Ok(()),
            };
            send_signal(&children, libc::SIGTERM);
            let stopped = tokio::time::timeout(Duration::from_secs(10), async {
                for (_, child) in &mut children {
                    let _ = child.wait().await;
                }
            })
            .await;
            if stopped.is_err() {
                send_signal(&children, libc::SIGKILL);
                for (_, child) in &mut children {
                    let _ = child.wait().await;
                }
            }
            result
        }

        async fn spawn_and_ready_backend(&self) -> Result<(i32, Child)> {
            let mut native = Exec::new(DUBU_BIN);
            strip_llama_env(&mut native);
            transport_env(&mut native, self.transport)
                .env("DUBU_CACHE", &self.cache)
                .args(["serve", "--host", "127.0.0.1", "--port", "13305", "--model"])
                .arg(&self.default)
                .arg("--preset-file")
                .arg(&self.preset);
            let mut child = spawn(native)?;
            let deadline = Instant::now() + Duration::from_secs(45);
            loop {
                match self.backend.readiness(&self.routes).await {
                    Ok(()) => break,
                    Err(error) if child.1.try_wait()?.is_some() || Instant::now() >= deadline => {
                        return Err(error).context("dubu-server did not start");
                    }
                    Err(_) => tokio::time::sleep(Duration::from_millis(250)).await,
                }
            }
            let target_generation = self
                .active_model_watch
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .clone()
                .unwrap_or_else(|| self.default.clone());
            for model in std::iter::once(&target_generation).chain(&self.embeddings) {
                self.backend.load(&self.routes, model).await?;
            }
            self.backend
                .check_generation(&self.routes, &target_generation)
                .await?;
            if self.startup_smoke {
                self.backend.smoke_generation(&target_generation).await?;
            }
            Ok(child)
        }

        async fn serve(self, children: &mut Vec<(i32, Child)>) -> Result<()> {
            children.push(self.spawn_and_ready_backend().await?);
            let listener = TcpListener::bind(ROUTER_ADDRESS).await?;
            let mut pingap = Exec::new(PINGAP);
            pingap
                .env("PINGAP_DISABLE_ACME", "1")
                .arg("-c")
                .arg(&self.pingap_path);
            children.push(spawn(pingap)?);

            let app = self.app.clone();
            let mut server = std::pin::pin!(async move {
                axum::serve(listener, app).await.context("router stopped")
            });
            let mut tracker = RestartTracker::default();
            loop {
                tokio::select! {
                    result = &mut server => return result,
                    _ = tokio::time::sleep(Duration::from_millis(250)) => {
                        if let Some(status) = children[1].1.try_wait()? {
                            bail!("pingap exited: {status}");
                        }
                        if let Some(status) = children[0].1.try_wait()? {
                            let Some(delay) = tracker.record_failure(Instant::now()) else {
                                bail!("dubu-server exited repeatedly ({status}); quarantined");
                            };
                            eprintln!(
                                "dubu-server exited ({status}); restarting in {}s",
                                delay.as_secs()
                            );
                            tokio::time::sleep(delay).await;
                            children[0] = self.spawn_and_ready_backend().await?;
                        }
                    }
                }
            }
        }
    }

    fn spawn(mut command: Exec) -> Result<(i32, Child)> {
        command.process_group(0);
        let child = Command::from(command).kill_on_drop(true).spawn()?;
        let group = i32::try_from(child.id().context("child has no process ID")?)?;
        Ok((group, child))
    }

    fn send_signal(children: &[(i32, Child)], signal: i32) {
        for (group, _) in children {
            // SAFETY: each positive group ID comes from a directly spawned process with its own group.
            unsafe { libc::kill(-group, signal) };
        }
    }

    pub fn run() -> Result<()> {
        // SAFETY: umask changes only file creation permissions and is set before starting threads.
        unsafe { libc::umask(0o077) };
        ensure!(
            uid() != 0,
            "start as a non-root user with GPU supplementary groups"
        );
        for subdir in ["home", "xdg"] {
            fs::create_dir_all(Path::new(RUN).join(subdir))?;
        }
        let transport = Transport::parse(&setting("DUBU_RPC_TRANSPORT", "local"))?;
        if transport == Transport::Usb4 {
            let socket = PathBuf::from(setting("USB4_RDMA_SOCKET", ""));
            ensure!(
                fs::metadata(&socket).is_ok_and(|metadata| metadata.file_type().is_socket()),
                "matching usb4-rdma socket is required"
            );
            require_device_access(&socket)?;
            let ready = Exec::new("/opt/dubu/bin/usb4-rdma-ctl")
                .arg("monitor")
                .arg("--socket")
                .arg(&socket)
                .arg("--links")
                .output()
                .context("query USB4 fabric readiness")?;
            ensure!(
                ready.status.success(),
                "USB4 fabric is unavailable: {}",
                String::from_utf8_lossy(&ready.stderr).trim()
            );
        }
        let render = render_path(&setting("DUBU_RENDER_DEVICE", "/dev/dri/renderD128"))?;
        let capacity = validate_device_capacity(&render)?;
        match setting("NODE_ROLE", "head").as_str() {
            "head" => head(capacity, transport, render),
            "worker" => worker(transport),
            _ => bail!("NODE_ROLE must be head or worker"),
        }
    }
}

#[cfg(target_os = "linux")]
fn main() -> std::process::ExitCode {
    match appliance::run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("dubu-llm startup failed: {error:#}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("dubu-appliance requires Linux");
    std::process::exit(1);
}
