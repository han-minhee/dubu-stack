use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use dubu_catalog::catalog::{ModelRegistry, Paths};
use dubu_core::core::{DubuConfig, NpuCapability};
use dubu_dist::dist::{DistConfig, ParallelMode};
use dubu_engine::engine::{Engine, EngineConfig, GenerateParams};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::KvDType;
use dubu_models::models::LoadOptions;
#[cfg(feature = "media")]
use dubu_server::MediaUpstream;
use dubu_server::auth::read_secret_file;
#[cfg(feature = "media")]
use dubu_server::media::{MediaConfig, MediaService};
use dubu_server::{CatalogModel, ModelRole, ServerDefaults, ServerState};

use crate::cmd::run::run_if_worker_rank;

#[cfg(feature = "cluster")]
pub(crate) async fn gateway(
    nodes: &std::path::Path,
    config: Option<&std::path::Path>,
    sets: &[String],
) -> Result<()> {
    let stack = crate::cmd::info::profile_config(config, sets)?;
    if stack.server.tls_cert.is_some() {
        bail!("gateway mode requires external TLS termination");
    }
    if stack.media.enabled && stack.media.upstream_url.is_some() {
        bail!("gateway mode requires direct ComfyUI endpoints");
    }
    #[cfg(feature = "media")]
    let media = stack
        .media
        .enabled
        .then(|| local_media(&stack))
        .transpose()?;
    #[cfg(not(feature = "media"))]
    if stack.media.enabled {
        bail!("media routes require Cargo feature `media`; rebuild with --features media");
    }
    let server = &stack.server;
    let result = dubu_server::gateway::serve(
        &server.host,
        server.port,
        nodes,
        server.api_key_file.as_deref(),
        server.max_body_bytes,
        std::time::Duration::from_secs(server.request_timeout_secs),
        #[cfg(feature = "media")]
        media.clone(),
    )
    .await;
    #[cfg(feature = "media")]
    if let Some(service) = media {
        service.shutdown();
    }
    result
}

#[cfg(feature = "media")]
fn local_media(stack: &DubuConfig) -> Result<Arc<MediaService>> {
    let mut mcfg = MediaConfig::new(
        stack.media.comfy_url.clone(),
        stack.media.state_dir.clone(),
        stack.media.lock_path.clone(),
        stack.media.workflows_dir.clone(),
    );
    mcfg.backend_mode = dubu_server::media::BackendMode::parse(&stack.media.backend)?;
    mcfg.extra_comfy_urls
        .clone_from(&stack.media.extra_comfy_urls);
    mcfg.max_active_jobs = stack.media.max_active_jobs;
    mcfg.model_root = stack.media.model_root.clone();
    mcfg.render_device = stack.media.render_device.clone();
    mcfg.tts_url = stack.media.tts_url.clone();
    mcfg.stt_url = stack.media.stt_url.clone();
    for m in &stack.media.disabled_models {
        if !m.trim().is_empty() {
            mcfg.disabled_models.insert(m.trim().to_owned());
        }
    }
    MediaService::new(mcfg, None, None)
}

#[cfg(feature = "media")]
type MediaServiceHandle = Option<Arc<MediaService>>;
#[cfg(not(feature = "media"))]
type MediaServiceHandle = ();

fn wire_server_integrations(
    mut state: ServerState,
    stack: &DubuConfig,
    enable_media: bool,
) -> Result<(ServerState, MediaServiceHandle)> {
    let api_key = stack
        .server
        .api_key_file
        .as_deref()
        .map(read_secret_file)
        .transpose()?;
    let admin_key = stack
        .server
        .admin_key_file
        .as_deref()
        .map(read_secret_file)
        .transpose()?;
    if api_key.is_some() || admin_key.is_some() {
        state = state.with_auth_keys(api_key, admin_key);
    }

    #[cfg(feature = "media")]
    let mut media_service_handle = None;
    #[cfg(not(feature = "media"))]
    let media_service_handle = ();
    if enable_media || stack.media.enabled {
        #[cfg(feature = "media")]
        {
            if let Some(ref origin) = stack.media.upstream_url {
                let bearer = stack
                    .media
                    .upstream_key_file
                    .as_deref()
                    .map(read_secret_file)
                    .transpose()?;
                state = state.with_media_upstream(MediaUpstream {
                    origin: origin.clone(),
                    bearer,
                });
            } else {
                let service = local_media(stack)?;
                media_service_handle = Some(Arc::clone(&service));
                state = state.with_media_service(service);
            }
        }
        #[cfg(not(feature = "media"))]
        {
            bail!("media routes require Cargo feature `media`; rebuild with --features media");
        }
    }

    #[cfg(target_os = "linux")]
    if stack.admission.enabled {
        let render = dubu_core::core::host::linux::render_path(&stack.media.render_device)?;
        let limits = dubu_core::core::AdmissionLimits {
            reserve_bytes: stack
                .admission
                .os_reserve_gib
                .saturating_mul(1024 * 1024 * 1024),
            max_junction_c: stack.admission.max_junction_c,
        };
        let hook =
            Arc::new(
                move || match dubu_core::core::host::linux::sample_memory_snapshot(&render) {
                    Ok(snap) => dubu_core::core::evaluate_admission(&snap, &limits, 0),
                    Err(err) => dubu_core::core::AdmissionDecision::Denied {
                        code: "telemetry_unavailable",
                        reason: err.to_string(),
                        retry_after_s: 5,
                    },
                },
            );
        state = state.with_admission(hook, stack.admission.coordination_file.clone());
    }

    Ok((state, media_service_handle))
}

fn apply_model_preset(
    stack: &DubuConfig,
    id: &str,
    default_ctx: usize,
    default_max_batch: usize,
    default_kv_dt: KvDType,
    default_repack_soa: bool,
    default_role: ModelRole,
) -> (
    usize,
    usize,
    KvDType,
    bool,
    String,
    dubu_core::core::SsdOffloadConfig,
    dubu_core::core::NpuOffloadConfig,
    ModelRole,
) {
    let mut ctx = default_ctx;
    let mut max_batch = default_max_batch;
    let mut kv_dt = default_kv_dt;
    let mut repack_soa = default_repack_soa;
    let mut recipe = stack.engine.recipe.clone();
    let mut ssd_offload = stack.ssd.clone();
    let mut npu_offload = stack.npu.clone();
    let mut role = default_role;

    if let Some(preset) = stack.models.get(id) {
        if let Some(c) = preset.ctx {
            ctx = c;
        }
        if let Some(b) = preset.max_batch {
            max_batch = b;
        }
        if let Some(ref kv) = preset.kv_dtype
            && let Ok(parsed) = KvDType::parse(kv)
        {
            kv_dt = parsed;
        }
        if let Some(rep) = preset.repack_soa {
            repack_soa = rep;
        }
        if let Some(ref rec) = preset.recipe {
            recipe = rec.clone();
        }
        if let Some(mode) = preset.ssd_offload {
            ssd_offload.mode = mode;
        }
        if let Some(mode) = preset.npu_mode {
            npu_offload.mode = mode;
        }
        if preset
            .role
            .as_deref()
            .is_some_and(|r| r.eq_ignore_ascii_case("live"))
        {
            role = ModelRole::Live;
        }
    }

    (
        ctx,
        max_batch,
        kv_dt,
        repack_soa,
        recipe,
        ssd_offload,
        npu_offload,
        role,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_local_server_state(
    dev: Device,
    id: String,
    model: PathBuf,
    stack: DubuConfig,
    npu_probe: NpuCapability,
    kv_dt: KvDType,
    repack_soa: bool,
    lazy: bool,
    loras: Vec<dubu_engine::engine::LoraLoadSpec>,
    server_defaults: ServerDefaults,
    dist_cfg: &DistConfig,
) -> Result<Option<ServerState>> {
    let default_role = if server_defaults.live_model.as_deref() == Some(id.as_str()) {
        ModelRole::Live
    } else {
        ModelRole::default()
    };
    let (ctx, max_batch, eff_kv_dt, eff_repack_soa, eff_recipe, ssd_offload, npu_offload, role) =
        apply_model_preset(
            &stack,
            &id,
            stack.engine.ctx,
            stack.engine.max_batch,
            kv_dt,
            repack_soa,
            default_role,
        );
    if lazy {
        anyhow::ensure!(
            dist_cfg.mode == ParallelMode::None && dist_cfg.world_size == 1,
            "--lazy requires local serving"
        );
        return Ok(Some(
            ServerState::with_config(
                dev,
                vec![CatalogModel {
                    role,
                    id,
                    path: model,
                    max_context_len: ctx,
                    kv_dtype: eff_kv_dt,
                    max_batch: Some(max_batch),
                    repack_soa: eff_repack_soa,
                    ssd_offload,
                    npu_offload,
                }],
                stack,
            )
            .with_defaults(server_defaults),
        ));
    }

    let engine = Engine::load_dist(
        dev.clone(),
        &model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa: eff_repack_soa,
                ssd_offload,
                ..LoadOptions::default()
            },
            max_context_len: ctx,
            kv_dtype: eff_kv_dt,
            max_batch,
            loras,
            npu_offload,
            memory_tiers: stack.memory.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget: server_defaults.speculative.expert_budget(),
            recipe: eff_recipe,
            custom_recipes: stack.recipes.clone(),
            ..EngineConfig::default()
        },
        dist_cfg,
    )?;
    if dist_cfg.mode != ParallelMode::None
        && tokio::task::block_in_place(|| run_if_worker_rank(&engine, dist_cfg))?
    {
        return Ok(None);
    }
    if engine.model.config.arch == dubu_models::models::ModelArch::MiniMaxM3 {
        let warmup_params = GenerateParams {
            max_tokens: 2,
            temperature: 0.0,
            stop_tokens: vec![],
            ..GenerateParams::default()
        };
        let _ = engine.generate_tokens_isolated(&vec![1u32; 128], &warmup_params, None);
        let warmup_p304 = GenerateParams {
            max_tokens: 1,
            temperature: 0.0,
            stop_tokens: vec![],
            ..GenerateParams::default()
        };
        let _ = engine.generate_tokens_isolated(&vec![1u32; 304], &warmup_p304, None);
    }
    Ok(Some(
        ServerState::with_loaded_engine_config(dev, id, model, Arc::new(engine), stack, npu_probe)
            .with_defaults(server_defaults),
    ))
}

fn router_catalog_from_registry(
    stack: &DubuConfig,
    kv_dt: KvDType,
    repack_soa: bool,
) -> Vec<CatalogModel> {
    let paths = Paths::resolve();
    let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
    reg.models
        .into_iter()
        .filter(|(_, m)| m.primary_path.is_file())
        .map(|(id, m)| {
            let default_role = if stack.runtime.live_model.as_deref() == Some(id.as_str()) {
                ModelRole::Live
            } else {
                ModelRole::default()
            };
            let (
                ctx,
                max_batch,
                eff_kv_dt,
                eff_repack_soa,
                _eff_recipe,
                ssd_offload,
                npu_offload,
                role,
            ) = apply_model_preset(
                stack,
                &id,
                stack.engine.ctx,
                stack.engine.max_batch,
                kv_dt,
                repack_soa,
                default_role,
            );
            CatalogModel {
                id,
                path: m.primary_path,
                max_context_len: ctx,
                kv_dtype: eff_kv_dt,
                repack_soa: eff_repack_soa,
                max_batch: Some(max_batch),
                ssd_offload,
                role,
                npu_offload,
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_serve(
    dev: Device,
    stack: DubuConfig,
    npu_probe: NpuCapability,
    model_arg: Option<String>,
    catalog: Option<PathBuf>,
    model_id: Option<String>,
    host: String,
    port: u16,
    kv_dt: KvDType,
    repack_soa: bool,
    lazy: bool,
    enable_media: bool,
    lora_specs: Vec<dubu_engine::engine::LoraLoadSpec>,
    server_defaults: ServerDefaults,
    dist_cfg: DistConfig,
) -> Result<()> {
    anyhow::ensure!(
        stack.server.tls_cert.is_none(),
        "direct serving requires external TLS termination"
    );
    let backend_label = format!("{} ({})", dev.profile.name, dev.profile.backend_name);
    let kv_label = format!("{kv_dt:?}").to_ascii_lowercase();
    let reasoning_on = server_defaults.reasoning;
    let base_state = if let Some(catalog) = catalog {
        let specs: Vec<CatalogModel> = serde_json::from_reader(std::fs::File::open(&catalog)?)
            .with_context(|| format!("read server catalog {}", catalog.display()))?;
        let mut ids = std::collections::BTreeSet::new();
        anyhow::ensure!(
            !specs.is_empty()
                && specs.iter().all(|spec| {
                    !spec.id.is_empty()
                        && ids.insert(&spec.id)
                        && spec.path.is_file()
                        && spec.max_context_len >= 64
                }),
            "server catalog requires unique IDs, staged files, and context >= 64"
        );
        if dist_cfg.mode == ParallelMode::None {
            anyhow::ensure!(
                dist_cfg.world_size == 1 && dist_cfg.rank == 0,
                "local serving requires one rank"
            );
            ServerState::with_config(dev, specs, stack.clone()).with_defaults(server_defaults)
        } else {
            anyhow::ensure!(
                matches!(
                    dist_cfg.mode,
                    ParallelMode::PipelineParallel
                        | ParallelMode::TensorParallel
                        | ParallelMode::Auto
                ) && dist_cfg.world_size >= 2
                    && dist_cfg.rank == 0
                    && specs.len() == 1,
                "distributed serving requires rank 0 of a world_size >= 2 cluster and one model"
            );
            let spec = specs
                .into_iter()
                .next()
                .context("missing distributed model")?;
            let engine = Engine::load_dist(
                dev.clone(),
                &spec.path,
                EngineConfig {
                    load_options: LoadOptions {
                        repack_soa: spec.repack_soa,
                        ssd_offload: spec.ssd_offload.clone(),
                        ..LoadOptions::default()
                    },
                    max_context_len: spec.max_context_len,
                    kv_dtype: spec.kv_dtype,
                    max_batch: spec.max_batch.unwrap_or(stack.engine.max_batch),
                    loras: lora_specs.clone(),
                    npu_offload: spec.npu_offload.clone(),
                    memory_tiers: stack.memory.clone(),
                    reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                    moe_spec_expert_budget: server_defaults.speculative.expert_budget(),
                    recipe: stack.engine.recipe.clone(),
                    custom_recipes: stack.recipes.clone(),
                    ..EngineConfig::default()
                },
                &dist_cfg,
            )?;
            ServerState::with_fixed_engine_config(
                dev,
                spec,
                Arc::new(engine),
                stack.clone(),
                npu_probe,
            )
            .with_defaults(server_defaults)
        }
    } else if let Some(raw_model) = model_arg {
        let candidate = PathBuf::from(&raw_model);
        let (id, model_path) = if candidate.is_file() {
            let id = model_id.unwrap_or_else(|| {
                candidate
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("dubu-model")
                    .to_owned()
            });
            (id, candidate)
        } else {
            let paths = Paths::resolve();
            let reg = ModelRegistry::load(&paths.registry_path).unwrap_or_default();
            let Some(resolved) = reg.resolve_path(&raw_model) else {
                bail!(
                    "model '{raw_model}' not found locally. Download it with:\n  dubu pull {raw_model}\nOr pass a local GGUF/.dubu path."
                );
            };
            (model_id.unwrap_or(raw_model), resolved)
        };
        let Some(st) = build_local_server_state(
            dev,
            id,
            model_path,
            stack.clone(),
            npu_probe,
            kv_dt,
            repack_soa,
            lazy,
            lora_specs,
            server_defaults,
            &dist_cfg,
        )?
        else {
            return Ok(());
        };
        st
    } else {
        anyhow::ensure!(
            dist_cfg.world_size == 1 && dist_cfg.rank == 0,
            "distributed serving requires an explicit model or catalog"
        );
        // Zero-arg Router Mode: register all installed models for on-demand loading.
        let entries = router_catalog_from_registry(&stack, kv_dt, repack_soa);
        if entries.is_empty() {
            eprintln!("[dubu] Router Mode on http://{host}:{port} (0 installed models)");
            eprintln!("[dubu] tip: pull a model with `dubu pull qwen3-0.6b`");
        } else {
            let ids: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();
            eprintln!(
                "[dubu] Router Mode on http://{host}:{port} ({} model(s): {})",
                entries.len(),
                ids.join(", ")
            );
        }
        ServerState::with_config(dev, entries, stack.clone()).with_defaults(server_defaults)
    };

    let (state, media_service) = wire_server_integrations(base_state, &stack, enable_media)?;
    let display_host = match host.as_str() {
        "0.0.0.0" => "127.0.0.1",
        "::" => "[::1]",
        h => h,
    };
    let endpoint = format!("http://{display_host}:{port}");
    let topo = dubu_core::core::MemoryTopology::detect();
    let budget = dubu_core::core::MemoryBudget::for_topology(&topo);
    let total_gib = topo.total_reported_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let alloc_gib = budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    let ratio = if total_gib > 0.0 {
        alloc_gib / total_gib
    } else {
        0.0
    };
    eprintln!(
        "{}\n{}",
        crate::output::bold("DUBU server ready"),
        crate::output::render_fields(&[
            ("Endpoint", endpoint.clone()),
            ("Backend", format!("{backend_label} · kv={kv_label}")),
            (
                "Memory",
                crate::output::render_progress_bar(
                    ratio,
                    18,
                    &format!("{alloc_gib:.1}/{total_gib:.1} GiB usable"),
                ),
            ),
            (
                "Mode",
                format!(
                    "reasoning={} · media={} · ssd.offload={}",
                    if reasoning_on { "on" } else { "off" },
                    if enable_media { "on" } else { "off" },
                    stack.ssd.mode.as_str()
                ),
            ),
            ("Next", format!("dubu chat --url {endpoint}")),
        ])
    );
    let res = dubu_server::serve(Arc::new(state), &format!("{host}:{port}")).await;
    #[cfg(feature = "media")]
    if let Some(svc) = media_service {
        svc.shutdown();
    }
    #[cfg(not(feature = "media"))]
    let _ = media_service;
    res
}

pub(crate) fn cmd_worker(
    dev: Device,
    model_path: PathBuf,
    stack: &DubuConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    dist_cfg: DistConfig,
) -> Result<()> {
    let engine = Engine::load_dist(
        dev,
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype,
            max_batch: stack.engine.max_batch,
            npu_offload: stack.npu.clone(),
            memory_tiers: stack.memory.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            ..EngineConfig::default()
        },
        &dist_cfg,
    )?;
    eprintln!(
        "dubu worker rank {}/{} ready (GPU resident: {:.2} MiB)",
        dist_cfg.rank,
        dist_cfg.world_size,
        engine.model.weights.total_gpu_bytes as f64 / (1024.0 * 1024.0),
    );
    engine.run_worker_loop()?;
    Ok(())
}
