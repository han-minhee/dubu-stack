use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use dubu::tooling::catalog::{ModelRegistry, Paths};
use dubu::tooling::core::{DubuConfig, NpuCapability};
use dubu::tooling::dist::{DistConfig, ParallelMode};
use dubu::tooling::engine::{Engine, EngineConfig, GenerateParams};
use dubu::tooling::kernels::Device;
use dubu::tooling::kv::KvDType;
use dubu::tooling::models::LoadOptions;
use dubu_server::auth::read_secret_file;
use dubu_server::media::{MediaConfig, MediaService};
use dubu_server::{CatalogModel, MediaUpstream, ModelRole, ServerDefaults, ServerState};

use crate::run_cmd::run_if_worker_rank;

pub(crate) async fn gateway(
    nodes: &std::path::Path,
    config: Option<&std::path::Path>,
    sets: &[String],
) -> Result<()> {
    let stack = crate::info_cmd::profile_config(config, sets)?;
    if stack.server.tls_cert.is_some() {
        bail!("gateway mode requires external TLS termination");
    }
    if stack.media.enabled && stack.media.upstream_url.is_some() {
        bail!("gateway mode requires direct ComfyUI endpoints");
    }
    let media = stack
        .media
        .enabled
        .then(|| local_media(&stack))
        .transpose()?;
    let server = &stack.server;
    let result = dubu_server::gateway::serve(
        &server.host,
        server.port,
        nodes,
        server.api_key_file.as_deref(),
        server.max_body_bytes,
        std::time::Duration::from_secs(server.request_timeout_secs),
        media.clone(),
    )
    .await;
    if let Some(service) = media {
        service.shutdown();
    }
    result
}

fn local_media(stack: &DubuConfig) -> Result<Arc<MediaService>> {
    let mut mcfg = MediaConfig::new(
        stack.media.comfy_url.clone(),
        stack.media.state_dir.clone(),
        stack.media.lock_path.clone(),
        stack.media.workflows_dir.clone(),
    );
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

fn wire_server_integrations(
    mut state: ServerState,
    stack: &DubuConfig,
    enable_media: bool,
) -> Result<(ServerState, Option<Arc<MediaService>>)> {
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

    let mut media_service_handle = None;
    if enable_media || stack.media.enabled {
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

    #[cfg(target_os = "linux")]
    if stack.admission.enabled {
        let render = dubu::tooling::core::host::linux::render_path(&stack.media.render_device)?;
        let limits = dubu::tooling::core::AdmissionLimits {
            reserve_bytes: stack
                .admission
                .os_reserve_gib
                .saturating_mul(1024 * 1024 * 1024),
            max_junction_c: stack.admission.max_junction_c,
        };
        let hook =
            Arc::new(move || {
                match dubu::tooling::core::host::linux::sample_memory_snapshot(&render) {
                    Ok(snap) => dubu::tooling::core::evaluate_admission(&snap, &limits, 0),
                    Err(err) => dubu::tooling::core::AdmissionDecision::Denied {
                        code: "telemetry_unavailable",
                        reason: err.to_string(),
                        retry_after_s: 5,
                    },
                }
            });
        state = state.with_admission(hook, stack.admission.coordination_file.clone());
    }

    Ok((state, media_service_handle))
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
    loras: Vec<dubu::tooling::engine::LoraLoadSpec>,
    server_defaults: ServerDefaults,
    dist_cfg: &DistConfig,
) -> Result<Option<ServerState>> {
    if lazy {
        anyhow::ensure!(
            dist_cfg.mode == ParallelMode::None && dist_cfg.world_size == 1,
            "--lazy requires local serving"
        );
        let role = if server_defaults.live_model.as_deref() == Some(id.as_str()) {
            ModelRole::Live
        } else {
            ModelRole::default()
        };
        return Ok(Some(
            ServerState::with_config(
                dev,
                vec![CatalogModel {
                    role,
                    id,
                    path: model,
                    max_context_len: stack.engine.ctx,
                    kv_dtype: kv_dt,
                    max_batch: Some(stack.engine.max_batch),
                    repack_soa,
                    ssd_offload: stack.ssd.clone(),
                    npu_offload: stack.npu.clone(),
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
                repack_soa,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.ctx,
            kv_dtype: kv_dt,
            max_batch: stack.engine.max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            memory_tiers: stack.memory.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget: server_defaults.speculative.expert_budget(),
        },
        dist_cfg,
    )?;
    if dist_cfg.mode != ParallelMode::None
        && tokio::task::block_in_place(|| run_if_worker_rank(&engine, dist_cfg))?
    {
        return Ok(None);
    }
    if engine.model.config.arch == dubu::tooling::models::ModelArch::MiniMaxM3 {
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
            let role = if stack.runtime.live_model.as_deref() == Some(id.as_str()) {
                ModelRole::Live
            } else {
                ModelRole::default()
            };
            CatalogModel {
                id,
                path: m.primary_path,
                max_context_len: stack.engine.ctx,
                kv_dtype: kv_dt,
                repack_soa,
                max_batch: Some(stack.engine.max_batch),
                ssd_offload: stack.ssd.clone(),
                role,
                npu_offload: stack.npu.clone(),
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
    lora_specs: Vec<dubu::tooling::engine::LoraLoadSpec>,
    server_defaults: ServerDefaults,
    dist_cfg: DistConfig,
) -> Result<()> {
    anyhow::ensure!(
        stack.server.tls_cert.is_none(),
        "direct serving requires external TLS termination"
    );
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
        eprintln!(
            "[dubu] starting Router Mode on http://{host}:{port} ({} installed model(s))",
            entries.len()
        );
        ServerState::with_config(dev, entries, stack.clone()).with_defaults(server_defaults)
    };

    let (state, media_service) = wire_server_integrations(base_state, &stack, enable_media)?;
    let res = dubu_server::serve(Arc::new(state), &format!("{host}:{port}")).await;
    if let Some(svc) = media_service {
        svc.shutdown();
    }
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
