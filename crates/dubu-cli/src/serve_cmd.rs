use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use dubu_core::{NpuCapability, StackConfig};
use dubu_dist::{DistConfig, ParallelMode};
use dubu_engine::{Engine, EngineConfig, GenerateParams};
use dubu_kernels::UmaDevice;
use dubu_kv::KvDType;
use dubu_models::LoadOptions;
use dubu_server::{CatalogModel, ServerDefaults, ServerState};

use crate::run_cmd::run_if_worker_rank;

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_local_server_state(
    dev: UmaDevice,
    id: String,
    model: PathBuf,
    stack: StackConfig,
    npu_probe: NpuCapability,
    kv_dt: KvDType,
    repack_soa: bool,
    lazy: bool,
    loras: Vec<dubu_engine::LoraLoadSpec>,
    moe_spec_expert_budget: Option<usize>,
    server_defaults: ServerDefaults,
    dist_cfg: &DistConfig,
) -> Result<Option<Arc<ServerState>>> {
    if lazy {
        anyhow::ensure!(
            dist_cfg.mode == ParallelMode::None && dist_cfg.world_size == 1,
            "--lazy requires local serving"
        );
        let role = if server_defaults.live_model.as_deref() == Some(id.as_str()) {
            dubu_server::ModelRole::Live
        } else {
            dubu_server::ModelRole::default()
        };
        return Ok(Some(Arc::new(
            ServerState::with_config(
                dev,
                vec![CatalogModel {
                    role,
                    id,
                    path: model,
                    max_context_len: stack.engine.default_context_len,
                    kv_dtype: kv_dt,
                    max_batch: Some(stack.engine.default_max_batch),
                    repack_soa,
                    ssd_offload: stack.ssd.clone(),
                    npu_offload: stack.npu.clone(),
                }],
                stack,
            )
            .with_defaults(server_defaults),
        )));
    }

    let engine = Engine::load_dist(
        dev.clone(),
        &model,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                use_cache: true,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype: kv_dt,
            max_batch: stack.engine.default_max_batch,
            loras,
            npu_offload: stack.npu.clone(),
            reserve_ram_fraction: stack.engine.reserve_ram_fraction,
            moe_spec_expert_budget,
        },
        dist_cfg,
    )?;
    if dist_cfg.mode != ParallelMode::None
        && tokio::task::block_in_place(|| run_if_worker_rank(&engine, dist_cfg))?
    {
        return Ok(None);
    }
    if engine.model.config.arch == dubu_models::ModelArch::MiniMaxM3 {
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
    Ok(Some(Arc::new(
        ServerState::with_loaded_engine_config(dev, id, model, Arc::new(engine), stack, npu_probe)
            .with_defaults(server_defaults),
    )))
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn cmd_serve(
    dev: UmaDevice,
    stack: StackConfig,
    npu_probe: NpuCapability,
    model: Option<PathBuf>,
    catalog: Option<PathBuf>,
    model_id: Option<String>,
    host: String,
    port: u16,
    kv_dt: KvDType,
    repack_soa: bool,
    lazy: bool,
    lora_specs: Vec<dubu_engine::LoraLoadSpec>,
    moe_spec_expert_budget: Option<usize>,
    server_defaults: ServerDefaults,
    dist_cfg: DistConfig,
) -> Result<()> {
    if let Some(catalog) = catalog {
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
            "server catalog requires unique IDs, staged files and context of at least 64"
        );
        let state = if dist_cfg.mode == ParallelMode::None {
            anyhow::ensure!(
                dist_cfg.world_size == 1 && dist_cfg.rank == 0,
                "local serving requires one rank"
            );
            ServerState::with_config(dev, specs, stack).with_defaults(server_defaults)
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
                "distributed appliance serving requires rank 0 of a distributed world_size >= 2 cluster and one model"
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
                        use_cache: true,
                        ssd_offload: spec.ssd_offload.clone(),
                        ..LoadOptions::default()
                    },
                    max_context_len: spec.max_context_len,
                    kv_dtype: spec.kv_dtype,
                    max_batch: spec.max_batch.unwrap_or(stack.engine.default_max_batch),
                    loras: lora_specs.clone(),
                    npu_offload: spec.npu_offload.clone(),
                    reserve_ram_fraction: stack.engine.reserve_ram_fraction,
                    moe_spec_expert_budget,
                },
                &dist_cfg,
            )?;
            ServerState::with_fixed_engine_config(dev, spec, Arc::new(engine), stack, npu_probe)
                .with_defaults(server_defaults)
        };
        return dubu_server::serve(Arc::new(state), &format!("{host}:{port}")).await;
    }

    let model = model.context("provide --model or --catalog")?;
    let id = model_id.unwrap_or_else(|| {
        model
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dubu-model")
            .to_owned()
    });
    let Some(state) = build_local_server_state(
        dev,
        id,
        model,
        stack,
        npu_probe,
        kv_dt,
        repack_soa,
        lazy,
        lora_specs,
        moe_spec_expert_budget,
        server_defaults,
        &dist_cfg,
    )?
    else {
        return Ok(());
    };
    dubu_server::serve(state, &format!("{host}:{port}")).await
}

pub(crate) fn cmd_worker(
    dev: UmaDevice,
    model_path: PathBuf,
    stack: &StackConfig,
    kv_dtype: KvDType,
    repack_soa: bool,
    dist_cfg: DistConfig,
) -> Result<()> {
    let engine = Engine::load_dist(
        dev.clone(),
        &model_path,
        EngineConfig {
            load_options: LoadOptions {
                repack_soa,
                use_cache: true,
                ssd_offload: stack.ssd.clone(),
                ..LoadOptions::default()
            },
            max_context_len: stack.engine.default_context_len,
            kv_dtype,
            max_batch: stack.engine.default_max_batch,
            npu_offload: stack.npu.clone(),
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
