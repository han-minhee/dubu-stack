pub use batcher::{BatcherConfig, BatcherStats, ContinuousBatcher};
use dubu_core::{
    DeviceProfile, NpuMode, NpuOffloadConfig, NpuRuntimeStats, SsdOffloadStats, UmaMemoryBudget,
};
use dubu_dist::{
    CommBackend, DistConfig, HeteroPolicy, NodeCapability, ParallelMode, WorkerCommand,
};
use dubu_gguf::GgufFile;
use dubu_kernels::UmaDevice;
use dubu_kv::{
    KvCompactionPolicy, KvCompactionStats, KvDType, KvOffloadStats, KvRopeShiftSpec,
    KvSsdSpillOptions, PagedKvCache, RecurrentStateSnapshot,
};
use dubu_models::{
    ExecutionScratch, Gemma4DecodeProfile, Hy4FlashDecodeProfile, LayerSpec, LoadOptions,
    MAX_SPEC_VERIFY_K, MiniMaxM3DecodeProfile, ModelArch, Qwen4DecodeProfile, ScopedForwardOptions,
    ScopedForwardOutput, ScopedForwardProfile, TransformerModel,
};
pub use dubu_models::{
    LoraAdapter, LoraDtype, LoraExecMode, LoraRegistry, LoraRuntimeContext, LoraTargetPreset,
};
use dubu_npu::NpuSession;
use dubu_tokenizer::{ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;
use tokio::sync::mpsc;

#[allow(unused_imports)]
use crate::*;

impl Engine {
    pub fn load(dev: UmaDevice, gguf_path: impl AsRef<Path>, cfg: EngineConfig) -> Result<Self> {
        Self::load_with_comm(dev, gguf_path, cfg, None, ParallelMode::None, None)
    }

    pub fn load_dist(
        dev: UmaDevice,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        dist_cfg: &DistConfig,
    ) -> Result<Self> {
        Self::load_dist_scoped(dev, model_path, cfg, dist_cfg, None)
    }

    pub fn load_dist_scoped(
        dev: UmaDevice,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        dist_cfg: &DistConfig,
        max_layers: Option<usize>,
    ) -> Result<Self> {
        let sys_ram = UmaMemoryBudget::detect_system_ram().max(8 << 30);
        let cap_budget = if let Some(frac) = cfg.reserve_ram_fraction {
            UmaMemoryBudget::new(sys_ram, frac)
        } else {
            UmaMemoryBudget::for_system_uma(sys_ram)
        };
        let node_name = dubu_dist::net::local_hostname(&format!("rank-{}", dist_cfg.rank));
        #[cfg(target_os = "linux")]
        let has_usb4_rdma = dist_cfg
            .usb4_socket
            .as_deref()
            .is_some_and(|p| Path::new(p).exists())
            || std::env::var_os("USB4_RDMA_SOCKET").is_some_and(|p| Path::new(&p).exists())
            || std::env::var_os("DUBU_USB4_SOCKET").is_some_and(|p| Path::new(&p).exists());
        #[cfg(not(target_os = "linux"))]
        let has_usb4_rdma = false;
        let usb4_ifaces =
            dubu_dist::net::discover_usb4_interfaces_with_override(dist_cfg.usb4_addr.as_deref());
        let has_usb4_ip = !usb4_ifaces.is_empty();
        let usb4_link_gbps = usb4_ifaces
            .iter()
            .map(|i| i.link_speed_gbps)
            .fold(0.0f64, f64::max);
        let local_cap = NodeCapability {
            node_name,
            device_name: dev.profile.name.clone(),
            backend: dev.profile.backend_name.clone(),
            family: format!("{:?}", dev.profile.family),
            allocatable_bytes: cap_budget.allocatable_bytes(),
            bandwidth_gbs: dev.profile.effective_bandwidth_gbs(),
            compute_tflops: dev.profile.estimated_tflops_fp16,
            has_usb4_rdma,
            os: std::env::consts::OS.to_owned(),
            arch: std::env::consts::ARCH.to_owned(),
            has_usb4_ip,
            usb4_link_gbps,
            usb4_addrs: Vec::new(),
        };
        let comm = dubu_dist::init_comm_with_capability(dist_cfg, Some(local_cap))?;
        Self::load_with_comm_scoped_policy(
            dev,
            model_path,
            cfg,
            comm,
            dist_cfg.mode,
            dist_cfg.layer_split.clone(),
            max_layers,
            dist_cfg.hetero_policy,
        )
    }

    pub fn load_with_comm(
        dev: UmaDevice,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        comm: Option<Arc<dyn CommBackend>>,
        parallel_mode: ParallelMode,
        layer_split: Option<Vec<usize>>,
    ) -> Result<Self> {
        Self::load_with_comm_scoped(dev, model_path, cfg, comm, parallel_mode, layer_split, None)
    }

    pub fn load_with_comm_scoped(
        dev: UmaDevice,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        comm: Option<Arc<dyn CommBackend>>,
        parallel_mode: ParallelMode,
        layer_split: Option<Vec<usize>>,
        max_layers: Option<usize>,
    ) -> Result<Self> {
        Self::load_with_comm_scoped_policy(
            dev,
            model_path,
            cfg,
            comm,
            parallel_mode,
            layer_split,
            max_layers,
            HeteroPolicy::Balanced,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with_comm_scoped_policy(
        dev: UmaDevice,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        comm: Option<Arc<dyn CommBackend>>,
        parallel_mode: ParallelMode,
        layer_split: Option<Vec<usize>>,
        max_layers: Option<usize>,
        hetero_policy: HeteroPolicy,
    ) -> Result<Self> {
        let rank = comm.as_ref().map_or(0, |c| c.rank());
        let sys_ram = UmaMemoryBudget::detect_system_ram().max(8 << 30);
        let mut budget = if let Some(frac) = cfg.reserve_ram_fraction {
            UmaMemoryBudget::new(sys_ram, frac)
        } else {
            UmaMemoryBudget::for_system_uma(sys_ram)
        };
        let plan = dev.compute_plan(sys_ram);
        let mut load_opts = cfg.load_options.clone();
        if load_opts.gpu_weight_budget_bytes.is_none()
            && let Some(gpu_cap) = plan.device_local_heap_cap_bytes
        {
            let kv_scratch_reserve = (gpu_cap / 8).clamp(1536 << 20, 4 << 30);
            load_opts.gpu_weight_budget_bytes = Some(gpu_cap.saturating_sub(kv_scratch_reserve));
        }

        let world_size = comm.as_ref().map_or(1, |c| c.world_size());
        let resolved_path = resolve_model_path(model_path.as_ref(), rank, world_size);
        let is_dist_run = world_size > 1;
        let (tokenizer, mut model) = if dubu_core::DubuShardFile::is_dubu_shard(&resolved_path) {
            let shard = dubu_core::DubuShardFile::open(&resolved_path)?;
            let tok_val = shard.header.metadata_json.get("tokenizer").ok_or_else(|| {
                EngineError::Model(dubu_models::ModelError::Unsupported(
                    "dubu file missing embedded tokenizer metadata".into(),
                ))
            })?;
            let snap: dubu_tokenizer::SerializableTokenizer =
                serde_json::from_value(tok_val.clone()).map_err(|e| {
                    EngineError::Model(dubu_models::ModelError::Unsupported(format!(
                        "invalid dubu tokenizer json: {e}"
                    )))
                })?;
            let tokenizer = Tokenizer::from_serializable(snap);
            let dist_arg = comm.map(|c| (c, parallel_mode, layer_split));
            let model = TransformerModel::from_uma_shard_scoped_with_policy(
                dev.clone(),
                &shard,
                &load_opts,
                dist_arg,
                max_layers,
                hetero_policy,
                cfg.max_context_len.max(64),
            )?;
            (tokenizer, model)
        } else {
            let gguf = GgufFile::open(&resolved_path)?;
            let tokenizer = Tokenizer::from_gguf(&gguf.metadata)?;
            let dist_arg = comm.map(|c| (c, parallel_mode, layer_split));
            let model = TransformerModel::from_gguf_scoped_with_policy(
                dev.clone(),
                &gguf,
                &load_opts,
                dist_arg,
                max_layers,
                hetero_policy,
                cfg.max_context_len.max(64),
            )?;
            (tokenizer, model)
        };
        for spec in &cfg.loras {
            model.load_lora(
                &spec.path,
                spec.name.clone(),
                spec.scale,
                spec.mode,
                spec.dtype,
            )?;
        }
        let npu = Arc::new(NpuSession::init_for_device(
            &dev.profile,
            cfg.npu_offload.clone(),
        ));
        model.set_npu_session(Some(Arc::clone(&npu)));
        let host_weights = model.weights.host_resident_bytes();
        let ssd_offload = model.weights.ssd_offload_bytes();
        let gpu_weights = model.weights.total_gpu_bytes;

        let allow_unsafe_batch = std::env::var_os("DUBU_UNSAFE_MAX_BATCH").is_some();
        let mut eff_batch = if allow_unsafe_batch {
            cfg.max_batch.max(1)
        } else {
            let clamped = cfg.max_batch.clamp(1, plan.max_safe_prefill_batch);
            if clamped < cfg.max_batch {
                tracing::info!(
                    requested_max_batch = cfg.max_batch,
                    platform_safe_max_batch = clamped,
                    family = ?dev.profile.family,
                    backend = %dev.profile.backend_name,
                    "automatically capping max_batch to platform-safe prefill bound"
                );
            }
            clamped
        };
        let mut ctx_len = cfg
            .max_context_len
            .min(model.config.max_context_len)
            .max(64);
        let mut active_kv_dtype = cfg.kv_dtype;
        let mut kv_cfg = model.config.kv_cache_config_dist(
            &dev.profile,
            ctx_len,
            active_kv_dtype,
            model.dist.as_ref(),
        )?;
        let mut scratch = ExecutionScratch::new(&dev, &model.config, eff_batch);
        let allocatable_cap = budget.allocatable_bytes();
        let effective_gpu_cap = plan
            .device_local_heap_cap_bytes
            .map_or(allocatable_cap, |cap| allocatable_cap.min(cap));

        let fits_caps = |kv_bytes: u64, scratch_bytes: u64| {
            gpu_weights + kv_bytes + scratch_bytes <= effective_gpu_cap
                && gpu_weights + host_weights + kv_bytes + scratch_bytes <= allocatable_cap
        };

        if (!fits_caps(kv_cfg.total_bytes(), scratch.byte_len())
            || budget
                .admit_with_offload(
                    gpu_weights,
                    host_weights,
                    ssd_offload,
                    kv_cfg.total_bytes(),
                    scratch.byte_len(),
                )
                .is_err())
            && plan.auto_kv_fallback
        {
            let kv_ladder: &[KvDType] =
                if !matches!(model.config.arch, ModelArch::Gemma4 | ModelArch::MiniMaxM3) {
                    &[KvDType::F16, KvDType::Q8]
                } else {
                    &[
                        KvDType::F16,
                        KvDType::Q8,
                        KvDType::Q4,
                        KvDType::K4V3,
                        KvDType::K4V2,
                    ]
                };
            let kv_rank = |dt: KvDType| match dt {
                KvDType::F16 => 0u8,
                KvDType::Q8 => 1,
                KvDType::Q4 => 2,
                KvDType::K4V3 => 3,
                KvDType::K4V2 => 4,
            };
            let cur_rank = kv_rank(active_kv_dtype);
            for &cand_dt in kv_ladder {
                if kv_rank(cand_dt) <= cur_rank {
                    continue;
                }
                if let Ok(cand_kv) = model.config.kv_cache_config_dist(
                    &dev.profile,
                    ctx_len,
                    cand_dt,
                    model.dist.as_ref(),
                ) && fits_caps(cand_kv.total_bytes(), scratch.byte_len())
                {
                    tracing::warn!(
                        requested_kv = ?active_kv_dtype,
                        selected_kv = ?cand_dt,
                        ctx = ctx_len,
                        effective_gpu_cap_gib = effective_gpu_cap as f64 / (1024.0 * 1024.0 * 1024.0),
                        "automatically stepping KV dtype down to fit platform GPU/UMA heap limit"
                    );
                    active_kv_dtype = cand_dt;
                    kv_cfg = cand_kv;
                    break;
                }
            }
        }

        if active_kv_dtype.uses_fwht()
            && !matches!(model.config.arch, ModelArch::Gemma4 | ModelArch::MiniMaxM3)
        {
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                format!(
                    "KvDType::{:?} is not implemented for {:?}; use --kv-dtype q8 or f16",
                    active_kv_dtype, model.config.arch
                ),
            )));
        }

        if !fits_caps(kv_cfg.total_bytes(), scratch.byte_len())
            || budget
                .admit_with_offload(
                    gpu_weights,
                    host_weights,
                    ssd_offload,
                    kv_cfg.total_bytes(),
                    scratch.byte_len(),
                )
                .is_err()
        {
            if eff_batch > 32 {
                eff_batch = (eff_batch / 2).max(32);
                scratch = ExecutionScratch::new(&dev, &model.config, eff_batch);
            }
            let fixed = gpu_weights + host_weights + scratch.byte_len();
            if fixed < effective_gpu_cap && ctx_len > 256 {
                let mut lo = 64usize;
                let mut hi = ctx_len;
                let mut best = None;
                while lo <= hi {
                    let mid = (lo + hi) / 2;
                    let cand = model.config.kv_cache_config_dist(
                        &dev.profile,
                        mid,
                        active_kv_dtype,
                        model.dist.as_ref(),
                    )?;
                    if fixed + cand.total_bytes() <= effective_gpu_cap {
                        best = Some((mid, cand));
                        lo = mid + 1;
                    } else {
                        hi = mid.saturating_sub(1);
                        if mid == 0 {
                            break;
                        }
                    }
                }
                if let Some((fitted_ctx, fitted_kv)) = best {
                    tracing::warn!(
                        requested_ctx = ctx_len,
                        fitted_ctx,
                        kv_dtype = ?active_kv_dtype,
                        allocatable_gib =
                            effective_gpu_cap as f64 / (1024.0 * 1024.0 * 1024.0),
                        "clamping context length to fit single-device UMA/heap memory budget"
                    );
                    ctx_len = fitted_ctx;
                    kv_cfg = fitted_kv;
                }
            }
            let _ = ctx_len;
            budget.admit_with_offload(
                gpu_weights,
                host_weights,
                ssd_offload,
                kv_cfg.total_bytes(),
                scratch.byte_len(),
            )?;
        }

        let kv = if let Some(dir) = &cfg.load_options.ssd_offload.kv_spill_dir
            && cfg.load_options.ssd_offload.kv_spill_max_bytes > 0
        {
            PagedKvCache::with_ssd_spill_options(
                &dev,
                kv_cfg,
                dir,
                KvSsdSpillOptions::from_offload_config(&cfg.load_options.ssd_offload),
            )?
        } else {
            PagedKvCache::new(&dev, kv_cfg)?
        };
        if let Some(d) = &model.dist {
            d.comm.barrier()?;
            if d.rank() == 0 {
                let caps = d.comm.peer_capabilities();
                let links = d.comm.peer_links();
                let links_summary: Vec<String> = links
                    .iter()
                    .map(|l| {
                        format!(
                            "peer{}:{}({}->{}x{})",
                            l.peer_rank,
                            l.kind.as_str(),
                            l.local_addr,
                            l.remote_addr,
                            l.stripes
                        )
                    })
                    .collect();
                let nodes_summary: Vec<String> = caps
                    .iter()
                    .map(|c| {
                        let os_tag = if c.os.is_empty() { "?" } else { c.os.as_str() };
                        let arch_tag = if c.arch.is_empty() {
                            "?"
                        } else {
                            c.arch.as_str()
                        };
                        format!(
                            "{}[{os_tag}/{arch_tag}]:{}({:.0}GB/s,{:.1}GiB)",
                            c.node_name,
                            c.backend,
                            c.bandwidth_gbs,
                            c.allocatable_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                        )
                    })
                    .collect();
                if let Some(plan) = &d.hetero_plan {
                    tracing::info!(
                        mode = ?d.mode,
                        transport = d.comm.transport_name(),
                        world_size = d.world_size(),
                        nodes = ?nodes_summary,
                        links = ?links_summary,
                        layer_split = ?plan.counts,
                        bottleneck_rank = plan.bottleneck_rank,
                        est_cluster_tok_s = format!("{:.1}", plan.est_cluster_tok_s),
                        "heterogeneous cluster pipeline plan active"
                    );
                } else {
                    tracing::info!(
                        mode = ?d.mode,
                        transport = d.comm.transport_name(),
                        world_size = d.world_size(),
                        nodes = ?nodes_summary,
                        links = ?links_summary,
                        "distributed cluster active"
                    );
                }
            }
        }

        let mut npu_draft_source: Option<Mutex<Box<dyn dubu_npu::DraftTokenSource>>> = None;
        if (!is_dist_run || rank == 0)
            && cfg.npu_offload.mode != NpuMode::Off
            && cfg.npu_offload.mode.allows_draft()
            && let Some(draft_url) = &cfg.npu_offload.draft_url
        {
            let draft_model_name = cfg
                .npu_offload
                .draft_model
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("default");
            let enc_tok = tokenizer.clone();
            let dec_tok = tokenizer.clone();
            let codec: dubu_npu::TokenCodec = (
                Box::new(move |ids: &[u32]| Ok(enc_tok.decode(ids, false))),
                Box::new(move |text: &str| Ok(dec_tok.encode(text, false))),
            );
            match dubu_npu::HttpNpuDraftSource::new(
                draft_url,
                draft_model_name,
                std::time::Duration::from_millis(500),
                codec,
            ) {
                Ok(http_src) => {
                    let src: Box<dyn dubu_npu::DraftTokenSource> = if cfg.npu_offload.async_draft {
                        Box::new(dubu_npu::AsyncSpeculativeDrafter::spawn(Box::new(http_src)))
                    } else {
                        Box::new(http_src)
                    };
                    npu_draft_source = Some(Mutex::new(src));
                }
                Err(e) => {
                    npu.record_fallback(format!("NPU HTTP draft source init failed: {e}"));
                }
            }
        }

        let mut draft_engine = None;
        if !is_dist_run
            && cfg.npu_offload.mode != NpuMode::Off
            && cfg.npu_offload.mode.allows_draft()
            && let Some(draft_path) = &cfg.npu_offload.draft_model
        {
            let draft_npu_cfg = if npu.has_gemm_executor() {
                NpuOffloadConfig {
                    mode: NpuMode::Eco,
                    preferred_vendor: cfg.npu_offload.preferred_vendor,
                    cache_dir: cfg.npu_offload.cache_dir.clone(),
                    max_cache_bytes: cfg.npu_offload.max_cache_bytes,
                    max_npu_ram_bytes: cfg.npu_offload.max_npu_ram_bytes,
                    ..NpuOffloadConfig::default()
                }
            } else {
                NpuOffloadConfig {
                    mode: NpuMode::Off,
                    ..NpuOffloadConfig::default()
                }
            };
            let draft_cfg = EngineConfig {
                load_options: LoadOptions {
                    repack_soa: cfg.load_options.repack_soa,
                    use_cache: cfg.load_options.use_cache,
                    ssd_offload: cfg.load_options.ssd_offload.clone(),
                    ..LoadOptions::default()
                },
                max_context_len: ctx_len,
                kv_dtype: cfg.kv_dtype,
                max_batch: cfg.npu_offload.effective_draft_max_batch(),
                npu_offload: draft_npu_cfg,
                reserve_ram_fraction: cfg.reserve_ram_fraction,
                loras: Vec::new(),
                moe_spec_expert_budget: cfg.moe_spec_expert_budget,
            };
            match Engine::load(dev.clone(), draft_path, draft_cfg) {
                Ok(draft) => {
                    let draft_w = draft.model.weights.total_gpu_bytes
                        + draft.model.weights.host_resident_bytes();
                    let draft_s = draft.kv_cache_bytes() + draft.scratch_bytes();
                    if let Err(e) = budget.admit_with_npu(
                        gpu_weights,
                        host_weights,
                        ssd_offload,
                        draft_w,
                        draft_s,
                        kv.config.total_bytes(),
                        scratch.byte_len(),
                    ) {
                        npu.record_fallback(format!("draft model skipped (UMA budget): {e}"));
                    } else {
                        draft_engine = Some(Arc::new(draft));
                    }
                }
                Err(e) => {
                    npu.record_fallback(format!("draft model load failed: {e}"));
                }
            }
        }
        Ok(Self {
            dev,
            model,
            tokenizer,
            budget,
            npu,
            draft_engine,
            npu_draft_source,
            context_len: ctx_len,
            kv_block_size: kv.config.block_size,
            chat_blocks: Arc::new(tokio::sync::Semaphore::new(kv.config.max_blocks)),
            kv: Mutex::new(kv),
            scratch: Mutex::new(scratch),
            qwen4_prefix_cache: Mutex::new(VecDeque::new()),
            dynamic_lora: RwLock::new(LoraRegistry::new()),
            moe_spec_expert_budget: cfg.moe_spec_expert_budget,
        })
    }

    pub(crate) fn resolve_lora(&self, requested: Option<&str>) -> Result<ResolvedLora<'_>> {
        let dyn_guard = self
            .dynamic_lora
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(name) = requested {
            if name.is_empty() || name.eq_ignore_ascii_case("base") {
                return Ok(ResolvedLora::None);
            }
            if let Some(ad) = dyn_guard.get(name) {
                if ad.exec_mode.is_merged() {
                    return Ok(ResolvedLora::None);
                }
                return Ok(ResolvedLora::Dyn(dyn_guard, name.to_owned()));
            }
            if let Some(ad) = self.model.lora.get(name) {
                if ad.exec_mode.is_merged() {
                    return Ok(ResolvedLora::None);
                }
                return Ok(ResolvedLora::Model(ad));
            }
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                format!("unknown LoRA adapter '{name}'"),
            )));
        }
        if let Some(def_name) = dyn_guard.active_default.clone()
            && let Some(ad) = dyn_guard.get(&def_name)
        {
            if ad.exec_mode.is_merged() {
                return Ok(ResolvedLora::None);
            }
            return Ok(ResolvedLora::Dyn(dyn_guard, def_name));
        }
        if let Some(def_name) = self.model.lora.active_default.as_deref()
            && let Some(ad) = self.model.lora.get(def_name)
            && !ad.exec_mode.is_merged()
        {
            return Ok(ResolvedLora::Model(ad));
        }
        Ok(ResolvedLora::None)
    }

    /// Load a runtime (unmerged) LoRA adapter dynamically into a live shared [`Engine`].
    pub fn load_lora_runtime(
        &self,
        path: &Path,
        name: Option<String>,
        scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        if mode.is_merged() {
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                "merged LoRA modes (merged-q8 / merged-bf16) cannot be dynamically loaded onto a shared Engine; pass --lora at load time or use an unmerged mode".into(),
            )));
        }
        let adapter = LoraAdapter::load(&self.dev, path, name, scale, mode, dtype)?;
        let out_name = adapter.name.clone();
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        reg.insert(&self.dev, adapter)?;
        Ok(out_name)
    }

    /// Unload a dynamically loaded runtime LoRA adapter.
    pub fn unload_lora_runtime(&self, name: &str) -> Result<bool> {
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(reg.remove(&self.dev, name)?.is_some())
    }

    /// Set or clear the default dynamically loaded runtime LoRA adapter.
    pub fn set_default_lora_runtime(&self, name: Option<String>) -> Result<()> {
        let mut reg = self
            .dynamic_lora
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(ref n) = name
            && reg.get(n).is_none()
            && self.model.lora.get(n).is_none()
        {
            return Err(EngineError::Model(dubu_models::ModelError::Unsupported(
                format!("unknown LoRA adapter '{n}'"),
            )));
        }
        reg.active_default = name;
        Ok(())
    }

    /// List all LoRA adapters loaded at startup (`model.lora`) and dynamically (`dynamic_lora`).
    pub fn list_loras(&self) -> Vec<LoraAdapterInfo> {
        let dyn_guard = self
            .dynamic_lora
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let push_adapter = |out: &mut Vec<LoraAdapterInfo>, ad: &LoraAdapter, is_def: bool| {
            out.push(LoraAdapterInfo {
                name: ad.name.clone(),
                source: ad.source.display().to_string(),
                mode: ad.exec_mode.as_str().to_owned(),
                dtype: format!("{:?}", ad.dtype).to_ascii_lowercase(),
                scale: ad.user_scale,
                n_targets: ad.pairs.len(),
                total_bytes: ad.total_bytes(),
                is_merged: ad.exec_mode.is_merged(),
                is_default: is_def,
            });
        };
        let mut out = Vec::new();
        for ad in self.model.lora.adapters.values() {
            let is_def = self.model.lora.active_default.as_deref() == Some(ad.name.as_str())
                && dyn_guard.active_default.is_none();
            push_adapter(&mut out, ad, is_def);
        }
        for ad in dyn_guard.adapters.values() {
            let is_def = dyn_guard.active_default.as_deref() == Some(ad.name.as_str());
            push_adapter(&mut out, ad, is_def);
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub fn load_lora_mut(
        &mut self,
        path: &Path,
        name: Option<String>,
        scale: f32,
        mode: LoraExecMode,
        dtype: Option<LoraDtype>,
    ) -> Result<String> {
        Ok(self.model.load_lora(path, name, scale, mode, dtype)?)
    }

    pub fn set_active_lora_mut(
        &mut self,
        name: Option<String>,
        mode: Option<LoraExecMode>,
    ) -> Result<()> {
        Ok(self.model.set_active_lora(name, mode)?)
    }

    pub(crate) fn ensure_coordinator_rank(&self) -> Result<()> {
        if let Some(d) = &self.model.dist
            && d.rank() > 0
        {
            return Err(EngineError::Dist(dubu_dist::DistError::InvalidArg(
                "distributed worker ranks (rank > 0) must run run_worker_loop()".into(),
            )));
        }
        Ok(())
    }

    pub fn set_npu_session(&mut self, npu: Arc<NpuSession>) {
        self.model.set_npu_session(Some(Arc::clone(&npu)));
        self.npu = npu;
    }

    pub(crate) fn broadcast_cmd(&self, cmd: &WorkerCommand) -> Result<()> {
        self.ensure_coordinator_rank()?;
        if let Some(d) = &self.model.dist
            && d.rank() == 0
        {
            d.comm.broadcast_cmd_vec(0, cmd.encode())?;
        }
        Ok(())
    }

    /// Lockstep worker loop for `rank > 0` nodes receiving `WorkerCommand`s from rank 0.
    pub fn run_worker_loop(&self) -> Result<()> {
        let Some(d) = self.model.dist.as_ref() else {
            return Err(EngineError::Dist(dubu_dist::DistError::InvalidArg(
                "run_worker_loop requires distributed Engine".into(),
            )));
        };
        let comm = d.comm.clone();
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let mut batch_seqs: Vec<dubu_kv::SequenceKv> = Vec::new();

        loop {
            let raw = comm.broadcast_cmd_vec(0, Vec::new())?;
            match WorkerCommand::decode(&raw)? {
                WorkerCommand::Forward {
                    tokens,
                    start_pos,
                    need_logits,
                    need_argmax,
                } => {
                    self.model.forward_tokens_gpu(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                        need_logits || need_argmax,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    } else if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::ForwardVerify {
                    tokens,
                    start_pos,
                    k_return: _,
                    need_logits,
                } => {
                    let _ = self.model.forward_verify_last_k(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                    )?;
                    if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::ForwardDraft {
                    tokens,
                    start_pos,
                    need_logits,
                    need_argmax,
                } => {
                    self.model.forward_draft_token_gpu(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        start_pos,
                        &mut scratch,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    } else if need_logits {
                        let _ = self.model.read_logits(&scratch)?;
                    }
                }
                WorkerCommand::RollbackKv { target_len } => {
                    kv.rollback(&mut seq, target_len);
                }
                WorkerCommand::MatchPrefix { hashes } => {
                    let _ = kv.prepare_for_prefix_hashes(&self.dev, &mut seq, &hashes)?;
                }
                WorkerCommand::CommitPrefix { tokens } => {
                    kv.commit_prefix_blocks(&mut seq, &tokens);
                }
                WorkerCommand::CopyMtpHidden { tok_idx } => {
                    self.model.copy_qwen4_hc_stream_to_mtp(&scratch, tok_idx);
                }
                WorkerCommand::ForwardMtp {
                    prev_token,
                    mtp_pos,
                } => {
                    let _ = self.model.forward_mtp_token_gpu(
                        prev_token,
                        &mut kv,
                        &mut seq,
                        mtp_pos,
                        &mut scratch,
                    )?;
                }
                WorkerCommand::ForwardScoped {
                    tokens,
                    layer_indices,
                    run_embed,
                    run_lm_head,
                } => {
                    let worker_opts = ScopedForwardOptions {
                        layer_indices,
                        run_embed,
                        run_lm_head,
                        sync_profile: false,
                        capture_layer_hidden: false,
                    };
                    let _ = self.model.forward_scoped(
                        &tokens,
                        &mut kv,
                        &mut seq,
                        0,
                        &mut scratch,
                        &worker_opts,
                    )?;
                }
                WorkerCommand::ProfileDecode { token, start_pos } => match self.model.config.arch {
                    ModelArch::MiniMaxM3 => {
                        let _ = self.model.profile_minimax_m3_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Qwen4 => {
                        let _ = self.model.profile_qwen4_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Hy4Flash => {
                        let _ = self.model.profile_hy4_flash_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    _ => {
                        let _ = self.model.profile_gemma4_decode(
                            token,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                },
                WorkerCommand::ProfilePrefill { tokens, start_pos } => match self.model.config.arch
                {
                    ModelArch::MiniMaxM3 => {
                        let _ = self.model.profile_minimax_m3_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Qwen4 => {
                        let _ = self.model.profile_qwen4_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    ModelArch::Hy4Flash => {
                        let _ = self.model.profile_hy4_flash_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                    _ => {
                        let _ = self.model.profile_gemma4_batch(
                            &tokens,
                            &mut kv,
                            &mut seq,
                            start_pos,
                            &mut scratch,
                        )?;
                    }
                },
                WorkerCommand::ResetKv => {
                    kv.free_sequence(&mut seq);
                    seq = kv.new_sequence(&self.dev);
                }
                WorkerCommand::CompactKv {
                    sink_tokens,
                    recent_tokens,
                    budget_tokens,
                    policy,
                } => {
                    let pol = if policy == 0 {
                        KvCompactionPolicy::SinkSliding {
                            sink_tokens,
                            recent_tokens,
                        }
                    } else {
                        KvCompactionPolicy::AttentionMatching {
                            sink_tokens,
                            recent_tokens,
                            budget_tokens,
                        }
                    };
                    let _ = kv.compact_sequence(
                        &self.dev,
                        &mut seq,
                        pol,
                        self.kv_rope_shift_spec(),
                        None,
                    )?;
                }
                WorkerCommand::BatchInit { n_slots } => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                    batch_seqs = (0..n_slots).map(|_| kv.new_sequence(&self.dev)).collect();
                }
                WorkerCommand::BatchPrefillSlot {
                    slot,
                    tokens,
                    start_pos,
                    is_last,
                    need_argmax,
                } => {
                    let batch_len = batch_seqs.len();
                    let s = batch_seqs.get_mut(slot).ok_or_else(|| {
                        EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(format!(
                            "BatchPrefillSlot slot {slot} out of range (len={batch_len})"
                        )))
                    })?;
                    kv.ensure_capacity(&self.dev, s, start_pos + tokens.len())?;
                    self.model.forward_tokens_gpu(
                        &tokens,
                        &mut kv,
                        s,
                        start_pos,
                        &mut scratch,
                        is_last,
                    )?;
                    if need_argmax {
                        let _ = self.model.argmax_next_token(&scratch)?;
                    }
                }
                WorkerCommand::BatchDecodeStep {
                    active_slots,
                    tokens,
                } => {
                    let mut active_seqs = collect_slot_seqs_mut(&mut batch_seqs, &active_slots)?;
                    let _ = self.model.forward_decode_batch_gpu(
                        &tokens,
                        &mut kv,
                        &mut active_seqs,
                        &mut scratch,
                    )?;
                }
                WorkerCommand::BatchDecodePpMicro {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                } => {
                    let is_last = d.rank() + 1 == d.world_size();
                    {
                        let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                        self.model.forward_decode_batch_logits_gpu_with_lora(
                            &micro0_tokens,
                            &mut kv,
                            &mut s0,
                            &mut scratch,
                            None,
                        )?;
                    }
                    let next0 = if is_last && !micro0_tokens.is_empty() {
                        self.model
                            .argmax_batch_logits_local(&scratch, micro0_tokens.len())?
                    } else {
                        Vec::new()
                    };
                    if !micro1_tokens.is_empty() {
                        let mut s1 = collect_slot_seqs_mut(&mut batch_seqs, &micro1_slots)?;
                        self.model.forward_decode_batch_logits_gpu_with_lora(
                            &micro1_tokens,
                            &mut kv,
                            &mut s1,
                            &mut scratch,
                            None,
                        )?;
                    }
                    let next1 = if is_last && !micro1_tokens.is_empty() {
                        self.model
                            .argmax_batch_logits_local(&scratch, micro1_tokens.len())?
                    } else {
                        Vec::new()
                    };
                    let total_b = micro0_tokens.len() + micro1_tokens.len();
                    let mut combined = vec![0u32; total_b];
                    if is_last {
                        combined[..micro0_tokens.len()].copy_from_slice(&next0);
                        combined[micro0_tokens.len()..].copy_from_slice(&next1);
                    }
                    broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut combined)?;
                }
                WorkerCommand::BatchFree => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                }
                WorkerCommand::BatchPrefillPpPipeline {
                    prompts,
                    need_argmax,
                } => {
                    let is_last_rank = d.rank() + 1 == d.world_size();
                    let prefill_chunk = cluster_min_batch(&*d.comm, scratch.max_batch)?;
                    let mut first_toks = vec![0u32; prompts.len()];
                    for (s_idx, toks) in prompts.iter().enumerate() {
                        let batch_len = batch_seqs.len();
                        let s = batch_seqs.get_mut(s_idx).ok_or_else(|| {
                            EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(format!(
                                "BatchPrefillPpPipeline slot {s_idx} out of range (len={batch_len})"
                            )))
                        })?;
                        kv.ensure_capacity(&self.dev, s, toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + prefill_chunk).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                s,
                                pos,
                                &mut scratch,
                                is_last,
                            )?;
                            pos = chunk_end;
                        }
                        if is_last_rank && need_argmax {
                            first_toks[s_idx] =
                                self.model.argmax_batch_logits_local(&scratch, 1)?[0];
                        }
                    }
                    if need_argmax && !first_toks.is_empty() {
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut first_toks)?;
                    }
                }
                WorkerCommand::BatchDecodePpStream {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                    max_steps,
                } => {
                    let mut cur0 = micro0_tokens;
                    let mut cur1 = micro1_tokens;
                    for step in 0..max_steps {
                        {
                            let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                &cur0,
                                &mut kv,
                                &mut s0,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next0 = self.model.argmax_batch_logits_local(&scratch, cur0.len())?;
                        send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK0, &next0)?;
                        let stop0 = next0.iter().any(|&t| self.tokenizer.is_stop_token(t));
                        cur0 = next0;

                        {
                            let mut s1 = collect_slot_seqs_mut(&mut batch_seqs, &micro1_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                &cur1,
                                &mut kv,
                                &mut s1,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next1 = self.model.argmax_batch_logits_local(&scratch, cur1.len())?;
                        send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK1, &next1)?;
                        let stop1 = next1.iter().any(|&t| self.tokenizer.is_stop_token(t));
                        cur1 = next1;

                        if stop0 {
                            break;
                        }
                        if stop1 && step + 1 < max_steps {
                            {
                                let mut s0 = collect_slot_seqs_mut(&mut batch_seqs, &micro0_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    &cur0,
                                    &mut kv,
                                    &mut s0,
                                    &mut scratch,
                                    None,
                                )?;
                            }
                            let next0 =
                                self.model.argmax_batch_logits_local(&scratch, cur0.len())?;
                            send_u32_slice(&*d.comm, 0, PP_TAG_STREAM_TOK0, &next0)?;
                            break;
                        }
                    }
                }
                WorkerCommand::Shutdown => {
                    for mut s in batch_seqs.drain(..) {
                        kv.free_sequence(&mut s);
                    }
                    kv.free_sequence(&mut seq);
                    break;
                }
            }
        }
        Ok(())
    }

    pub fn shutdown_workers(&self) -> Result<()> {
        self.broadcast_cmd(&WorkerCommand::Shutdown)
    }
}
