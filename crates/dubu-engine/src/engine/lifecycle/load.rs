use dubu_core::core::{DubuConfig, MemoryBudget, NpuMode, NpuOffloadConfig};
use dubu_core::gguf::GgufFile;
use dubu_dist::dist::{CommBackend, DistConfig, HeteroPolicy, NodeCapability, ParallelMode};
use dubu_kernels::kernels::Device;
use dubu_kv::kv::{KvDType, PagedKvCache};
use dubu_models::models::{ExecutionScratch, LoadOptions, ModelArch, TransformerModel};
use dubu_npu::npu::NpuSession;
use dubu_tokenizer::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use crate::engine::*;

/// Fluent builder for constructing an [`Engine`] from a [`DubuConfig`] and optional overrides.
pub struct EngineBuilder {
    dev: Device,
    model_path: PathBuf,
    cfg: EngineConfig,
    dist_cfg: DistConfig,
    max_layers: Option<usize>,
}

impl EngineBuilder {
    pub fn new(dev: Device, model_path: impl Into<PathBuf>) -> Self {
        Self {
            dev,
            model_path: model_path.into(),
            cfg: EngineConfig::default(),
            dist_cfg: DistConfig::default(),
            max_layers: None,
        }
    }

    #[allow(clippy::wrong_self_convention)]
    pub fn from_dubu_config(mut self, config: &DubuConfig) -> Self {
        self.cfg.max_context_len = config.engine.ctx;
        self.cfg.max_batch = config.engine.max_batch;
        self.cfg.load_options.repack_soa = config.engine.repack_soa;
        self.cfg.load_options.ssd_offload = config.ssd.clone();
        self.cfg.npu_offload = config.npu.clone();
        self.cfg.reserve_ram_fraction = config.engine.reserve_ram_fraction;
        self.cfg.moe_spec_expert_budget = config.engine.speculative.expert_budget;
        self.cfg.kv_dtype = parse_kv_dtype_or_auto(&config.engine.kv_dtype);
        self.cfg.kv_dtype_explicit = !config.engine.kv_dtype.eq_ignore_ascii_case("auto");
        self.cfg.recipe = config.engine.recipe.clone();
        self.cfg.custom_recipes = config.recipes.clone();
        self
    }

    pub fn recipe(mut self, recipe: impl Into<String>) -> Self {
        self.cfg.recipe = recipe.into();
        self
    }

    pub fn kv_dtype(mut self, kv_dtype: KvDType) -> Self {
        self.cfg.kv_dtype = kv_dtype;
        self.cfg.kv_dtype_explicit = true;
        self
    }

    pub fn max_context_len(mut self, ctx: usize) -> Self {
        self.cfg.max_context_len = ctx;
        self
    }

    pub fn max_batch(mut self, max_batch: usize) -> Self {
        self.cfg.max_batch = max_batch;
        self
    }

    pub fn repack_soa(mut self, repack: bool) -> Self {
        self.cfg.load_options.repack_soa = repack;
        self
    }

    pub fn loras(mut self, loras: Vec<LoraLoadSpec>) -> Self {
        self.cfg.loras = loras;
        self
    }

    pub fn moe_spec_expert_budget(mut self, budget: Option<usize>) -> Self {
        self.cfg.moe_spec_expert_budget = budget;
        self
    }

    pub fn dist(mut self, dist_cfg: DistConfig) -> Self {
        self.dist_cfg = dist_cfg;
        self
    }

    pub fn max_layers(mut self, max_layers: Option<usize>) -> Self {
        self.max_layers = max_layers;
        self
    }

    pub fn load(self) -> Result<Engine> {
        Engine::load_dist_scoped(
            self.dev,
            self.model_path,
            self.cfg,
            &self.dist_cfg,
            self.max_layers,
        )
    }
}

fn parse_kv_dtype_or_auto(s: &str) -> KvDType {
    match s.trim().to_ascii_lowercase().as_str() {
        "f16" => KvDType::F16,
        "q4" => KvDType::Q4,
        "k4v3" => KvDType::K4V3,
        "k4v2" => KvDType::K4V2,
        _ => KvDType::Q8,
    }
}

const COMPACT_RESIDENT_DRAFT_MAX_BYTES: u64 = 64 * 1024 * 1024;

fn extract_matrix_f16_bits(
    dev: &Device,
    mat: &dubu_models::models::WeightMatrix,
    rows: usize,
    cols: usize,
) -> Option<Vec<u16>> {
    use dubu_models::models::WeightMatrix;
    use dubu_models::models::scratch::HostMatrixLayout;
    match mat {
        WeightMatrix::F16Packed {
            buf,
            rows: r,
            cols: c,
        } if *r == rows && *c == cols && cols.is_multiple_of(2) => {
            let words = dev.read_u32(buf).ok()?;
            if words.len() != rows * (cols / 2) {
                return None;
            }
            let mut out = Vec::with_capacity(rows * cols);
            for w in words {
                out.push((w & 0xffff) as u16);
                out.push((w >> 16) as u16);
            }
            Some(out)
        }
        WeightMatrix::F32 {
            buf,
            rows: r,
            cols: c,
        } if *r == rows && *c == cols => {
            let vals = dev.read_f32(buf).ok()?;
            if vals.len() != rows * cols {
                return None;
            }
            Some(
                vals.into_iter()
                    .map(|v| half::f16::from_f32(v).to_bits())
                    .collect(),
            )
        }
        WeightMatrix::HostSpilled(h) if h.rows == rows && h.cols == cols && h.planes.len() == 1 => {
            let bytes = &h.planes[0];
            match h.layout {
                HostMatrixLayout::F16Packed if bytes.len() == rows * cols * 2 => Some(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                ),
                HostMatrixLayout::F32 if bytes.len() == rows * cols * 4 => Some(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| {
                            half::f16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .to_bits()
                        })
                        .collect(),
                ),
                _ => None,
            }
        }
        _ => None,
    }
}

fn try_init_resident_npu_drafter(
    dev: &Device,
    model: &TransformerModel,
    npu: &Arc<NpuSession>,
) -> Option<Box<dyn dubu_npu::npu::DraftTokenSource>> {
    if !npu.supports_f16_gemm() {
        tracing::debug!("resident NPU drafter skipped: NPU backend does not support f16 GEMM");
        return None;
    }
    let env_val = std::env::var("DUBU_NPU_RESIDENT_DRAFT").ok();
    let env_norm = env_val.as_deref().map(|s| s.trim().to_ascii_lowercase());
    if matches!(env_norm.as_deref(), Some("0" | "off" | "false")) {
        tracing::debug!("resident NPU drafter skipped: disabled by DUBU_NPU_RESIDENT_DRAFT");
        return None;
    }
    let explicit_opt_in = matches!(env_norm.as_deref(), Some("1" | "true" | "on"));

    let vocab = model.config.vocab_size;
    let hidden = model.config.hidden_size;
    if vocab == 0 || hidden == 0 {
        return None;
    }
    let Some(weights_bytes) = vocab
        .checked_mul(hidden)
        .and_then(|n| n.checked_mul(4))
        .map(|n| n as u64)
    else {
        tracing::debug!(
            vocab,
            hidden,
            "resident NPU drafter skipped: weight size overflow"
        );
        return None;
    };
    if let Some(limit) = npu.config.max_npu_ram_bytes
        && weights_bytes > limit
    {
        tracing::debug!(
            weights_bytes,
            max_npu_ram_bytes = limit,
            "resident NPU drafter skipped: exceeds max_npu_ram_bytes"
        );
        return None;
    }
    if !explicit_opt_in
        && !(matches!(npu.config.mode, NpuMode::Draft)
            && weights_bytes <= COMPACT_RESIDENT_DRAFT_MAX_BYTES)
    {
        tracing::debug!(
            mode = ?npu.config.mode,
            weights_bytes,
            compact_limit = COMPACT_RESIDENT_DRAFT_MAX_BYTES,
            "resident NPU drafter skipped: set DUBU_NPU_RESIDENT_DRAFT=1 or use compact model in draft mode"
        );
        return None;
    }

    let Some(embed_nk) = extract_matrix_f16_bits(dev, &model.weights.token_embd, vocab, hidden)
    else {
        tracing::debug!(
            "resident NPU drafter skipped: token_embd is not directly extractable as f16/f32"
        );
        return None;
    };
    let head_nk = match model.weights.output.as_ref() {
        Some(head) => match extract_matrix_f16_bits(dev, head, vocab, hidden) {
            Some(v) => v,
            None => {
                tracing::debug!(
                    "resident NPU drafter skipped: lm_head is not directly extractable as f16/f32"
                );
                return None;
            }
        },
        None => embed_nk.clone(),
    };

    let mut head_kn = vec![0u16; hidden * vocab];
    for r in 0..vocab {
        let row_off = r * hidden;
        for c in 0..hidden {
            head_kn[c * vocab + r] = head_nk[row_off + c];
        }
    }

    match dubu_npu::npu::ResidentInt4NpuDrafter::new(
        Arc::clone(npu),
        embed_nk,
        head_kn,
        hidden,
        vocab,
    ) {
        Ok(drafter) => {
            tracing::info!(
                vocab,
                hidden,
                weights_bytes,
                async_draft = npu.config.async_draft,
                "resident NPU speculative drafter activated"
            );
            let src: Box<dyn dubu_npu::npu::DraftTokenSource> = if npu.config.async_draft {
                Box::new(dubu_npu::npu::AsyncSpeculativeDrafter::spawn(Box::new(
                    drafter,
                )))
            } else {
                Box::new(drafter)
            };
            Some(src)
        }
        Err(e) => {
            npu.record_fallback(format!("resident NPU drafter init failed: {e}"));
            None
        }
    }
}

fn estimate_active_params(cfg: &dubu_models::models::ModelConfig) -> f64 {
    let h = cfg.hidden_size.max(1) as f64;
    let l = cfg.n_layers.max(1) as f64;
    let ffn_active = if cfg.n_experts > 0 && cfg.n_experts_used > 0 {
        (cfg.n_experts_used as f64) * 3.0 * h * (cfg.intermediate_size.max(1) as f64)
    } else {
        3.0 * h * (cfg.intermediate_size.max(1) as f64)
    };
    let attn = 4.0 * h * h;
    let embed = 2.0 * (cfg.vocab_size.max(1) as f64) * h;
    (l * (attn + ffn_active) + embed).max(1.0)
}

impl Engine {
    pub fn builder(dev: Device, model_path: impl Into<PathBuf>) -> EngineBuilder {
        EngineBuilder::new(dev, model_path)
    }

    pub fn load(dev: Device, gguf_path: impl AsRef<Path>, cfg: EngineConfig) -> Result<Self> {
        Self::load_with_comm(dev, gguf_path, cfg, None, ParallelMode::None, None)
    }

    pub fn load_dist(
        dev: Device,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        dist_cfg: &DistConfig,
    ) -> Result<Self> {
        Self::load_dist_scoped(dev, model_path, cfg, dist_cfg, None)
    }

    pub fn load_dist_scoped(
        dev: Device,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        dist_cfg: &DistConfig,
        max_layers: Option<usize>,
    ) -> Result<Self> {
        let sys_ram = MemoryBudget::detect_system_ram().max(8 << 30);
        let cap_budget = if let Some(frac) = cfg.reserve_ram_fraction {
            MemoryBudget::new(sys_ram, frac)
        } else {
            MemoryBudget::for_system(sys_ram)
        };
        let node_name = dubu_dist::dist::net::local_hostname(&format!("rank-{}", dist_cfg.rank));
        #[cfg(target_os = "linux")]
        let has_usb4_rdma = dist_cfg
            .usb4_socket
            .as_deref()
            .is_some_and(|p| Path::new(p).exists())
            || std::env::var_os("USB4_RDMA_SOCKET").is_some_and(|p| Path::new(&p).exists())
            || std::env::var_os("DUBU_USB4_SOCKET").is_some_and(|p| Path::new(&p).exists());
        #[cfg(not(target_os = "linux"))]
        let has_usb4_rdma = false;
        let usb4_ifaces = dubu_dist::dist::net::discover_usb4_interfaces_with_override(
            dist_cfg.usb4_addr.as_deref(),
        );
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
        let comm = dubu_dist::dist::init_comm_with_capability(dist_cfg, Some(local_cap))?;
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
        dev: Device,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        comm: Option<Arc<dyn CommBackend>>,
        parallel_mode: ParallelMode,
        layer_split: Option<Vec<usize>>,
    ) -> Result<Self> {
        Self::load_with_comm_scoped(dev, model_path, cfg, comm, parallel_mode, layer_split, None)
    }

    pub fn load_with_comm_scoped(
        dev: Device,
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
        dev: Device,
        model_path: impl AsRef<Path>,
        cfg: EngineConfig,
        comm: Option<Arc<dyn CommBackend>>,
        parallel_mode: ParallelMode,
        layer_split: Option<Vec<usize>>,
        max_layers: Option<usize>,
        hetero_policy: HeteroPolicy,
    ) -> Result<Self> {
        let rank = comm.as_ref().map_or(0, |c| c.rank());
        let mem_topo = dubu_core::core::MemoryTopology::detect_with_override(
            cfg.memory_tiers.channels.as_deref(),
        );
        let sys_ram = mem_topo.total_reported_bytes.max(8 << 30);
        let mut budget = if let Some(frac) = cfg.reserve_ram_fraction {
            let mut b = MemoryBudget::new(sys_ram, frac);
            b.fast_interleaved_bytes = mem_topo.fast_interleaved_bytes;
            b.is_asymmetrical = mem_topo.is_asymmetrical;
            b
        } else {
            MemoryBudget::for_topology(&mem_topo)
        };
        let plan = dev.compute_plan(sys_ram);
        let mut load_opts = cfg.load_options.clone();
        load_opts.memory_policy = cfg.memory_tiers.effective_policy(&mem_topo);
        if load_opts.memory_channels.is_none() {
            load_opts.memory_channels = cfg.memory_tiers.channels.clone();
        }
        if load_opts.gpu_weight_budget_bytes.is_none() {
            let configured_cap = cfg.memory_tiers.effective_gpu_heap_cap_bytes();
            let raw_cap = configured_cap.or(plan.device_local_heap_cap_bytes);
            if let Some(gpu_cap) = raw_cap {
                let kv_scratch_reserve = (gpu_cap / 8).clamp(1536 << 20, 4 << 30);
                load_opts.gpu_weight_budget_bytes =
                    Some(gpu_cap.saturating_sub(kv_scratch_reserve));
            }
        }

        let world_size = comm.as_ref().map_or(1, |c| c.world_size());
        let resolved_path = resolve_model_path(model_path.as_ref(), rank, world_size);
        let is_dist_run = world_size > 1;
        let (tokenizer, mut model) = if dubu_core::core::ShardFile::is_shard_file(&resolved_path) {
            let shard = dubu_core::core::ShardFile::open(&resolved_path)?;
            let tok_val = shard.header.metadata_json.get("tokenizer").ok_or_else(|| {
                EngineError::Model(dubu_models::models::ModelError::Unsupported(
                    "dubu file missing embedded tokenizer metadata".into(),
                ))
            })?;
            let snap: dubu_tokenizer::tokenizer::SerializableTokenizer =
                serde_json::from_value(tok_val.clone()).map_err(|e| {
                    EngineError::Model(dubu_models::models::ModelError::Unsupported(format!(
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
        dev.memory_cleanup();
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
        npu.maybe_warmup_calibration(&dev);
        model.set_npu_session(Some(Arc::clone(&npu)));
        let execution_recipe = dubu_core::core::ExecutionRecipe::resolve_for_host(
            &cfg.recipe,
            &dev.profile,
            sys_ram,
            &format!("{:?}", model.config.arch),
            model.config.n_experts > 0,
            &cfg.custom_recipes,
        )?;
        dev.set_execution_recipe(execution_recipe.clone());
        tracing::info!(
            recipe = %execution_recipe.name,
            source = execution_recipe.source.as_str(),
            rq_wmma = execution_recipe.rq_wmma.as_str(),
            hiprtc_gemv = execution_recipe.hiprtc_gemv.as_str(),
            gpu_graph = execution_recipe.gpu_graph,
            max_batch_override = ?execution_recipe.max_batch_override,
            sync_every_n_layers = ?execution_recipe.sync_every_n_layers,
            "execution recipe active"
        );
        let host_weights = model.weights.host_resident_bytes();
        let ssd_offload = model.weights.ssd_offload_bytes();
        let gpu_weights = model.weights.total_gpu_bytes;

        let allow_unsafe_batch = std::env::var_os("DUBU_UNSAFE_MAX_BATCH").is_some();
        let total_weight_bytes = gpu_weights
            .saturating_add(host_weights)
            .saturating_add(ssd_offload);
        let model_safe_max_batch = plan.prefill_batch_cap(total_weight_bytes);
        let requested_batch = match execution_recipe.max_batch_override {
            Some(ov)
                if cfg.max_batch > ov
                    || matches!(
                        execution_recipe.source,
                        dubu_core::core::ExecutionRecipeSource::Explicit
                            | dubu_core::core::ExecutionRecipeSource::Custom
                    ) =>
            {
                ov
            }
            _ => cfg.max_batch,
        };
        let mut eff_batch =
            plan.resolve_prefill_batch(requested_batch, total_weight_bytes, allow_unsafe_batch);
        if eff_batch < requested_batch.max(1) {
            tracing::info!(
                requested_max_batch = requested_batch,
                effective_max_batch = eff_batch,
                platform_safe_max_batch = plan.max_safe_prefill_batch,
                model_safe_max_batch,
                total_weight_bytes,
                family = ?dev.profile.family,
                backend = %dev.profile.backend_name,
                "automatically capping max_batch to model/platform-safe prefill bound"
            );
        }
        let mut ctx_len = cfg
            .max_context_len
            .min(model.config.max_context_len)
            .max(64);
        let mut active_kv_dtype = if !cfg.kv_dtype_explicit
            && let Some(ref hint) = execution_recipe.kv_dtype_hint
            && let Ok(parsed) = KvDType::parse(hint)
        {
            if parsed.uses_fwht()
                && !matches!(model.config.arch, ModelArch::Gemma4 | ModelArch::MiniMaxM3)
            {
                KvDType::Q8
            } else {
                parsed
            }
        } else {
            cfg.kv_dtype
        };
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
            return Err(EngineError::Model(
                dubu_models::models::ModelError::Unsupported(format!(
                    "KvDType::{:?} is not implemented for {:?}; use --kv-dtype q8 or f16",
                    active_kv_dtype, model.config.arch
                )),
            ));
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

        let spill_tiers = cfg
            .memory_tiers
            .resolved_spill_tiers(&cfg.load_options.ssd_offload);
        let persist_dir = std::env::var_os("DUBU_KV_PERSIST_DIR")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let persist_min_hits = std::env::var("DUBU_KV_PERSIST_MIN_HITS")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(2);
        let persist_tbw_bytes = std::env::var("DUBU_KV_DAILY_TBW_GB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&gb| gb > 0)
            .map(|gb| gb.saturating_mul(1024 * 1024 * 1024));
        let mut kv = if let Some(dir) = persist_dir {
            let fingerprint = dubu_kv::kv::compute_model_fingerprint(
                &resolved_path,
                &format!("{:?}", model.config.arch),
                model.config.n_layers,
                model.config.hidden_size,
                model.config.vocab_size,
            );
            let max_bytes = cfg
                .load_options
                .ssd_offload
                .kv_spill_max_bytes
                .max(1u64 << 30);
            let opts = dubu_kv::kv::KvSsdSpillOptions {
                max_bytes,
                io_threads: cfg.load_options.ssd_offload.effective_io_threads(),
                use_direct_io: cfg.load_options.ssd_offload.use_direct_io,
                max_inflight_writes: 16,
                daily_tbw_budget_bytes: persist_tbw_bytes,
                decode_kv_prefetch_enabled: false,
                persist: Some(dubu_kv::kv::KvPersistOptions {
                    dir: dir.clone(),
                    model_fingerprint: fingerprint,
                    min_hits_to_persist: persist_min_hits,
                }),
            };
            PagedKvCache::with_ssd_spill_options(&dev, kv_cfg, &dir, opts)?
        } else if !spill_tiers.is_empty() {
            PagedKvCache::with_spill_tiers(&dev, kv_cfg, &spill_tiers, None)?
        } else {
            PagedKvCache::new(&dev, kv_cfg)?
        };
        let active_params = estimate_active_params(&model.config);
        let eff_flops = (dev.profile.estimated_tflops_fp16.max(0.5)) * 1.0e12;
        kv.set_prefix_cost_model(active_params, eff_flops, 7.0e9);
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

        let mut npu_draft_source: Option<Mutex<Box<dyn dubu_npu::npu::DraftTokenSource>>> = None;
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
            let codec: dubu_npu::npu::TokenCodec = (
                Box::new(move |ids: &[u32]| Ok(enc_tok.decode(ids, false))),
                Box::new(move |text: &str| Ok(dec_tok.encode(text, false))),
            );
            match dubu_npu::npu::HttpNpuDraftSource::new(
                draft_url,
                draft_model_name,
                std::time::Duration::from_millis(500),
                codec,
            ) {
                Ok(http_src) => {
                    let src: Box<dyn dubu_npu::npu::DraftTokenSource> =
                        if cfg.npu_offload.async_draft {
                            Box::new(dubu_npu::npu::AsyncSpeculativeDrafter::spawn(Box::new(
                                http_src,
                            )))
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
        if npu_draft_source.is_none()
            && (!is_dist_run || rank == 0)
            && cfg.npu_offload.draft_url.is_none()
            && cfg.npu_offload.draft_model.is_none()
            && cfg.npu_offload.mode != NpuMode::Off
            && cfg.npu_offload.mode.allows_draft()
            && let Some(src) = try_init_resident_npu_drafter(&dev, &model, &npu)
        {
            npu_draft_source = Some(Mutex::new(src));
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
                    ssd_offload: cfg.load_options.ssd_offload.clone(),
                    ..LoadOptions::default()
                },
                max_context_len: ctx_len,
                kv_dtype: cfg.kv_dtype,
                max_batch: cfg.npu_offload.effective_draft_max_batch(),
                npu_offload: draft_npu_cfg,
                memory_tiers: cfg.memory_tiers.clone(),
                reserve_ram_fraction: cfg.reserve_ram_fraction,
                loras: Vec::new(),
                moe_spec_expert_budget: cfg.moe_spec_expert_budget,
                ..EngineConfig::default()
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
        let topology = runtime::RuntimeTopologyState::build(
            &dev,
            &model,
            kv.config.total_bytes(),
            scratch.byte_len(),
            eff_batch,
            cfg.memory_tiers
                .effective_gpu_heap_cap_bytes()
                .or(plan.device_local_heap_cap_bytes),
            &cfg.memory_tiers,
            &cfg.load_options.ssd_offload,
        )?;
        npu.attach_budget_ledger(Arc::clone(&topology.ledger), topology.gpu_domain);
        if npu.config.mode != NpuMode::Off
            && npu.supports_f16_gemm()
            && std::env::var_os("DUBU_NPU_PREWARM").is_none_or(|v| v != "0")
        {
            let force_prewarm = std::env::var_os("DUBU_NPU_PREWARM").is_some_and(|v| v == "1");
            let budget_ms = npu.config.prewarm_budget_ms;
            if force_prewarm || budget_ms > 0 {
                let t_pw = std::time::Instant::now();
                let refs = collect_npu_prewarm_weights(&model);
                let total = refs.len();
                let max_duration = if force_prewarm {
                    None
                } else {
                    Some(std::time::Duration::from_millis(budget_ms))
                };
                let warmed = dubu_models::models::npu_bridge::prewarm_layer_weights_bounded_timed(
                    &dev,
                    &npu,
                    &refs,
                    max_duration,
                );
                tracing::info!(
                    warmed,
                    total,
                    budget_ms,
                    force_prewarm,
                    used_bytes = npu.weight_cache_used_bytes(),
                    elapsed_ms = t_pw.elapsed().as_millis() as u64,
                    "bounded synchronous NPU FP16 weight pre-warm complete"
                );
            } else {
                tracing::debug!(
                    mode = ?npu.config.mode,
                    "skipping background NPU weight pre-warm (WeightMatrix is not Clone and Device::read_* mutates global hal_progress/staging_pool); set DUBU_NPU_PREWARM=1 or npu.prewarm_budget_ms > 0 for bounded sync pre-warm"
                );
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
            has_recurrent_layers: kv.config.layer_specs.iter().any(|s| s.is_recurrent),
            chat_blocks: Arc::new(tokio::sync::Semaphore::new(kv.config.max_blocks)),
            kv: Mutex::new(kv),
            scratch: Mutex::new(scratch),
            qwen4_prefix_cache: Mutex::new(VecDeque::new()),
            dynamic_lora: RwLock::new(LoraRegistry::new()),
            moe_spec_expert_budget: cfg.moe_spec_expert_budget,
            execution_recipe,
            topology,
        })
    }
}

#[cfg(any(
    feature = "model-deepseek41",
    feature = "model-inkling2",
    feature = "model-minimax-m3"
))]
fn push_frontier_ffn_prewarm<'a>(
    refs: &mut Vec<&'a dubu_models::models::WeightMatrix>,
    ffn: &'a dubu_models::models::arch::FrontierFfnWeights,
) {
    match ffn {
        dubu_models::models::arch::FrontierFfnWeights::Dense { gate, up, down } => {
            refs.push(gate);
            refs.push(up);
            refs.push(down);
        }
        dubu_models::models::arch::FrontierFfnWeights::Moe {
            shared_gate,
            shared_up,
            shared_down,
            ..
        }
        | dubu_models::models::arch::FrontierFfnWeights::PackedMoe {
            shared_gate,
            shared_up,
            shared_down,
            ..
        } => {
            if let Some(m) = shared_gate {
                refs.push(m);
            }
            if let Some(m) = shared_up {
                refs.push(m);
            }
            if let Some(m) = shared_down {
                refs.push(m);
            }
        }
        dubu_models::models::arch::FrontierFfnWeights::InklingPacked { .. } => {}
    }
}

fn collect_npu_prewarm_weights(
    model: &TransformerModel,
) -> Vec<&dubu_models::models::WeightMatrix> {
    let mut refs: Vec<&dubu_models::models::WeightMatrix> = Vec::new();
    for layer in &model.weights.layers {
        refs.push(&layer.q_proj);
        refs.push(&layer.k_proj);
        refs.push(&layer.v_proj);
        refs.push(&layer.o_proj);
        if let dubu_models::models::FfnWeights::Dense { gate, up, down } = &layer.ffn {
            refs.push(gate);
            refs.push(up);
            refs.push(down);
        }
    }
    match &model.weights.variant {
        dubu_models::models::ModelWeightsVariant::Standard => {}
        #[cfg(feature = "model-gemma4")]
        dubu_models::models::ModelWeightsVariant::Gemma4(g) => {
            for layer in &g.layers {
                if let Some(m) = &layer.wqkv {
                    refs.push(m);
                }
                if let Some(m) = &layer.wq {
                    refs.push(m);
                }
                if let Some(m) = &layer.wk {
                    refs.push(m);
                }
                if let Some(m) = &layer.wv {
                    refs.push(m);
                }
                refs.push(&layer.wo);
                if let Some((gate, up, down)) = &layer.ffn_dense_mlp {
                    refs.push(gate);
                    refs.push(up);
                    refs.push(down);
                }
            }
        }
        #[cfg(feature = "model-qwen4")]
        dubu_models::models::ModelWeightsVariant::Qwen4(q) => {
            for layer in &q.layers {
                match &layer.attn {
                    dubu_models::models::arch::qwen4::Qwen4AttnWeights::Qsa {
                        wq,
                        wk,
                        wv,
                        wo,
                        ..
                    } => {
                        refs.push(wq);
                        refs.push(wk);
                        refs.push(wv);
                        refs.push(wo);
                    }
                    dubu_models::models::arch::qwen4::Qwen4AttnWeights::Linear {
                        qkv_gate,
                        wqkv,
                        wqkv_gate,
                        ssm_out,
                        ..
                    } => {
                        if let Some(m) = qkv_gate {
                            refs.push(m);
                        }
                        if let Some(m) = wqkv {
                            refs.push(m);
                        }
                        if let Some(m) = wqkv_gate {
                            refs.push(m);
                        }
                        refs.push(ssm_out);
                    }
                }
                if let Some(sh) = &layer.ffn.shared {
                    refs.push(&sh.gate);
                    refs.push(&sh.up);
                    refs.push(&sh.down);
                }
            }
        }
        #[cfg(feature = "model-deepseek41")]
        dubu_models::models::ModelWeightsVariant::DeepSeekV41(ds) => {
            for layer in &ds.layers {
                refs.push(&layer.wq_a);
                refs.push(&layer.wq_b);
                refs.push(&layer.wkv);
                for m in &layer.wo_a {
                    refs.push(m);
                }
                refs.push(&layer.wo_b);
                push_frontier_ffn_prewarm(&mut refs, &layer.ffn);
            }
        }
        #[cfg(feature = "model-ernie55")]
        dubu_models::models::ModelWeightsVariant::Ernie55(er) => {
            for layer in &er.layers {
                refs.push(&layer.wq_a);
                refs.push(&layer.wq_b);
                refs.push(&layer.wqkv_gate);
                match &layer.attn {
                    dubu_models::models::arch::ernie55::Ernie55AttnWeights::Hca {
                        wkv,
                        wo_a,
                        wo_b,
                        ..
                    } => {
                        refs.push(wkv);
                        for m in wo_a {
                            refs.push(m);
                        }
                        refs.push(wo_b);
                    }
                    dubu_models::models::arch::ernie55::Ernie55AttnWeights::Mla {
                        wkv_a_mqa,
                        wo,
                        ..
                    } => {
                        refs.push(wkv_a_mqa);
                        refs.push(wo);
                    }
                }
                match &layer.ffn {
                    dubu_models::models::arch::ernie55::Ernie55FfnWeights::Dense {
                        gate,
                        up,
                        down,
                    } => {
                        refs.push(gate);
                        refs.push(up);
                        refs.push(down);
                    }
                    dubu_models::models::arch::ernie55::Ernie55FfnWeights::LatentMoe {
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                        ..
                    } => {
                        refs.push(shexp_gate);
                        refs.push(shexp_up);
                        refs.push(shexp_down);
                    }
                }
            }
        }
        #[cfg(feature = "model-hy4-flash")]
        dubu_models::models::ModelWeightsVariant::Hy4Flash(hy) => {
            for layer in &hy.layers {
                refs.push(&layer.mla.wq_a);
                refs.push(&layer.mla.wq_b);
                refs.push(&layer.mla.wkv_a_mqa);
                refs.push(&layer.mla.wo);
                match &layer.ffn {
                    dubu_models::models::arch::hy4_flash::Hy4FlashFfnWeights::Dense {
                        gate,
                        up,
                        down,
                    } => {
                        refs.push(gate);
                        refs.push(up);
                        refs.push(down);
                    }
                    dubu_models::models::arch::hy4_flash::Hy4FlashFfnWeights::LatentMoe {
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                        ..
                    } => {
                        refs.push(shexp_gate);
                        refs.push(shexp_up);
                        refs.push(shexp_down);
                    }
                }
            }
        }
        #[cfg(feature = "model-inkling2")]
        dubu_models::models::ModelWeightsVariant::Inkling2(ink) => {
            for layer in &ink.layers {
                refs.push(&layer.wq);
                refs.push(&layer.wk);
                refs.push(&layer.wv);
                refs.push(&layer.wo);
                if let dubu_models::models::arch::inkling2::Inkling2FfnWeights::Frontier(f) =
                    &layer.ffn
                {
                    push_frontier_ffn_prewarm(&mut refs, f);
                }
            }
        }
        #[cfg(feature = "model-ling3")]
        dubu_models::models::ModelWeightsVariant::Ling3(lg) => {
            for layer in &lg.layers {
                match &layer.attn {
                    dubu_models::models::arch::ling3::Ling3AttnWeights::Kda(k) => {
                        refs.push(&k.wq);
                        refs.push(&k.wk);
                        refs.push(&k.wv);
                        refs.push(&k.wo);
                    }
                    dubu_models::models::arch::ling3::Ling3AttnWeights::Csa(c) => {
                        refs.push(&c.wq_a);
                        refs.push(&c.wq_b);
                        refs.push(&c.wkv_a_mqa);
                        refs.push(&c.wo);
                    }
                }
                match &layer.ffn {
                    dubu_models::models::arch::ling3::Ling3FfnWeights::Dense { gate, up, down } => {
                        refs.push(gate);
                        refs.push(up);
                        refs.push(down);
                    }
                    dubu_models::models::arch::ling3::Ling3FfnWeights::Moe {
                        shexp_gate,
                        shexp_up,
                        shexp_down,
                        ..
                    } => {
                        if let Some(m) = shexp_gate {
                            refs.push(m);
                        }
                        if let Some(m) = shexp_up {
                            refs.push(m);
                        }
                        if let Some(m) = shexp_down {
                            refs.push(m);
                        }
                    }
                }
            }
        }
        #[cfg(feature = "model-minimax-m3")]
        dubu_models::models::ModelWeightsVariant::MiniMaxM3(mm) => {
            for layer in &mm.layers {
                refs.push(&layer.wq);
                refs.push(&layer.wk);
                refs.push(&layer.wv);
                refs.push(&layer.wo);
                match &layer.ffn {
                    dubu_models::models::arch::minimax_m3::MiniMaxM3FfnWeights::Dense {
                        gate,
                        up,
                        down,
                    } => {
                        refs.push(gate);
                        refs.push(up);
                        refs.push(down);
                    }
                    dubu_models::models::arch::minimax_m3::MiniMaxM3FfnWeights::PackedMoe {
                        shared_gate,
                        shared_up,
                        shared_down,
                        ..
                    } => {
                        if let Some(m) = shared_gate {
                            refs.push(m);
                        }
                        if let Some(m) = shared_up {
                            refs.push(m);
                        }
                        if let Some(m) = shared_down {
                            refs.push(m);
                        }
                    }
                    dubu_models::models::arch::minimax_m3::MiniMaxM3FfnWeights::Legacy(f) => {
                        push_frontier_ffn_prewarm(&mut refs, f);
                    }
                }
            }
        }
        #[cfg(feature = "model-muse-glimmer")]
        dubu_models::models::ModelWeightsVariant::MuseGlimmer(mg) => {
            for layer in &mg.layers {
                refs.push(&layer.wq);
                refs.push(&layer.wk);
                refs.push(&layer.wv);
                refs.push(&layer.wgate);
                refs.push(&layer.wo);
                refs.push(&layer.ffn_gate);
                refs.push(&layer.ffn_up);
                refs.push(&layer.ffn_down);
            }
        }
        #[cfg(feature = "model-nemochonk")]
        dubu_models::models::ModelWeightsVariant::NemoChonk(nc) => {
            for layer in &nc.layers {
                match &layer.attn {
                    dubu_models::models::arch::nemochonk::NemoChonkAttnWeights::Gdp {
                        wq,
                        wk,
                        wv,
                        wg,
                        wo,
                        ..
                    } => {
                        refs.push(wq);
                        refs.push(wk);
                        refs.push(wv);
                        refs.push(wg);
                        refs.push(wo);
                    }
                    dubu_models::models::arch::nemochonk::NemoChonkAttnWeights::Mqa {
                        wq,
                        wk,
                        wv,
                        wo,
                        ..
                    } => {
                        refs.push(wq);
                        refs.push(wk);
                        refs.push(wv);
                        refs.push(wo);
                    }
                }
                if let Some(ffn) = &layer.ffn {
                    match ffn {
                        dubu_models::models::arch::nemochonk::NemoChonkFfnWeights::Dense {
                            up,
                            down,
                        } => {
                            refs.push(up);
                            refs.push(down);
                        }
                        dubu_models::models::arch::nemochonk::NemoChonkFfnWeights::LatentMoe {
                            latent_down,
                            latent_up,
                            shexp_up,
                            shexp_down,
                            ..
                        } => {
                            refs.push(latent_down);
                            refs.push(latent_up);
                            refs.push(shexp_up);
                            refs.push(shexp_down);
                        }
                    }
                }
            }
        }
        #[allow(unreachable_patterns)]
        _ => {}
    }
    refs
}
