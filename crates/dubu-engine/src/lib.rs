use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard};
use std::time::Instant;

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
use thiserror::Error;
use tokio::sync::mpsc;

mod batcher;
pub use batcher::{BatcherConfig, BatcherStats, ContinuousBatcher};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] dubu_core::CoreError),
    #[error("distributed error: {0}")]
    Dist(#[from] dubu_dist::DistError),
    #[error("GGUF error: {0}")]
    Gguf(#[from] dubu_gguf::GgufError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] dubu_tokenizer::TokenizerError),
    #[error("model error: {0}")]
    Model(#[from] dubu_models::ModelError),
    #[error("KV error: {0}")]
    Kv(#[from] dubu_kv::KvError),
    #[error("kernel error: {0}")]
    Kernel(#[from] dubu_kernels::KernelError),
    #[error("NPU error: {0}")]
    Npu(#[from] dubu_npu::NpuError),
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCompactionMode {
    #[default]
    Off,
    SinkSliding,
    AttentionMatching,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct KvCompactionParams {
    pub mode: KvCompactionMode,
    pub sink_tokens: usize,
    pub recent_tokens: usize,
    pub target_tokens: usize,
    pub trigger_tokens: usize,
}

impl Default for KvCompactionParams {
    fn default() -> Self {
        Self {
            mode: KvCompactionMode::Off,
            sink_tokens: 64,
            recent_tokens: 256,
            target_tokens: 0,
            trigger_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    pub speculative_ngram: bool,
    pub speculative_mtp: bool,
    pub speculative_self_draft: bool,
    pub speculative_draft_k: usize,
    #[serde(default)]
    pub lora_adapter: Option<String>,
    #[serde(default)]
    pub kv_compaction: KvCompactionParams,
    /// Optional MoE-Spec active-expert union cap per layer during speculative verification.
    #[serde(default)]
    pub moe_spec_expert_budget: Option<usize>,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            seed: 42,
            stop_tokens: Vec::new(),
            speculative_ngram: false,
            speculative_mtp: false,
            speculative_self_draft: false,
            speculative_draft_k: 0,
            lora_adapter: None,
            kv_compaction: KvCompactionParams::default(),
            moe_spec_expert_budget: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub prefix_reused_tokens: usize,
    pub generated_tokens: usize,
    pub ttft_ms: f64,
    #[serde(default)]
    pub tpot_ms: f64,
    #[serde(default)]
    pub itl_ms: Vec<f64>,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub effective_bandwidth_gbs: f64,
    pub peak_bandwidth_pct: f64,
    pub kernel_launches: u64,
    pub draft_accepted_tokens: usize,
    pub draft_proposed_tokens: usize,
    pub comm_ms: f64,
    pub rdma_tx_bytes: u64,
    pub rdma_rx_bytes: u64,
    pub allreduce_calls: u64,
    #[serde(default)]
    pub kv_compactions: usize,
    #[serde(default)]
    pub kv_tokens_evicted: usize,
    #[serde(default)]
    pub npu: Option<NpuRuntimeStats>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchGenerationStats {
    pub slots: usize,
    pub total_prompt_tokens: usize,
    pub total_decode_tokens: usize,
    pub prefill_tok_s: f64,
    pub aggregate_decode_tok_s: f64,
    pub per_slot_decode_tok_s: f64,
    pub effective_bandwidth_gbs: f64,
}

#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub token_id: u32,
    pub text: String,
    pub finished: bool,
}

#[derive(Debug, Clone)]
pub struct LoraLoadSpec {
    pub path: PathBuf,
    pub name: Option<String>,
    pub scale: f32,
    pub mode: LoraExecMode,
    pub dtype: Option<LoraDtype>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraAdapterInfo {
    pub name: String,
    pub source: String,
    pub mode: String,
    pub dtype: String,
    pub scale: f32,
    pub n_targets: usize,
    pub total_bytes: usize,
    pub is_merged: bool,
    pub is_default: bool,
}

pub struct EngineConfig {
    pub load_options: LoadOptions,
    pub max_context_len: usize,
    pub kv_dtype: KvDType,
    pub max_batch: usize,
    pub loras: Vec<LoraLoadSpec>,
    pub npu_offload: NpuOffloadConfig,
    pub reserve_ram_fraction: Option<f64>,
    pub moe_spec_expert_budget: Option<usize>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            load_options: LoadOptions::default(),
            max_context_len: 4096,
            kv_dtype: KvDType::Q8_0,
            max_batch: 128,
            loras: Vec::new(),
            npu_offload: NpuOffloadConfig::default(),
            reserve_ram_fraction: None,
            moe_spec_expert_budget: None,
        }
    }
}

fn resolve_model_path(path: &Path, rank: usize) -> std::path::PathBuf {
    if path.is_dir() {
        let cand = path.join(format!("rank{rank}.dubu-shard"));
        if cand.is_file() {
            return cand;
        }
        let rank0 = path.join("rank0.dubu-shard");
        if rank0.is_file() {
            return rank0;
        }
    } else if rank > 0
        && let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && fname == "rank0.dubu-shard"
    {
        let sibling = path.with_file_name(format!("rank{rank}.dubu-shard"));
        if sibling.is_file() {
            return sibling;
        }
    }
    path.to_path_buf()
}

struct Qwen4PrefixSnapshot {
    prefix_hashes: Vec<u64>,
    prefix_tokens: usize,
    pinned: bool,
    conv_states: Vec<(usize, Vec<f32>)>,
    ssm_states: Vec<(usize, Vec<f32>)>,
    indexer_k_raw: Vec<(usize, Vec<f32>)>,
    indexer_k_pool: Vec<(usize, Vec<f32>)>,
    indexer_k_pooled_blocks: Vec<(usize, usize)>,
}

enum ResolvedLora<'a> {
    None,
    Dyn(RwLockReadGuard<'a, LoraRegistry>, String),
    Model(&'a LoraAdapter),
}

impl<'a> ResolvedLora<'a> {
    fn context(&self) -> Option<LoraRuntimeContext<'_>> {
        match self {
            Self::None => None,
            Self::Dyn(reg, name) => reg.get(name).map(LoraRuntimeContext::Single),
            Self::Model(ad) => Some(LoraRuntimeContext::Single(ad)),
        }
    }
}

/// Thread-safe UMA inference engine owning the loaded model, paged KV cache,
/// pre-allocated scratch buffers, and tokenizer.
fn collect_slot_seqs_mut<'a>(
    seqs: &'a mut [dubu_kv::SequenceKv],
    slots: &[usize],
) -> Result<Vec<&'a mut dubu_kv::SequenceKv>> {
    let mut out = Vec::with_capacity(slots.len());
    let mut rem = seqs;
    let mut offset = 0usize;
    for &slot in slots {
        if slot < offset || slot - offset >= rem.len() {
            return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                format!(
                    "batch slot {slot} out of bounds or unsorted (offset={offset}, rem={})",
                    rem.len()
                ),
            )));
        }
        let rel = slot - offset;
        let (_, tail) = rem.split_at_mut(rel);
        let (first, rest) = tail.split_first_mut().ok_or_else(|| {
            EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(format!(
                "missing batch slot {slot}"
            )))
        })?;
        out.push(first);
        offset = slot + 1;
        rem = rest;
    }
    Ok(out)
}

fn broadcast_u32_slice(comm: &dyn CommBackend, root: usize, vals: &mut [u32]) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    if comm.rank() == root {
        for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
            *dst = v.to_le_bytes();
        }
    }
    comm.broadcast_bytes(root, &mut raw)?;
    for (&src, dst) in raw.as_chunks::<4>().0.iter().zip(vals.iter_mut()) {
        *dst = u32::from_le_bytes(src);
    }
    Ok(())
}

fn cluster_min_batch(comm: &dyn CommBackend, local_max_batch: usize) -> Result<usize> {
    let mut all = vec![0.0f32; comm.world_size()];
    comm.all_gather_f32(&[local_max_batch as f32], &mut all)?;
    Ok(all
        .into_iter()
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .min()
        .unwrap_or(local_max_batch)
        .max(1))
}

fn send_u32_slice(comm: &dyn CommBackend, dst: usize, tag: u64, vals: &[u32]) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    for (out, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
        *out = v.to_le_bytes();
    }
    comm.send_bytes(dst, tag, &raw)?;
    Ok(())
}

fn recv_u32_slice(comm: &dyn CommBackend, src: usize, tag: u64, vals: &mut [u32]) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    comm.recv_bytes(src, tag, &mut raw)?;
    for (&chunk, out) in raw.as_chunks::<4>().0.iter().zip(vals.iter_mut()) {
        *out = u32::from_le_bytes(chunk);
    }
    Ok(())
}

const PP_TAG_STREAM_TOK0: u64 = 0x5050_5330;
const PP_TAG_STREAM_TOK1: u64 = 0x5050_5331;

pub struct Engine {
    pub dev: UmaDevice,
    pub model: TransformerModel,
    pub tokenizer: Tokenizer,
    pub budget: UmaMemoryBudget,
    pub npu: Arc<NpuSession>,
    draft_engine: Option<Arc<Engine>>,
    npu_draft_source: Option<Mutex<Box<dyn dubu_npu::DraftTokenSource>>>,
    kv: Mutex<PagedKvCache>,
    context_len: usize,
    kv_block_size: usize,
    chat_blocks: Arc<tokio::sync::Semaphore>,
    scratch: Mutex<ExecutionScratch>,
    qwen4_prefix_cache: Mutex<VecDeque<Qwen4PrefixSnapshot>>,
    dynamic_lora: RwLock<LoraRegistry>,
    moe_spec_expert_budget: Option<usize>,
}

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

        let resolved_path = resolve_model_path(model_path.as_ref(), rank);
        let is_dist_run = comm.as_ref().is_some_and(|c| c.world_size() > 1);
        let (tokenizer, mut model) = if dubu_core::DubuShardFile::is_dubu_shard(&resolved_path) {
            let shard = dubu_core::DubuShardFile::open(&resolved_path)?;
            let tok_val = shard.header.metadata_json.get("tokenizer").ok_or_else(|| {
                EngineError::Model(dubu_models::ModelError::Unsupported(
                    "dubu-shard missing embedded tokenizer metadata".into(),
                ))
            })?;
            let snap: dubu_tokenizer::SerializableTokenizer =
                serde_json::from_value(tok_val.clone()).map_err(|e| {
                    EngineError::Model(dubu_models::ModelError::Unsupported(format!(
                        "invalid dubu-shard tokenizer json: {e}"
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
                    &[KvDType::F16, KvDType::Q8_0]
                } else {
                    &[
                        KvDType::F16,
                        KvDType::Q8_0,
                        KvDType::Q4H,
                        KvDType::K4V3H,
                        KvDType::K4V2H,
                    ]
                };
            let kv_rank = |dt: KvDType| match dt {
                KvDType::F16 => 0u8,
                KvDType::Q8_0 => 1,
                KvDType::Q4H => 2,
                KvDType::K4V3H => 3,
                KvDType::K4V2H => 4,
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
                    "KvDType::{:?} is not implemented for {:?}; use --kv-dtype q8_0 or f16",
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

    fn resolve_lora(&self, requested: Option<&str>) -> Result<ResolvedLora<'_>> {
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

    fn ensure_coordinator_rank(&self) -> Result<()> {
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

    fn broadcast_cmd(&self, cmd: &WorkerCommand) -> Result<()> {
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

    pub fn profile(&self) -> &DeviceProfile {
        &self.dev.profile
    }

    pub fn format_chat(&self, messages: &[ChatMessage]) -> String {
        self.tokenizer.apply_chat_template(messages, true)
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        params: &GenerateParams,
    ) -> Result<(String, Vec<u32>, GenerationStats)> {
        let prompt_ids = self.tokenizer.encode(prompt, self.tokenizer.add_bos_token);
        let (out_ids, stats) = self.generate_tokens(&prompt_ids, params, None)?;
        let text = self.tokenizer.decode(&out_ids, true);
        Ok((text, out_ids, stats))
    }

    pub fn generate_tokens(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, true, None)
    }

    /// Generate tokens with cooperative cancellation (used for SSE client disconnect detection).
    pub fn generate_tokens_cancellable(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, true, cancel)
    }

    /// Generate tokens without reading or pinning blocks in the cross-request prefix cache.
    pub fn generate_tokens_isolated(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, false, None)
    }

    /// Number of currently allocated KV blocks across active requests and prefix cache.
    pub fn kv_used_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .used_blocks()
    }

    /// Number of KV blocks immediately available for new allocations (free + evictable prefix blocks).
    pub fn kv_available_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .available_block_count()
    }

    /// Total physical KV blocks configured for this engine.
    pub fn kv_max_blocks(&self) -> usize {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .max_blocks()
    }

    fn generate_tokens_inner(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        use_prefix_cache: bool,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.ensure_coordinator_rank()?;
        let resolved_lora = self.resolve_lora(params.lora_adapter.as_deref())?;
        let lora_ctx = resolved_lora.context();
        let use_prefix_cache = use_prefix_cache
            && lora_ctx.is_none()
            && !matches!(
                self.model.config.arch,
                ModelArch::Ernie55 | ModelArch::NemoChonk
            );

        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0
            && let Some(&bad_tok) = prompt_ids.iter().find(|&&t| (t as usize) >= vocab_size)
        {
            return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                format!("prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"),
            )));
        }

        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        let prompt_len = prompt_ids.len().max(1);
        let compact_enabled = params.kv_compaction.mode != KvCompactionMode::Off;
        if !compact_enabled && prompt_len > max_len {
            return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                format!("prompt length {prompt_len} exceeds max context length {max_len}"),
            )));
        }
        let trigger_tokens = if compact_enabled {
            if params.kv_compaction.trigger_tokens > 0 {
                params.kv_compaction.trigger_tokens.clamp(4, max_len)
            } else {
                max_len.saturating_sub(1).max(4)
            }
        } else {
            max_len
        };
        let target_tokens = if compact_enabled {
            let raw = if params.kv_compaction.target_tokens > 0 {
                params.kv_compaction.target_tokens
            } else {
                (max_len * 3) / 4
            };
            raw.clamp(2, trigger_tokens.saturating_sub(1).max(2))
        } else {
            max_len
        };
        let sink_toks = params.kv_compaction.sink_tokens.min(target_tokens / 2);
        let recent_toks = params
            .kv_compaction
            .recent_tokens
            .min(target_tokens.saturating_sub(sink_toks).max(1))
            .max(1);
        let compact_policy = match params.kv_compaction.mode {
            KvCompactionMode::Off | KvCompactionMode::SinkSliding => {
                KvCompactionPolicy::SinkSliding {
                    sink_tokens: sink_toks,
                    recent_tokens: recent_toks,
                }
            }
            KvCompactionMode::AttentionMatching => KvCompactionPolicy::AttentionMatching {
                sink_tokens: sink_toks,
                recent_tokens: recent_toks,
                budget_tokens: target_tokens,
            },
        };
        let compact_policy_code: u8 =
            u8::from(params.kv_compaction.mode == KvCompactionMode::AttentionMatching);
        let rope_shift_spec = self.kv_rope_shift_spec();
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut seq = kv.new_sequence(&self.dev);
        let result = (|| -> Result<(Vec<u32>, GenerationStats)> {
            let is_dist = self.model.dist.is_some();
            let is_qwen4 = self.model.config.arch == ModelArch::Qwen4;
            let has_recurrent = kv.config.layer_specs.iter().any(|s| s.is_recurrent);
            let supports_dist_prefix_cache = !has_recurrent
                && !(self.model.config.arch == ModelArch::MiniMaxM3
                    && !kv.config.dtype.uses_fwht());
            let reused = if !use_prefix_cache
                || prompt_ids.is_empty()
                || (compact_enabled && prompt_len > max_len)
                || (is_dist && !supports_dist_prefix_cache)
            {
                kv.ensure_capacity(&self.dev, &mut seq, prompt_len.min(max_len))?;
                0
            } else if is_dist {
                let r = kv.prepare_for_tokens(&self.dev, &mut seq, prompt_ids)?;
                if r > 0 {
                    self.broadcast_cmd(&WorkerCommand::MatchPrefix {
                        hashes: seq.prefix_hashes.clone(),
                    })?;
                }
                r
            } else {
                self.try_reuse_prefix(&mut kv, &mut seq, prompt_ids, true)?
            };

            if let Some(d) = &self.model.dist {
                d.comm.reset_stats();
            }
            self.npu.reset_counters();
            self.dev.reset_launch_count();
            let t_start = Instant::now();

            let mut all_tokens = if prompt_ids.is_empty() {
                vec![self.tokenizer.bos_token_id.unwrap_or(0)]
            } else {
                prompt_ids.to_vec()
            };

            let greedy = !params.temperature.is_finite() || params.temperature <= 0.0;
            let q4_commit_pos =
                if is_qwen4 && use_prefix_cache && !is_dist && !prompt_ids.is_empty() {
                    let bs = kv.config.block_size.max(1);
                    (prompt_ids.len() / bs) * bs
                } else {
                    0
                };
            let q4_base_pos =
                if is_qwen4 && use_prefix_cache && !is_dist && reused == 0 && q4_commit_pos >= 2560
                {
                    let bs = kv.config.block_size.max(1);
                    (2048 / bs) * bs
                } else {
                    0
                };
            let is_cancelled = || {
                cancel.as_ref().is_some_and(|c| c.load(Ordering::Relaxed))
                    || stream_tx
                        .as_ref()
                        .is_some_and(mpsc::UnboundedSender::is_closed)
            };
            // Chunked prefill for uncached prompt tail.
            let mut pos = reused;
            let mut kv_compactions = 0usize;
            let mut kv_tokens_evicted = 0usize;
            let mut was_cancelled = false;
            while pos < all_tokens.len() {
                if is_cancelled() {
                    was_cancelled = true;
                    break;
                }
                if compact_enabled && seq.seq_len >= trigger_tokens {
                    if is_dist {
                        self.broadcast_cmd(&WorkerCommand::CompactKv {
                            sink_tokens: sink_toks,
                            recent_tokens: recent_toks,
                            budget_tokens: target_tokens,
                            policy: compact_policy_code,
                        })?;
                    }
                    let rep = kv.compact_sequence(
                        &self.dev,
                        &mut seq,
                        compact_policy,
                        rope_shift_spec,
                        None,
                    )?;
                    if rep.tokens_evicted > 0 {
                        kv_compactions += 1;
                        kv_tokens_evicted += rep.tokens_evicted;
                    }
                }
                let max_step = if compact_enabled {
                    scratch
                        .max_batch
                        .min(max_len.saturating_sub(seq.seq_len).max(1))
                } else {
                    scratch.max_batch
                };
                let mut chunk_end = (pos + max_step).min(all_tokens.len());
                if q4_base_pos > pos && chunk_end > q4_base_pos {
                    chunk_end = q4_base_pos;
                }
                if q4_commit_pos > pos && chunk_end > q4_commit_pos {
                    chunk_end = q4_commit_pos;
                }
                if compact_enabled {
                    let need_len = seq.seq_len + (chunk_end - pos);
                    kv.ensure_capacity(&self.dev, &mut seq, need_len)?;
                }
                let kv_start_pos = seq.seq_len;
                let is_last_chunk = chunk_end == all_tokens.len();
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: all_tokens[pos..chunk_end].to_vec(),
                    start_pos: kv_start_pos,
                    need_logits: is_last_chunk && !greedy,
                    need_argmax: is_last_chunk && greedy,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    &all_tokens[pos..chunk_end],
                    &mut kv,
                    &mut seq,
                    kv_start_pos,
                    &mut scratch,
                    is_last_chunk,
                    lora_ctx,
                )?;
                pos = chunk_end;
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_base_pos > reused
                    && pos == q4_base_pos
                {
                    self.save_qwen4_prefix_snapshot(
                        &mut kv,
                        &mut seq,
                        &all_tokens,
                        q4_base_pos,
                        true,
                    )?;
                }
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_commit_pos > reused
                    && pos == q4_commit_pos
                {
                    self.save_qwen4_prefix_snapshot(
                        &mut kv,
                        &mut seq,
                        &all_tokens,
                        q4_commit_pos,
                        false,
                    )?;
                }
            }

            let mut rng = LcgRng::new(params.seed);
            let mut generated = Vec::new();
            let mut itl_ms = Vec::with_capacity(params.max_tokens.saturating_sub(1));
            let mut draft_proposed = 0usize;
            let mut draft_accepted = 0usize;
            let use_mtp = (!is_dist || self.model.config.arch == ModelArch::Hy4Flash)
                && greedy
                && params.speculative_mtp
                && self.model.has_mtp();
            let allow_dist_spec = !is_dist || !has_recurrent;
            let use_npu_draft_source = self
                .model
                .dist
                .as_ref()
                .is_none_or(|d| d.is_tp() && d.rank() == 0)
                && greedy
                && !use_mtp
                && self.npu_draft_source.is_some()
                && self.npu.config.mode.allows_draft()
                && !has_recurrent
                && self.model.supports_batch_verify();
            if use_npu_draft_source
                && let Some(src_mtx) = &self.npu_draft_source
                && let Ok(mut src) = src_mtx.lock()
            {
                src.reset();
            }
            let use_draft_engine = !is_dist
                && greedy
                && !use_mtp
                && self.draft_engine.is_some()
                && self.npu.config.mode.allows_draft()
                && !has_recurrent
                && self.model.supports_batch_verify();
            let use_ngram = allow_dist_spec && greedy && params.speculative_ngram && !use_mtp;
            let use_self_draft = allow_dist_spec
                && greedy
                && params.speculative_self_draft
                && !use_mtp
                && self.model.supports_self_draft();
            let eff_moe_spec_budget = params
                .moe_spec_expert_budget
                .or(self.moe_spec_expert_budget);
            if use_self_draft && self.model.config.n_experts > 1 && eff_moe_spec_budget.is_none() {
                tracing::warn!(
                    n_experts = self.model.config.n_experts,
                    "speculative_self_draft enabled on sparse MoE without moe_spec_expert_budget or speculative_mtp; expert activation inflation can regress decode throughput"
                );
            }
            let mut spec_snap = RecurrentStateSnapshot::default();
            let mut verify_ckpts: Vec<RecurrentStateSnapshot> = Vec::new();
            let mut mtp_pos = 0usize;
            let (ttft_ms, prefill_tok_s, decode_start) = if was_cancelled {
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                (ttft_ms, 0.0, Instant::now())
            } else {
                let first_tok = self.sample_next(&scratch, params, &mut rng)?;
                let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
                let prefill_tokens = all_tokens.len().saturating_sub(reused).max(1);
                let prefill_tok_s = (prefill_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);
                if use_mtp {
                    self.model.copy_qwen4_hc_stream_to_mtp(&scratch, 0);
                    if is_dist {
                        self.broadcast_cmd(&WorkerCommand::CopyMtpHidden { tok_idx: 0 })?;
                    }
                }
                let decode_start = Instant::now();

                if params.max_tokens > 0 {
                    let stop_now = self.tokenizer.is_stop_token(first_tok)
                        || params.stop_tokens.contains(&first_tok);
                    generated.push(first_tok);
                    all_tokens.push(first_tok);
                    if let Some(ref tx) = stream_tx
                        && tx
                            .send(TokenEvent {
                                token_id: first_tok,
                                text: self.tokenizer.decode(&[first_tok], true),
                                finished: stop_now || params.max_tokens == 1,
                            })
                            .is_err()
                    {
                        was_cancelled = true;
                    }
                    if !stop_now && !was_cancelled {
                        while generated.len() < params.max_tokens
                            && (compact_enabled || all_tokens.len() < max_len)
                        {
                            if is_cancelled() {
                                was_cancelled = true;
                                break;
                            }
                            let mut just_compacted = false;
                            if compact_enabled && seq.seq_len >= trigger_tokens {
                                if is_dist {
                                    self.broadcast_cmd(&WorkerCommand::CompactKv {
                                        sink_tokens: sink_toks,
                                        recent_tokens: recent_toks,
                                        budget_tokens: target_tokens,
                                        policy: compact_policy_code,
                                    })?;
                                }
                                let rep = kv.compact_sequence(
                                    &self.dev,
                                    &mut seq,
                                    compact_policy,
                                    rope_shift_spec,
                                    None,
                                )?;
                                if rep.tokens_evicted > 0 {
                                    kv_compactions += 1;
                                    kv_tokens_evicted += rep.tokens_evicted;
                                }
                                just_compacted = true;
                            }
                            if compact_enabled {
                                let need_len = seq.seq_len + 1;
                                kv.ensure_capacity(&self.dev, &mut seq, need_len)?;
                            }
                            let step_t0 = Instant::now();
                            let cur_pos = seq.seq_len;
                            let avail_kv = if compact_enabled {
                                usize::MAX
                            } else {
                                max_len.saturating_sub(seq.seq_len)
                            };
                            let remaining = (params.max_tokens - generated.len()).min(avail_kv);
                            if !just_compacted
                                && (!compact_enabled || seq.seq_len + 2 < trigger_tokens)
                                && (use_mtp
                                    || use_npu_draft_source
                                    || use_draft_engine
                                    || use_ngram
                                    || use_self_draft)
                                && remaining >= 2
                            {
                                let want_k = if params.speculative_draft_k > 0 {
                                    params.speculative_draft_k
                                } else if use_mtp {
                                    1
                                } else if use_npu_draft_source || use_draft_engine {
                                    self.npu.config.effective_draft_tokens()
                                } else if use_ngram && !use_self_draft {
                                    5
                                } else {
                                    3
                                };
                                let max_draft =
                                    want_k.min(remaining - 1).min(MAX_SPEC_VERIFY_K - 1);
                                let checkpoint = seq.seq_len;
                                let draft_t0 = Instant::now();
                                let mut record_npu_draft = false;
                                let draft: Vec<u32> = if use_mtp {
                                    let mut d = Vec::with_capacity(max_draft);
                                    let mut prev_tok = *all_tokens.last().unwrap();
                                    for j in 0..max_draft {
                                        if is_dist {
                                            self.broadcast_cmd(&WorkerCommand::ForwardMtp {
                                                prev_token: prev_tok,
                                                mtp_pos: mtp_pos + j,
                                            })?;
                                        }
                                        let dt = self.model.forward_mtp_token_gpu(
                                            prev_tok,
                                            &mut kv,
                                            &mut seq,
                                            mtp_pos + j,
                                            &mut scratch,
                                        )?;
                                        d.push(dt);
                                        prev_tok = dt;
                                    }
                                    d
                                } else if use_npu_draft_source
                                    && let Some(src_mtx) = &self.npu_draft_source
                                {
                                    record_npu_draft = true;
                                    let mut src = src_mtx
                                        .lock()
                                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                                    src.propose(&all_tokens, max_draft).unwrap_or_default()
                                } else if let Some(draft_eng) =
                                    self.draft_engine.as_ref().filter(|_| use_draft_engine)
                                {
                                    let dparams = GenerateParams {
                                        max_tokens: max_draft,
                                        temperature: 0.0,
                                        top_k: 1,
                                        top_p: 1.0,
                                        seed: params.seed,
                                        stop_tokens: params.stop_tokens.clone(),
                                        ..GenerateParams::default()
                                    };
                                    record_npu_draft = true;
                                    draft_eng
                                        .generate_tokens_isolated(&all_tokens, &dparams, None)
                                        .ok()
                                        .map(|(toks, _)| toks)
                                        .unwrap_or_default()
                                } else if let Some(ng) = use_ngram
                                    .then(|| ngram_draft_smart(&all_tokens, max_draft))
                                    .flatten()
                                {
                                    record_npu_draft = self.npu.config.mode.allows_draft();
                                    ng
                                } else if use_self_draft {
                                    let draft_k = if params.speculative_draft_k > 0 {
                                        max_draft
                                    } else {
                                        max_draft.min(3)
                                    };
                                    if has_recurrent && !is_dist {
                                        seq.snapshot_recurrent_states(&self.dev, &mut spec_snap);
                                    }
                                    let mut d = Vec::with_capacity(draft_k);
                                    let mut prev_tok = *all_tokens.last().unwrap();
                                    for j in 0..draft_k {
                                        self.broadcast_cmd(&WorkerCommand::ForwardDraft {
                                            tokens: vec![prev_tok],
                                            start_pos: cur_pos + j,
                                            need_logits: false,
                                            need_argmax: true,
                                        })?;
                                        self.model.forward_draft_token_gpu(
                                            &[prev_tok],
                                            &mut kv,
                                            &mut seq,
                                            cur_pos + j,
                                            &mut scratch,
                                        )?;
                                        let dt = self.model.argmax_next_token(&scratch)?;
                                        d.push(dt);
                                        prev_tok = dt;
                                    }
                                    kv.rollback(&mut seq, checkpoint);
                                    if has_recurrent && !is_dist {
                                        seq.restore_recurrent_states(&self.dev, &spec_snap);
                                    }
                                    if is_dist {
                                        self.broadcast_cmd(&WorkerCommand::RollbackKv {
                                            target_len: checkpoint,
                                        })?;
                                    }
                                    d
                                } else {
                                    Vec::new()
                                };

                                if !draft.is_empty() {
                                    draft_proposed += draft.len();
                                    let use_qwen4_verify_ckpts = has_recurrent
                                        && self.model.config.arch == dubu_models::ModelArch::Qwen4
                                        && !is_dist;
                                    if use_qwen4_verify_ckpts {
                                        verify_ckpts.resize_with(
                                            draft.len(),
                                            RecurrentStateSnapshot::default,
                                        );
                                    } else if has_recurrent {
                                        seq.snapshot_recurrent_states(&self.dev, &mut spec_snap);
                                    }
                                    let mut verify_seq = Vec::with_capacity(1 + draft.len());
                                    verify_seq.push(*all_tokens.last().unwrap());
                                    verify_seq.extend_from_slice(&draft);
                                    self.broadcast_cmd(&WorkerCommand::ForwardVerify {
                                        tokens: verify_seq.clone(),
                                        start_pos: cur_pos,
                                        k_return: verify_seq.len(),
                                        need_logits: false,
                                    })?;
                                    scratch.moe_spec_expert_budget = eff_moe_spec_budget;
                                    let verify_res = if use_qwen4_verify_ckpts {
                                        self.model.forward_verify_last_k_with_ckpts(
                                            &verify_seq,
                                            &mut kv,
                                            &mut seq,
                                            cur_pos,
                                            &mut scratch,
                                            Some(&mut verify_ckpts[..draft.len()]),
                                        )
                                    } else {
                                        self.model.forward_verify_last_k(
                                            &verify_seq,
                                            &mut kv,
                                            &mut seq,
                                            cur_pos,
                                            &mut scratch,
                                        )
                                    };
                                    scratch.moe_spec_expert_budget = None;
                                    match verify_res {
                                        Ok(target_toks) => {
                                            let mut accepted = 0usize;
                                            while accepted < draft.len()
                                                && target_toks[accepted] == draft[accepted]
                                            {
                                                accepted += 1;
                                            }
                                            draft_accepted += accepted;
                                            if record_npu_draft {
                                                let draft_us =
                                                    draft_t0.elapsed().as_micros() as u64;
                                                self.npu.record_draft_step(
                                                    draft.len(),
                                                    accepted,
                                                    draft_us,
                                                );
                                            }
                                            let bonus_tok = target_toks[accepted];

                                            if accepted < draft.len() {
                                                if use_qwen4_verify_ckpts {
                                                    seq.restore_recurrent_states(
                                                        &self.dev,
                                                        &verify_ckpts[accepted],
                                                    );
                                                    kv.rollback(
                                                        &mut seq,
                                                        checkpoint + accepted + 1,
                                                    );
                                                } else if has_recurrent {
                                                    seq.restore_recurrent_states(
                                                        &self.dev, &spec_snap,
                                                    );
                                                    kv.rollback(&mut seq, checkpoint);
                                                    self.model.forward_tokens_gpu(
                                                        &verify_seq[..accepted + 1],
                                                        &mut kv,
                                                        &mut seq,
                                                        cur_pos,
                                                        &mut scratch,
                                                        false,
                                                    )?;
                                                } else {
                                                    let keep = checkpoint + accepted + 1;
                                                    kv.rollback(&mut seq, keep);
                                                    if is_dist {
                                                        self.broadcast_cmd(
                                                            &WorkerCommand::RollbackKv {
                                                                target_len: keep,
                                                            },
                                                        )?;
                                                    }
                                                }
                                            }

                                            if use_mtp {
                                                self.model.copy_qwen4_hc_stream_to_mtp(
                                                    &scratch, accepted,
                                                );
                                                if is_dist {
                                                    self.broadcast_cmd(
                                                        &WorkerCommand::CopyMtpHidden {
                                                            tok_idx: accepted,
                                                        },
                                                    )?;
                                                }
                                                mtp_pos += (accepted + 1).min(draft.len());
                                            }

                                            let step_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                                            let per_tok_ms = step_ms / (accepted + 1) as f64;
                                            let mut hit_stop = false;
                                            let mut emitted = Vec::with_capacity(accepted + 1);
                                            emitted.extend_from_slice(&draft[..accepted]);
                                            emitted.push(bonus_tok);
                                            for (ei, tok) in emitted.into_iter().enumerate() {
                                                let is_stop = self.tokenizer.is_stop_token(tok)
                                                    || params.stop_tokens.contains(&tok);
                                                generated.push(tok);
                                                all_tokens.push(tok);
                                                itl_ms.push(per_tok_ms);
                                                let finished =
                                                    is_stop || generated.len() >= params.max_tokens;
                                                if let Some(ref tx) = stream_tx {
                                                    let _ = tx.send(TokenEvent {
                                                        token_id: tok,
                                                        text: self.tokenizer.decode(&[tok], true),
                                                        finished,
                                                    });
                                                }
                                                if is_stop || generated.len() >= params.max_tokens {
                                                    if ei < accepted {
                                                        let keep = checkpoint + ei + 1;
                                                        kv.rollback(&mut seq, keep);
                                                        if is_dist {
                                                            self.broadcast_cmd(
                                                                &WorkerCommand::RollbackKv {
                                                                    target_len: keep,
                                                                },
                                                            )?;
                                                        }
                                                    }
                                                    hit_stop = is_stop;
                                                    break;
                                                }
                                            }
                                            if hit_stop || generated.len() >= params.max_tokens {
                                                break;
                                            }
                                            if use_npu_draft_source
                                                && let Some(src_mtx) = &self.npu_draft_source
                                                && let Ok(mut src) = src_mtx.try_lock()
                                            {
                                                src.prefetch(&all_tokens, want_k);
                                            }
                                            continue;
                                        }
                                        Err(err) => {
                                            if is_dist {
                                                return Err(err.into());
                                            }
                                            if has_recurrent {
                                                seq.restore_recurrent_states(&self.dev, &spec_snap);
                                            }
                                            kv.rollback(&mut seq, checkpoint);
                                        }
                                    }
                                }
                            }

                            let last_tok = *all_tokens.last().unwrap();
                            self.broadcast_cmd(&WorkerCommand::Forward {
                                tokens: vec![last_tok],
                                start_pos: cur_pos,
                                need_logits: !greedy,
                                need_argmax: greedy,
                            })?;
                            self.model.forward_tokens_gpu_with_lora(
                                &[last_tok],
                                &mut kv,
                                &mut seq,
                                cur_pos,
                                &mut scratch,
                                true,
                                lora_ctx,
                            )?;
                            let next_tok = self.sample_next(&scratch, params, &mut rng)?;
                            itl_ms.push(step_t0.elapsed().as_secs_f64() * 1000.0);
                            let is_stop = self.tokenizer.is_stop_token(next_tok)
                                || params.stop_tokens.contains(&next_tok);
                            generated.push(next_tok);
                            all_tokens.push(next_tok);
                            let finished = is_stop || generated.len() >= params.max_tokens;
                            if let Some(ref tx) = stream_tx {
                                let _ = tx.send(TokenEvent {
                                    token_id: next_tok,
                                    text: self.tokenizer.decode(&[next_tok], true),
                                    finished,
                                });
                            }
                            if is_stop {
                                break;
                            }
                        }
                    }
                }

                (ttft_ms, prefill_tok_s, decode_start)
            };

            let decode_secs = decode_start.elapsed().as_secs_f64();
            let decode_count = generated.len().saturating_sub(1);
            let tpot_ms = if decode_count > 0 && decode_secs > 0.0 {
                (decode_secs * 1000.0) / decode_count as f64
            } else {
                0.0
            };
            let decode_tok_s = if decode_count > 0 && decode_secs > 0.0 {
                decode_count as f64 / decode_secs
            } else {
                0.0
            };
            let bytes_per_tok = self.model.cluster_bytes_per_decode_token() as f64;
            let world_sz = self.model.dist.as_ref().map_or(1, |d| d.world_size()) as f64;
            let cluster_peak_bw = self
                .model
                .dist
                .as_ref()
                .filter(|d| !d.comm.peer_capabilities().is_empty())
                .map(|d| {
                    d.comm
                        .peer_capabilities()
                        .iter()
                        .map(|c| c.bandwidth_gbs)
                        .sum::<f64>()
                })
                .unwrap_or_else(|| self.dev.profile.effective_bandwidth_gbs() * world_sz);
            let effective_bandwidth_gbs = (decode_tok_s * bytes_per_tok) / 1.0e9;
            let peak_bandwidth_pct = (effective_bandwidth_gbs / cluster_peak_bw.max(1.0)) * 100.0;

            if use_prefix_cache
                && kv_compactions == 0
                && !was_cancelled
                && !is_qwen4
                && (!is_dist || supports_dist_prefix_cache)
            {
                kv.commit_prefix_blocks(&mut seq, &all_tokens);
                if is_dist {
                    self.broadcast_cmd(&WorkerCommand::CommitPrefix {
                        tokens: all_tokens.clone(),
                    })?;
                }
            }

            let comm_stats = self
                .model
                .dist
                .as_ref()
                .map(|d| d.comm.stats())
                .unwrap_or_default();

            Ok((
                generated.clone(),
                GenerationStats {
                    prompt_tokens: prompt_len,
                    prefix_reused_tokens: reused,
                    generated_tokens: generated.len(),
                    ttft_ms,
                    tpot_ms,
                    itl_ms,
                    prefill_tok_s,
                    decode_tok_s,
                    effective_bandwidth_gbs,
                    peak_bandwidth_pct,
                    kernel_launches: self.dev.launch_count(),
                    draft_accepted_tokens: draft_accepted,
                    draft_proposed_tokens: draft_proposed,
                    comm_ms: comm_stats.total_comm_us as f64 / 1000.0,
                    rdma_tx_bytes: comm_stats.tx_bytes,
                    rdma_rx_bytes: comm_stats.rx_bytes,
                    allreduce_calls: comm_stats.allreduce_calls,
                    kv_compactions,
                    kv_tokens_evicted,
                    npu: Some(self.npu.stats()),
                },
            ))
        })();

        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match result {
            Ok(out) => {
                reset_res?;
                Ok(out)
            }
            Err(err) => Err(err),
        }
    }

    /// Multi-slot batched greedy generation (`B <= MAX_SPEC_VERIFY_K`) sharing a single model weight read
    /// per decode step across all active requests (continuous batching for UMA throughput scaling).
    pub fn generate_batch_greedy(
        &self,
        prompts: &[Vec<u32>],
        max_tokens: usize,
    ) -> Result<(Vec<Vec<u32>>, BatchGenerationStats)> {
        if prompts.is_empty() {
            return Ok((
                Vec::new(),
                BatchGenerationStats {
                    slots: 0,
                    total_prompt_tokens: 0,
                    total_decode_tokens: 0,
                    prefill_tok_s: 0.0,
                    aggregate_decode_tok_s: 0.0,
                    per_slot_decode_tok_s: 0.0,
                    effective_bandwidth_gbs: 0.0,
                },
            ));
        }
        let vocab_size = self.model.config.vocab_size;
        if vocab_size > 0 {
            for prompt in prompts {
                if let Some(&bad_tok) = prompt.iter().find(|&&t| (t as usize) >= vocab_size) {
                    return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                        format!(
                            "prompt token id {bad_tok} out of vocab bounds (vocab_size={vocab_size})"
                        ),
                    )));
                }
            }
        }
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let max_len = kv.config.max_blocks * kv.config.block_size;
        for prompt in prompts {
            let prompt_len = prompt.len().max(1);
            if prompt_len > max_len {
                return Err(EngineError::Kernel(dubu_kernels::KernelError::InvalidArg(
                    format!("prompt length {prompt_len} exceeds max context length {max_len}"),
                )));
            }
        }
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let max_slots = MAX_SPEC_VERIFY_K.min(scratch.max_batch).max(1);
        let bos = self.tokenizer.bos_token_id.unwrap_or(0);
        let mut results = vec![Vec::new(); prompts.len()];
        let mut total_prompt_tokens = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut total_prefill_secs = 0.0f64;
        let mut total_decode_secs = 0.0f64;

        let dist = self.model.dist.as_ref();
        let is_dist = dist.is_some();

        for (base_idx, chunk_prompts) in prompts.chunks(max_slots).enumerate() {
            let slot_offset = base_idx * max_slots;
            let n = chunk_prompts.len();
            if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchInit { n_slots: n })?;
            }
            let mut seqs: Vec<_> = (0..n).map(|_| kv.new_sequence(&self.dev)).collect();
            let chunk_res = (|| -> Result<()> {
                let mut last_toks = vec![0u32; n];
                let mut stopped = vec![max_tokens == 0; n];

                let t_prefill = Instant::now();
                if let Some(d) = dist.filter(|d| d.is_pp())
                    && n >= 2
                {
                    let norm_prompts: Vec<Vec<u32>> = chunk_prompts
                        .iter()
                        .map(|p| {
                            total_prompt_tokens += p.len().max(1);
                            if p.is_empty() { vec![bos] } else { p.clone() }
                        })
                        .collect();
                    let need_argmax = max_tokens > 0;
                    self.broadcast_cmd(&WorkerCommand::BatchPrefillPpPipeline {
                        prompts: norm_prompts.clone(),
                        need_argmax,
                    })?;
                    let is_last_rank = d.rank() + 1 == d.world_size();
                    let prefill_chunk = cluster_min_batch(&*d.comm, scratch.max_batch)?;
                    let mut first_toks = vec![0u32; n];
                    for (s_idx, toks) in norm_prompts.iter().enumerate() {
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + prefill_chunk).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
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
                    if need_argmax {
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut first_toks)?;
                        for (s_idx, &first_tok) in first_toks.iter().enumerate() {
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                } else {
                    for (s_idx, prompt) in chunk_prompts.iter().enumerate() {
                        let toks: Vec<u32> = if prompt.is_empty() {
                            vec![bos]
                        } else {
                            prompt.clone()
                        };
                        total_prompt_tokens += prompt.len().max(1);
                        kv.ensure_capacity(&self.dev, &mut seqs[s_idx], toks.len())?;
                        let mut pos = 0usize;
                        while pos < toks.len() {
                            let chunk_end = (pos + scratch.max_batch).min(toks.len());
                            let is_last = chunk_end == toks.len();
                            let need_argmax = is_last && max_tokens > 0;
                            if is_dist {
                                self.broadcast_cmd(&WorkerCommand::BatchPrefillSlot {
                                    slot: s_idx,
                                    tokens: toks[pos..chunk_end].to_vec(),
                                    start_pos: pos,
                                    is_last,
                                    need_argmax,
                                })?;
                            }
                            self.model.forward_tokens_gpu(
                                &toks[pos..chunk_end],
                                &mut kv,
                                &mut seqs[s_idx],
                                pos,
                                &mut scratch,
                                is_last,
                            )?;
                            pos = chunk_end;
                        }
                        if max_tokens > 0 {
                            let first_tok = self.model.argmax_next_token(&scratch)?;
                            results[slot_offset + s_idx].push(first_tok);
                            last_toks[s_idx] = first_tok;
                            stopped[s_idx] = self.tokenizer.is_stop_token(first_tok)
                                || max_tokens == 1
                                || seqs[s_idx].seq_len >= max_len;
                        }
                    }
                }
                total_prefill_secs += t_prefill.elapsed().as_secs_f64();

                let t_decode = Instant::now();
                while (0..n).any(|i| {
                    !stopped[i]
                        && results[slot_offset + i].len() < max_tokens
                        && seqs[i].seq_len < max_len
                }) {
                    let active_mask: Vec<bool> = (0..n)
                        .map(|i| {
                            !stopped[i]
                                && results[slot_offset + i].len() < max_tokens
                                && seqs[i].seq_len < max_len
                        })
                        .collect();
                    let active_indices: Vec<usize> = active_mask
                        .iter()
                        .enumerate()
                        .filter_map(|(i, &on)| on.then_some(i))
                        .collect();
                    let active_toks: Vec<u32> =
                        active_indices.iter().map(|&i| last_toks[i]).collect();

                    if let Some(d) = dist.filter(|d| d.is_pp() && d.world_size() == 2)
                        && active_indices.len() >= 2
                    {
                        let stream_steps = active_indices
                            .iter()
                            .map(|&i| {
                                (max_tokens - results[slot_offset + i].len())
                                    .min(max_len - seqs[i].seq_len)
                            })
                            .min()
                            .unwrap_or(0);
                        if stream_steps >= 2 {
                            let mid = active_indices.len() / 2;
                            let (m0_slots, m1_slots) = active_indices.split_at(mid);
                            let (m0_toks, m1_toks) = active_toks.split_at(mid);
                            self.broadcast_cmd(&WorkerCommand::BatchDecodePpStream {
                                micro0_slots: m0_slots.to_vec(),
                                micro0_tokens: m0_toks.to_vec(),
                                micro1_slots: m1_slots.to_vec(),
                                micro1_tokens: m1_toks.to_vec(),
                                max_steps: stream_steps,
                            })?;
                            {
                                let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m0_toks,
                                    &mut kv,
                                    &mut s0,
                                    &mut scratch,
                                    None,
                                )?;
                            }
                            {
                                let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                self.model.forward_decode_batch_logits_gpu_with_lora(
                                    m1_toks,
                                    &mut kv,
                                    &mut s1,
                                    &mut scratch,
                                    None,
                                )?;
                            }

                            let mut next0 = vec![0u32; m0_slots.len()];
                            let mut next1 = vec![0u32; m1_slots.len()];
                            let mut drained = false;
                            let mut record_micro = |seqs_ref: &[dubu_kv::SequenceKv],
                                                    slots: &[usize],
                                                    toks: &[u32]|
                             -> bool {
                                let mut any_eos = false;
                                for (&s_idx, &nt) in slots.iter().zip(toks.iter()) {
                                    results[slot_offset + s_idx].push(nt);
                                    last_toks[s_idx] = nt;
                                    let is_eos = self.tokenizer.is_stop_token(nt);
                                    if is_eos {
                                        any_eos = true;
                                    }
                                    if is_eos
                                        || results[slot_offset + s_idx].len() >= max_tokens
                                        || seqs_ref[s_idx].seq_len >= max_len
                                    {
                                        stopped[s_idx] = true;
                                    }
                                    total_decode_tokens += 1;
                                }
                                any_eos
                            };

                            for _step in 1..stream_steps {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                if record_micro(&seqs, m0_slots, &next0) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                    record_micro(&seqs, m1_slots, &next1);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next0,
                                        &mut kv,
                                        &mut s0,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                if record_micro(&seqs, m1_slots, &next1) {
                                    recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                    record_micro(&seqs, m0_slots, &next0);
                                    drained = true;
                                    break;
                                }
                                {
                                    let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                                    self.model.forward_decode_batch_logits_gpu_with_lora(
                                        &next1,
                                        &mut kv,
                                        &mut s1,
                                        &mut scratch,
                                        None,
                                    )?;
                                }
                            }
                            if !drained {
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK0, &mut next0)?;
                                record_micro(&seqs, m0_slots, &next0);
                                recv_u32_slice(&*d.comm, 1, PP_TAG_STREAM_TOK1, &mut next1)?;
                                record_micro(&seqs, m1_slots, &next1);
                            }
                            continue;
                        }
                    }

                    let next_toks = if let Some(d) = dist.filter(|d| d.is_pp())
                        && active_indices.len() >= 2
                    {
                        let mid = active_indices.len() / 2;
                        let (m0_slots, m1_slots) = active_indices.split_at(mid);
                        let (m0_toks, m1_toks) = active_toks.split_at(mid);
                        self.broadcast_cmd(&WorkerCommand::BatchDecodePpMicro {
                            micro0_slots: m0_slots.to_vec(),
                            micro0_tokens: m0_toks.to_vec(),
                            micro1_slots: m1_slots.to_vec(),
                            micro1_tokens: m1_toks.to_vec(),
                        })?;
                        let is_last = d.rank() + 1 == d.world_size();
                        {
                            let mut s0 = collect_slot_seqs_mut(&mut seqs, m0_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m0_toks,
                                &mut kv,
                                &mut s0,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next0 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m0_toks.len())?
                        } else {
                            Vec::new()
                        };
                        {
                            let mut s1 = collect_slot_seqs_mut(&mut seqs, m1_slots)?;
                            self.model.forward_decode_batch_logits_gpu_with_lora(
                                m1_toks,
                                &mut kv,
                                &mut s1,
                                &mut scratch,
                                None,
                            )?;
                        }
                        let next1 = if is_last {
                            self.model
                                .argmax_batch_logits_local(&scratch, m1_toks.len())?
                        } else {
                            Vec::new()
                        };
                        let mut combined = vec![0u32; active_toks.len()];
                        if is_last {
                            combined[..m0_toks.len()].copy_from_slice(&next0);
                            combined[m0_toks.len()..].copy_from_slice(&next1);
                        }
                        broadcast_u32_slice(&*d.comm, d.world_size() - 1, &mut combined)?;
                        combined
                    } else {
                        if is_dist {
                            self.broadcast_cmd(&WorkerCommand::BatchDecodeStep {
                                active_slots: active_indices.clone(),
                                tokens: active_toks.clone(),
                            })?;
                        }
                        let mut active_seqs = collect_slot_seqs_mut(&mut seqs, &active_indices)?;
                        self.model.forward_decode_batch_gpu(
                            &active_toks,
                            &mut kv,
                            &mut active_seqs,
                            &mut scratch,
                        )?
                    };
                    for (&s_idx, &nt) in active_indices.iter().zip(next_toks.iter()) {
                        results[slot_offset + s_idx].push(nt);
                        last_toks[s_idx] = nt;
                        if self.tokenizer.is_stop_token(nt)
                            || results[slot_offset + s_idx].len() >= max_tokens
                            || seqs[s_idx].seq_len >= max_len
                        {
                            stopped[s_idx] = true;
                        }
                        total_decode_tokens += 1;
                    }
                }
                total_decode_secs += t_decode.elapsed().as_secs_f64();
                Ok(())
            })();

            for s in &mut seqs {
                kv.free_sequence(s);
            }
            let batch_free_res = if is_dist {
                self.broadcast_cmd(&WorkerCommand::BatchFree)
            } else {
                Ok(())
            };
            chunk_res?;
            batch_free_res?;
        }

        let prefill_tok_s = if total_prefill_secs > 0.0 {
            total_prompt_tokens as f64 / total_prefill_secs
        } else {
            0.0
        };
        let aggregate_decode_tok_s = if total_decode_tokens > 0 && total_decode_secs > 0.0 {
            total_decode_tokens as f64 / total_decode_secs
        } else {
            0.0
        };
        let per_slot_decode_tok_s = aggregate_decode_tok_s / (prompts.len().max(1) as f64);
        let bytes_per_tok = self.model.cluster_bytes_per_decode_token() as f64;
        let effective_bandwidth_gbs = (aggregate_decode_tok_s * bytes_per_tok) / 1.0e9;

        Ok((
            results,
            BatchGenerationStats {
                slots: prompts.len(),
                total_prompt_tokens,
                total_decode_tokens,
                prefill_tok_s,
                aggregate_decode_tok_s,
                per_slot_decode_tok_s,
                effective_bandwidth_gbs,
            },
        ))
    }

    /// Evaluate exact next-token logit distributions for positions `eval_start..(tokens.len() - 1)`.
    ///
    /// Prefix tokens `0..eval_start` are prefilled in chunks without reading back logits; each
    /// scored step runs at `batch == 1` through the decode path so all architectures and quantized
    /// KV formats produce exact reference/candidate logits.
    pub fn eval_chunk_logits<F>(&self, tokens: &[u32], eval_start: usize, on_step: F) -> Result<()>
    where
        F: FnMut(usize, u32, &[f32]),
    {
        self.eval_chunk_logits_with_lora(tokens, eval_start, None, on_step)
    }

    pub fn eval_chunk_logits_with_lora<F>(
        &self,
        tokens: &[u32],
        eval_start: usize,
        lora_adapter: Option<&str>,
        mut on_step: F,
    ) -> Result<()>
    where
        F: FnMut(usize, u32, &[f32]),
    {
        if tokens.len() < 2 || eval_start >= tokens.len() - 1 {
            return Ok(());
        }

        let resolved_lora = self.resolve_lora(lora_adapter)?;
        let lora_ctx = resolved_lora.context();

        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);

        let eval_res = (|| -> Result<()> {
            kv.ensure_capacity(&self.dev, &mut seq, tokens.len())?;

            let mut pos = 0usize;
            while pos < eval_start {
                let chunk_end = (pos + scratch.max_batch).min(eval_start);
                let chunk = &tokens[pos..chunk_end];
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: chunk.to_vec(),
                    start_pos: pos,
                    need_logits: false,
                    need_argmax: false,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    chunk,
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                    false,
                    lora_ctx,
                )?;
                pos = chunk_end;
            }

            for step_pos in eval_start..(tokens.len() - 1) {
                let tok = tokens[step_pos];
                let target = tokens[step_pos + 1];
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: vec![tok],
                    start_pos: step_pos,
                    need_logits: true,
                    need_argmax: false,
                })?;
                self.model.forward_tokens_gpu_with_lora(
                    &[tok],
                    &mut kv,
                    &mut seq,
                    step_pos,
                    &mut scratch,
                    true,
                    lora_ctx,
                )?;
                let logits = self.model.read_logits(&scratch)?;
                on_step(step_pos, target, &logits);
            }
            Ok(())
        })();

        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        eval_res?;
        reset_res
    }

    pub fn kv_cache_bytes(&self) -> u64 {
        let kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.config.total_bytes()
    }

    pub fn kv_dtype(&self) -> KvDType {
        let kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.config.dtype
    }

    pub fn max_context_len(&self) -> usize {
        self.context_len
    }

    /// Reserve whole KV pages for the lifetime of a full-context chat request.
    pub fn try_reserve_chat(&self, tokens: usize) -> Option<tokio::sync::OwnedSemaphorePermit> {
        let pages = u32::try_from(tokens.div_ceil(self.kv_block_size)).ok()?;
        self.chat_blocks.clone().try_acquire_many_owned(pages).ok()
    }

    /// A long prefill owns the KV lock. Model discovery must remain responsive.
    pub fn try_kv_compaction_stats(&self) -> Option<KvCompactionStats> {
        self.kv.try_lock().ok().map(|kv| kv.compaction_stats())
    }

    pub fn kv_compaction_stats(&self) -> KvCompactionStats {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .compaction_stats()
    }

    pub fn count_chat_tokens(&self, messages: &[ChatMessage]) -> usize {
        let prompt = self.format_chat(messages);
        self.tokenizer
            .encode(&prompt, self.tokenizer.add_bos_token)
            .len()
    }

    fn kv_rope_shift_spec(&self) -> Option<KvRopeShiftSpec> {
        match self.model.config.arch {
            ModelArch::DeepSeekV41 | ModelArch::MiniMaxM3 | ModelArch::Gemma4 => None,
            _ => {
                let raw_rot = self.model.config.frontier.rope_dim;
                let rot_dim = if raw_rot == 0 {
                    self.model.config.head_dim
                } else {
                    raw_rot.min(self.model.config.head_dim)
                };
                Some(KvRopeShiftSpec {
                    rot_dim,
                    rope_offset: self.model.config.frontier.rope_offset,
                    theta: self.model.config.rope_theta,
                    neox: self.model.config.rope_neox,
                })
            }
        }
    }

    pub fn scratch_bytes(&self) -> u64 {
        let scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.byte_len()
    }

    pub fn max_batch(&self) -> usize {
        let scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        scratch.max_batch
    }

    pub fn layer_specs(&self) -> Vec<LayerSpec> {
        self.model.layer_specs()
    }

    pub fn original_n_layers(&self) -> usize {
        self.model.original_n_layers
    }

    pub fn loaded_n_layers(&self) -> usize {
        self.model.config.n_layers
    }

    /// Benchmark a scoped forward pass (`layer`, `partial`, or `full`) at context depth `kv_pos`.
    /// Returns `(pipelined_latency_samples_ms, synced_operator_profile)`.
    pub fn bench_scoped_forward(
        &self,
        tokens: &[u32],
        kv_pos: usize,
        opts: &ScopedForwardOptions,
        warmup_iters: usize,
        iters: usize,
    ) -> Result<(Vec<f64>, ScopedForwardProfile)> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);

        let res = (|| -> Result<(Vec<f64>, ScopedForwardProfile)> {
            kv.ensure_capacity(&self.dev, &mut seq, kv_pos + tokens.len())?;
            let vocab = self.tokenizer.vocab_size().max(1);
            let mut pos = 0usize;
            while pos < kv_pos {
                let chunk_end = (pos + scratch.max_batch).min(kv_pos);
                let chunk: Vec<u32> = (pos..chunk_end)
                    .map(|i| ((i * 7 + 3) % vocab) as u32)
                    .collect();
                self.model.forward_tokens_gpu(
                    &chunk,
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                    false,
                )?;
                pos = chunk_end;
            }
            self.dev.sync()?;

            if !opts.run_embed {
                self.model.seed_residual_from_tokens(tokens, &mut scratch)?;
            }

            let pipe_opts = ScopedForwardOptions {
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
                sync_profile: false,
                capture_layer_hidden: false,
            };

            for _ in 0..warmup_iters {
                self.model.forward_scoped(
                    tokens,
                    &mut kv,
                    &mut seq,
                    kv_pos,
                    &mut scratch,
                    &pipe_opts,
                )?;
                self.dev.sync()?;
                kv.rollback(&mut seq, kv_pos);
            }

            let mut samples = Vec::with_capacity(iters.max(1));
            for _ in 0..iters.max(1) {
                self.dev.sync()?;
                let t0 = Instant::now();
                self.model.forward_scoped(
                    tokens,
                    &mut kv,
                    &mut seq,
                    kv_pos,
                    &mut scratch,
                    &pipe_opts,
                )?;
                self.dev.sync()?;
                samples.push(t0.elapsed().as_secs_f64() * 1000.0);
                kv.rollback(&mut seq, kv_pos);
            }

            let sync_opts = ScopedForwardOptions {
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
                sync_profile: true,
                capture_layer_hidden: false,
            };
            self.dev.reset_launch_count();
            let out = self.model.forward_scoped(
                tokens,
                &mut kv,
                &mut seq,
                kv_pos,
                &mut scratch,
                &sync_opts,
            )?;
            Ok((samples, out.profile))
        })();

        kv.free_sequence(&mut seq);
        res
    }

    /// Capture per-layer hidden activations for `tokens` across the requested scope.
    pub fn capture_scoped_activations(
        &self,
        tokens: &[u32],
        opts: &ScopedForwardOptions,
    ) -> Result<ScopedForwardOutput> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let cap_opts = ScopedForwardOptions {
            layer_indices: opts.layer_indices.clone(),
            run_embed: opts.run_embed,
            run_lm_head: opts.run_lm_head,
            sync_profile: false,
            capture_layer_hidden: true,
        };
        let is_dist = self.model.dist.is_some();
        if is_dist {
            self.broadcast_cmd(&WorkerCommand::ForwardScoped {
                tokens: tokens.to_vec(),
                layer_indices: opts.layer_indices.clone(),
                run_embed: opts.run_embed,
                run_lm_head: opts.run_lm_head,
            })?;
        }
        let res = self
            .model
            .forward_scoped(tokens, &mut kv, &mut seq, 0, &mut scratch, &cap_opts);
        kv.free_sequence(&mut seq);
        if is_dist {
            self.broadcast_cmd(&WorkerCommand::ResetKv)?;
        }
        Ok(res?)
    }

    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let tokens = self.tokenizer.encode(text, self.tokenizer.add_bos_token);
        let tokens = if tokens.is_empty() {
            vec![self.tokenizer.bos_token_id.unwrap_or(0)]
        } else {
            tokens
        };
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let max_len = (kv.config.max_blocks * kv.config.block_size).max(1);
        let chunk = &tokens[..tokens.len().min(scratch.max_batch).min(max_len).max(1)];
        let res = self
            .model
            .forward_embeddings(chunk, &mut kv, &mut seq, &mut scratch);
        kv.free_sequence(&mut seq);
        Ok(res?)
    }

    pub fn profile_decode(&self) -> Result<Option<Gemma4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        // Warm up once at pos=0, then profile pos=1 decode step.
        let res = (|| -> Result<Option<Gemma4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_gemma4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_prefill(&self, n_tokens: usize) -> Result<Option<Gemma4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Gemma4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_gemma4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_qwen4_decode(&self) -> Result<Option<Qwen4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<Qwen4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_qwen4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_qwen4_prefill(&self, n_tokens: usize) -> Result<Option<Qwen4DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Qwen4DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_qwen4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_minimax_m3_decode(&self) -> Result<Option<MiniMaxM3DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<MiniMaxM3DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_minimax_m3_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_minimax_m3_prefill(
        &self,
        n_tokens: usize,
    ) -> Result<Option<MiniMaxM3DecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<MiniMaxM3DecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_minimax_m3_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_hy4_flash_decode(&self) -> Result<Option<Hy4FlashDecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut seq = kv.new_sequence(&self.dev);
        let res = (|| -> Result<Option<Hy4FlashDecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::Forward {
                tokens: vec![1u32],
                start_pos: 0,
                need_logits: false,
                need_argmax: false,
            })?;
            self.model
                .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
            self.broadcast_cmd(&WorkerCommand::ProfileDecode {
                token: 2u32,
                start_pos: 1,
            })?;
            Ok(self
                .model
                .profile_hy4_flash_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn profile_hy4_flash_prefill(
        &self,
        n_tokens: usize,
    ) -> Result<Option<Hy4FlashDecodeProfile>> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let chunk = n_tokens.max(1).min(scratch.max_batch);
        let mut seq = kv.new_sequence(&self.dev);
        let vocab = self.tokenizer.vocab_size().max(1);
        let tokens: Vec<u32> = (0..chunk).map(|i| ((i * 7 + 1) % vocab) as u32).collect();
        let res = (|| -> Result<Option<Hy4FlashDecodeProfile>> {
            self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
                tokens: tokens.clone(),
                start_pos: 0,
            })?;
            Ok(self
                .model
                .profile_hy4_flash_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?)
        })();
        kv.free_sequence(&mut seq);
        let reset_res = self.broadcast_cmd(&WorkerCommand::ResetKv);
        match res {
            Ok(prof) => {
                reset_res?;
                Ok(prof)
            }
            Err(err) => Err(err),
        }
    }

    pub fn ssd_offload_stats(&self) -> Option<SsdOffloadStats> {
        self.model.weights.ssd_offload_stats()
    }

    pub fn kv_offload_stats(&self) -> KvOffloadStats {
        self.kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .offload_stats()
    }

    pub(crate) fn try_reuse_prefix(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut dubu_kv::SequenceKv,
        prompt_ids: &[u32],
        allow_prefix_cache: bool,
    ) -> Result<usize> {
        if !allow_prefix_cache || prompt_ids.is_empty() {
            kv.ensure_capacity(&self.dev, seq, prompt_ids.len().max(1))?;
            return Ok(0);
        }
        if self.model.config.arch == ModelArch::Qwen4 {
            let kv_reused = kv.prepare_for_tokens_with_recurrent(&self.dev, seq, prompt_ids)?;
            let matched = if kv_reused > 0 {
                let mut cache = self
                    .qwen4_prefix_cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let best_pos = cache
                    .iter()
                    .enumerate()
                    .filter(|(_, snap)| {
                        snap.prefix_tokens < prompt_ids.len()
                            && snap.prefix_hashes.len() <= seq.prefix_hashes.len()
                            && seq.prefix_hashes[..snap.prefix_hashes.len()]
                                == snap.prefix_hashes[..]
                    })
                    .max_by_key(|(_, snap)| snap.prefix_tokens)
                    .map(|(i, _)| i);
                best_pos.map(|idx| {
                    let snap = cache.remove(idx).expect("checked index");
                    let blocks = snap.prefix_tokens;
                    if blocks < kv_reused {
                        kv.rollback(seq, blocks);
                    }
                    for &(k, ref data) in &snap.conv_states {
                        seq.conv_states.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.ssm_states {
                        seq.ssm_states.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.indexer_k_raw {
                        seq.indexer_k_raw.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, ref data) in &snap.indexer_k_pool {
                        seq.indexer_k_pool.insert(k, self.dev.create_f32(data));
                    }
                    for &(k, v) in &snap.indexer_k_pooled_blocks {
                        seq.indexer_k_pooled_blocks.insert(k, v);
                    }
                    cache.push_back(snap);
                    blocks
                })
            } else {
                None
            };
            return match matched {
                Some(tokens) => Ok(tokens),
                None => {
                    if kv_reused > 0 {
                        kv.rollback(seq, 0);
                    }
                    kv.ensure_capacity(&self.dev, seq, prompt_ids.len())?;
                    Ok(0)
                }
            };
        }
        Ok(kv.prepare_for_tokens(&self.dev, seq, prompt_ids)?)
    }

    pub(crate) fn save_qwen4_prefix_snapshot(
        &self,
        kv: &mut PagedKvCache,
        seq: &mut dubu_kv::SequenceKv,
        tokens: &[u32],
        snap_tokens: usize,
        pinned: bool,
    ) -> Result<()> {
        kv.commit_prefix_blocks(seq, &tokens[..snap_tokens]);
        let snap_bufs = |map: &std::collections::HashMap<usize, dubu_kernels::GpuBuffer>| -> Result<Vec<(usize, Vec<f32>)>> {
            let mut out = Vec::with_capacity(map.len());
            for (&k, buf) in map {
                out.push((k, self.dev.read_f32(buf)?));
            }
            Ok(out)
        };
        let pooled_blocks: Vec<(usize, usize)> = seq
            .indexer_k_pooled_blocks
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        let snap = Qwen4PrefixSnapshot {
            prefix_hashes: seq.prefix_hashes.clone(),
            prefix_tokens: snap_tokens,
            pinned,
            conv_states: snap_bufs(&seq.conv_states)?,
            ssm_states: snap_bufs(&seq.ssm_states)?,
            indexer_k_raw: snap_bufs(&seq.indexer_k_raw)?,
            indexer_k_pool: snap_bufs(&seq.indexer_k_pool)?,
            indexer_k_pooled_blocks: pooled_blocks,
        };
        let mut cache = self
            .qwen4_prefix_cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(existing) = cache
            .iter()
            .position(|s| s.prefix_hashes == snap.prefix_hashes)
        {
            cache.remove(existing);
        }
        while cache.len() >= 3 {
            if let Some(evict_idx) = cache.iter().position(|s| !s.pinned) {
                cache.remove(evict_idx);
            } else {
                cache.pop_front();
            }
        }
        cache.push_back(snap);
        Ok(())
    }

    pub(crate) fn sample_next_token(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        self.sample_next(scratch, params, rng)
    }

    fn sample_next(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        if !params.temperature.is_finite() || params.temperature <= 0.0 {
            return Ok(self.model.argmax_next_token(scratch)?);
        }
        // In distributed TP/PP mode, workers received `need_logits: true` and unconditionally
        // enter `model.read_logits`; rank 0 must match that collective call instead of taking
        // single-rank Gumbel or top-candidate fast paths.
        if self.model.dist.is_none() {
            if params.top_k == 0
                && params.top_p >= 1.0
                && let Some(tok) = self.model.sample_gumbel_next_token(
                    scratch,
                    params.temperature,
                    rng.next_u32(),
                )?
            {
                return Ok(tok);
            }
            let window = 16.0 * params.temperature.max(1e-5);
            if let Some(mut pairs) = self.model.filter_top_candidates(scratch, window)?
                && (params.top_k == 0 || pairs.len() >= params.top_k)
            {
                return Ok(sample_top_k_p_pairs(
                    &mut pairs,
                    params.temperature,
                    params.top_k,
                    params.top_p,
                    rng,
                ));
            }
        }
        let logits = self.model.read_logits(scratch)?;
        Ok(sample_top_k_p(
            &logits,
            params.temperature,
            params.top_k,
            params.top_p,
            rng,
        ))
    }
}

/// Multi-order Prompt Lookup Decoding (PLD++): tries decreasing suffix lengths (`8, 6, 4, 3, 2`)
/// prioritizing longer, more-recent context matches with adaptive draft horizon up to `max_draft`.
fn ngram_draft_smart(tokens: &[u32], max_draft: usize) -> Option<Vec<u32>> {
    let max_draft = max_draft.clamp(1, 6);
    for &n in &[8usize, 6, 4, 3, 2] {
        if tokens.len() < n + 2 {
            continue;
        }
        let pat = &tokens[tokens.len() - n..];
        let k = match n {
            8 | 6 => max_draft,
            4 => max_draft.min(5),
            3 => max_draft.min(4),
            _ => max_draft.min(3),
        };
        for i in (0..tokens.len() - n - 1).rev() {
            if &tokens[i..i + n] == pat {
                let end = (i + n + k).min(tokens.len() - 1);
                if end > i + n {
                    return Some(tokens[i + n..end].to_vec());
                }
            }
        }
    }
    None
}

pub struct LcgRng(u64);

impl LcgRng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }

    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
}

pub fn sample_top_k_p_pairs(
    pairs: &mut [(u32, f32)],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut LcgRng,
) -> u32 {
    if pairs.is_empty() {
        return 0;
    }
    // Any +Inf logit dominates all finite logits without Inf - Inf = NaN.
    if let Some(&(pos_inf_id, _)) = pairs
        .iter()
        .filter(|(_, v)| v.is_infinite() && v.is_sign_positive())
        .min_by_key(|(id, _)| *id)
    {
        return pos_inf_id;
    }
    // Partition finite entries in-place so NaN and -Inf never win via total_cmp, without full-vocab Vec copy.
    let mut n_finite = 0usize;
    for idx in 0..pairs.len() {
        if pairs[idx].1.is_finite() {
            if idx != n_finite {
                pairs.swap(idx, n_finite);
            }
            n_finite += 1;
        }
    }
    if n_finite == 0 {
        return pairs[0].0;
    }
    let finite = &mut pairs[..n_finite];
    if top_k > 0 && top_k < finite.len() {
        finite.select_nth_unstable_by(top_k - 1, |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
    }
    let kept_len = if top_k > 0 {
        top_k.min(finite.len())
    } else {
        finite.len()
    };
    let kept = &mut finite[..kept_len];
    kept.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let eff_temp = if temp.is_finite() {
        temp.max(1e-5)
    } else {
        1.0
    };
    let inv_t = 1.0 / eff_temp;
    let mx = kept[0].1;
    // Subtract mx BEFORE scaling by inv_t so huge logits * large inv_t never overflow to Inf/NaN.
    let mut probs: Vec<(u32, f32)> = kept
        .iter()
        .map(|&(i, v)| (i, ((v - mx) * inv_t).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return kept[0].0;
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let eff_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= eff_top_p {
            cutoff = idx + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));
    let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let r = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    probs[0].0
}

pub fn sample_top_k_p(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut LcgRng,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    if let Some((pos_inf_id, _)) = logits
        .iter()
        .enumerate()
        .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
    {
        return pos_inf_id as u32;
    }
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .filter(|&(_, v)| v.is_finite())
        .map(|(i, &v)| (i as u32, v))
        .collect();
    if pairs.is_empty() {
        return 0;
    }
    sample_top_k_p_pairs(&mut pairs, temp, top_k, top_p, rng)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_gguf::{GgmlType, GgufValue, GgufWriter};
    use dubu_kernels::BackendPreference;

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    #[test]
    fn engine_loads_and_generates_synthetic_frontier_model() {
        let h = 16usize;
        let vocab = 16usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let dense_inter = 8usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "minimax-m3");
        w.add_u32("minimax-m3.block_count", 1);
        w.add_u32("minimax-m3.embedding_length", h as u32);
        w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
        w.add_u32("minimax-m3.leading_dense_block_count", 1);
        w.add_u32("minimax-m3.attention.head_count", nh as u32);
        w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
        w.add_u32("minimax-m3.attention.key_length", hd as u32);
        w.add_u32("minimax-m3.rope.dimension_count", 8);
        w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
        w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == 15 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", 15);

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     cols: usize,
                     rows: usize,
                     seed: usize| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i + seed * 7) % 13) as f32 - 6.0) * 0.03)
                .collect();
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };

        add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
        add_m(&mut tensors, "output.weight", h, vocab, 2);
        add_v(&mut tensors, "output_norm.weight", h);
        add_v(&mut tensors, "blk.0.attn_norm.weight", h);
        add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
        add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
        add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
        add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
        add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
        add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
        add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
        add_m(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
        add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
        add_m(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_frontier_e2e_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 32,
            kv_dtype: KvDType::F16,
            max_batch: 8,
            ..EngineConfig::default()
        };
        let engine = Engine::load(dev, &path, cfg).unwrap();
        let _ = std::fs::remove_file(&path);

        let (tokens, stats) = engine
            .generate_tokens(
                &[0, 1, 2],
                &GenerateParams {
                    max_tokens: 3,
                    temperature: 0.0,
                    top_k: 8,
                    top_p: 1.0,
                    seed: 42,
                    stop_tokens: Vec::new(),
                    speculative_ngram: false,
                    speculative_mtp: false,
                    speculative_self_draft: false,
                    speculative_draft_k: 0,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();

        assert!(!tokens.is_empty());
        assert_eq!(stats.prompt_tokens, 3);

        // Multi-token n-gram speculative decode must match greedy non-speculative tokens identically
        let (base_toks, _) = engine
            .generate_tokens(
                &[0, 1, 2, 0, 1, 2],
                &GenerateParams {
                    max_tokens: 16,
                    temperature: 0.0,
                    speculative_ngram: false,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        let (spec_toks, _) = engine
            .generate_tokens(
                &[0, 1, 2, 0, 1, 2],
                &GenerateParams {
                    max_tokens: 16,
                    temperature: 0.0,
                    speculative_ngram: true,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(spec_toks, base_toks);
    }

    #[test]
    fn speculative_ngram_and_mtp_match_standard_greedy_and_prefix_cache() {
        let h = 32usize;
        let vocab = 16usize;
        let hc = 2usize;
        let nkh = 1usize;
        let nvh = 2usize;
        let dk = 16usize;
        let dv = 16usize;
        let d_conv = 4usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let n_exp = 4usize;
        let e_inter = 16usize;
        let s_inter = 16usize;
        let key_dim = nkh * dk;
        let val_dim = nvh * dv;
        let conv_ch = key_dim * 2 + val_dim;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen4");
        w.add_u32("qwen4.block_count", 3);
        w.add_u32("qwen4.embedding_length", h as u32);
        w.add_u32("qwen4.feed_forward_length", e_inter as u32);
        w.add_u32("qwen4.expert_feed_forward_length", e_inter as u32);
        w.add_u32("qwen4.expert_shared_feed_forward_length", s_inter as u32);
        w.add_u32("qwen4.expert_count", n_exp as u32);
        w.add_u32("qwen4.expert_used_count", 2);
        w.add_u32("qwen4.attention.head_count", nh as u32);
        w.add_u32("qwen4.attention.head_count_kv", nkv as u32);
        w.add_u32("qwen4.attention.key_length", hd as u32);
        w.add_u32("qwen4.rope.dimension_count", 8);
        w.add_f32("qwen4.rope.freq_base", 10_000.0);
        w.add_f32("qwen4.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_u32("qwen4.ssm.conv_kernel", d_conv as u32);
        w.add_u32("qwen4.ssm.state_size", dk as u32);
        w.add_u32("qwen4.ssm.group_count", nkh as u32);
        w.add_u32("qwen4.ssm.time_step_rank", nvh as u32);
        w.add_u32("qwen4.ssm.inner_size", val_dim as u32);
        w.add_u32("qwen4.full_attention_interval", 2);
        w.add_u32("qwen4.dsv4.hc_mult", hc as u32);
        w.add_u32("qwen4.qsa_compress_ratio", 4);
        w.add_u32("qwen4.qsa_top_k", 16);
        w.add_u32("qwen4.qsa_indexer_heads", 1);
        w.add_u32("qwen4.qsa_indexer_dim", 16);
        w.add_u32("qwen4.nextn_predict_layers", 1);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut seed_ctr = 17u64;
        let mut next_data = |len: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed_ctr = seed_ctr
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((seed_ctr >> 33) as f32) / (u32::MAX as f32) - 0.5;
                v.push(x * scale);
            }
            v
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                     name: &str,
                     cols: usize,
                     rows: usize,
                     sc: f32| {
            let d = next_data(cols * rows, sc);
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&d)));
        };
        let add_3d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                      next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                      name: &str,
                      cols: usize,
                      rows: usize,
                      depth: usize,
                      sc: f32| {
            let d = next_data(cols * rows * depth, sc);
            ts.push((name.to_owned(), vec![cols, rows, depth], f32_bytes(&d)));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                     name: &str,
                     len: usize,
                     one: bool| {
            let d = if one {
                vec![1.0f32; len]
            } else {
                next_data(len, 0.2)
            };
            ts.push((name.to_owned(), vec![len], f32_bytes(&d)));
        };

        let hc_rank = 16usize;
        add_m(
            &mut tensors,
            &mut next_data,
            "token_embd.weight",
            h,
            vocab,
            0.3,
        );
        add_m(&mut tensors, &mut next_data, "output.weight", h, vocab, 0.3);
        add_v(&mut tensors, &mut next_data, "hc_head_norm.weight", h, true);
        add_m(
            &mut tensors,
            &mut next_data,
            "hc_head_down.weight",
            hc * h,
            hc_rank,
            0.2,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "hc_head_up.weight",
            hc_rank,
            hc,
            0.2,
        );

        let add_hc = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                      next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                      prefix: &str| {
            add_v(ts, next_data, &format!("{prefix}_norm.weight"), h, true);
            add_m(
                ts,
                next_data,
                &format!("{prefix}_down.weight"),
                hc * h,
                hc_rank,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("{prefix}_up.weight"),
                hc_rank,
                hc,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("{prefix}_inject.weight"),
                hc * h,
                hc,
                0.2,
            );
        };
        let add_moe = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                       next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                       l: usize| {
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                h,
                n_exp,
                0.2,
            );
            add_3d(
                ts,
                next_data,
                &format!("blk.{l}.ffn_gate_exps.weight"),
                h,
                e_inter,
                n_exp,
                0.2,
            );
            add_3d(
                ts,
                next_data,
                &format!("blk.{l}.ffn_up_exps.weight"),
                h,
                e_inter,
                n_exp,
                0.2,
            );
            add_3d(
                ts,
                next_data,
                &format!("blk.{l}.ffn_down_exps.weight"),
                e_inter,
                h,
                n_exp,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.ffn_gate_shexp.weight"),
                h,
                s_inter,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.ffn_up_shexp.weight"),
                h,
                s_inter,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.ffn_down_shexp.weight"),
                s_inter,
                h,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                h,
                1,
                0.2,
            );
        };
        let add_qsa = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                       next_data: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                       l: usize| {
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.attn_q.weight"),
                h,
                nh * hd * 2,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.attn_k.weight"),
                h,
                nkv * hd,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                0.2,
            );
            add_m(
                ts,
                next_data,
                &format!("blk.{l}.attn_output.weight"),
                nh * hd,
                h,
                0.2,
            );
            add_v(
                ts,
                next_data,
                &format!("blk.{l}.attn_q_norm.weight"),
                hd,
                true,
            );
            add_v(
                ts,
                next_data,
                &format!("blk.{l}.attn_k_norm.weight"),
                hd,
                true,
            );
        };

        // Layer 0: Gated DeltaNet
        add_hc(&mut tensors, &mut next_data, "blk.0.hc_attn");
        add_hc(&mut tensors, &mut next_data, "blk.0.hc_ffn");
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.0.attn_qkv.weight",
            h,
            conv_ch,
            0.2,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.0.attn_gate.weight",
            h,
            val_dim,
            0.2,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_beta.weight",
            h,
            nvh,
            0.2,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_alpha.weight",
            h,
            nvh,
            0.2,
        );
        add_v(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_dt.bias",
            nvh,
            false,
        );
        add_v(&mut tensors, &mut next_data, "blk.0.ssm_a", nvh, true);
        add_v(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_conv1d.weight",
            d_conv * conv_ch,
            false,
        );
        add_v(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_norm.weight",
            dv,
            true,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.0.ssm_out.weight",
            val_dim,
            h,
            0.2,
        );
        add_moe(&mut tensors, &mut next_data, 0);

        // Layer 1: QSA
        add_hc(&mut tensors, &mut next_data, "blk.1.hc_attn");
        add_hc(&mut tensors, &mut next_data, "blk.1.hc_ffn");
        add_qsa(&mut tensors, &mut next_data, 1);
        add_moe(&mut tensors, &mut next_data, 1);

        // Layer 2: Embedded MTP head
        add_v(
            &mut tensors,
            &mut next_data,
            "blk.2.nextn.enorm.weight",
            h,
            true,
        );
        add_v(
            &mut tensors,
            &mut next_data,
            "blk.2.nextn.hnorm.weight",
            h,
            true,
        );
        add_m(
            &mut tensors,
            &mut next_data,
            "blk.2.nextn.eh_proj.weight",
            2 * h,
            h,
            0.2,
        );
        add_hc(&mut tensors, &mut next_data, "blk.2.hc_attn");
        add_qsa(&mut tensors, &mut next_data, 2);
        add_hc(&mut tensors, &mut next_data, "blk.2.hc_ffn");
        add_moe(&mut tensors, &mut next_data, 2);

        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_qwen4_spec_test_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            max_batch: 16,
            ..EngineConfig::default()
        };
        let engine = Engine::load(dev, &path, cfg).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(engine.model.has_mtp());

        // Use a > 16 token prompt so block boundary (bs=16) exercises hybrid recurrent prefix cache!
        let prompt: Vec<u32> = (1..=18).map(|i| (i % 14 + 1) as u32).collect();
        let base_params = GenerateParams {
            max_tokens: 10,
            temperature: 0.0,
            ..GenerateParams::default()
        };
        let (base_toks, base_stats) = engine
            .generate_tokens_isolated(&prompt, &base_params, None)
            .unwrap();
        assert_eq!(base_toks.len(), 10);
        assert_eq!(base_stats.prefix_reused_tokens, 0);

        let (ngram_toks, ngram_stats) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    speculative_ngram: true,
                    speculative_draft_k: 2,
                    ..base_params.clone()
                },
                None,
            )
            .unwrap();
        assert_eq!(ngram_toks, base_toks, "ngram speculative greedy mismatch");
        assert!(ngram_stats.draft_proposed_tokens > 0);

        for k in [1usize, 2usize] {
            let (mtp_toks, mtp_stats) = engine
                .generate_tokens_isolated(
                    &prompt,
                    &GenerateParams {
                        speculative_mtp: true,
                        speculative_draft_k: k,
                        ..base_params.clone()
                    },
                    None,
                )
                .unwrap();
            assert_eq!(
                mtp_toks, base_toks,
                "mtp speculative greedy mismatch for k={k}"
            );
            assert!(mtp_stats.draft_proposed_tokens > 0);
        }

        // Turn 1 + Turn 2 hybrid recurrent prefix cache reuse: must match fresh run bit-for-bit!
        let (turn1, _) = engine.generate_tokens(&prompt, &base_params, None).unwrap();
        assert_eq!(turn1, base_toks);
        let (turn2, st2) = engine.generate_tokens(&prompt, &base_params, None).unwrap();
        assert_eq!(turn2, base_toks, "hybrid prefix cache greedy mismatch");
        assert_eq!(st2.prefix_reused_tokens, 16);
    }

    #[test]
    fn cancellation_and_batched_greedy_decode_work_and_match() {
        let h = 32usize;
        let vocab = 16usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let inter = 32usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "llama");
        w.add_u32("llama.block_count", 2);
        w.add_u32("llama.embedding_length", h as u32);
        w.add_u32("llama.feed_forward_length", inter as u32);
        w.add_u32("llama.attention.head_count", nh as u32);
        w.add_u32("llama.attention.head_count_kv", nkv as u32);
        w.add_u32("llama.attention.key_length", hd as u32);
        w.add_u32("llama.rope.dimension_count", hd as u32);
        w.add_f32("llama.rope.freq_base", 10_000.0);
        w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut seed_ctr = 31u64;
        let mut next_data = |len: usize, scale: f32| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed_ctr = seed_ctr
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let x = ((seed_ctr >> 33) as f32) / (u32::MAX as f32) - 0.5;
                v.push(x * scale);
            }
            v
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     nd: &mut dyn FnMut(usize, f32) -> Vec<f32>,
                     name: &str,
                     cols: usize,
                     rows: usize| {
            let d = nd(cols * rows, 0.25);
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&d)));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };

        add_m(&mut tensors, &mut next_data, "token_embd.weight", h, vocab);
        add_m(&mut tensors, &mut next_data, "output.weight", h, vocab);
        add_v(&mut tensors, "output_norm.weight", h);
        for l in 0..2 {
            add_v(&mut tensors, &format!("blk.{l}.attn_norm.weight"), h);
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.attn_q.weight"),
                h,
                nh * hd,
            );
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.attn_k.weight"),
                h,
                nkv * hd,
            );
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
            );
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.attn_output.weight"),
                nh * hd,
                h,
            );
            add_v(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), h);
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.ffn_gate.weight"),
                h,
                inter,
            );
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.ffn_up.weight"),
                h,
                inter,
            );
            add_m(
                &mut tensors,
                &mut next_data,
                &format!("blk.{l}.ffn_down.weight"),
                inter,
                h,
            );
        }
        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_batch_cancel_test_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 128,
            kv_dtype: KvDType::F16,
            max_batch: 16,
            ..EngineConfig::default()
        };
        let engine = Engine::load(dev, &path, cfg).unwrap();
        let _ = std::fs::remove_file(&path);

        // 1. Pre-cancelled & dropped-stream SSE cancellation frees all KV blocks.
        let cancel_flag = Arc::new(AtomicBool::new(true));
        let (cancelled_toks, _) = engine
            .generate_tokens_cancellable(
                &[1, 2, 3, 4],
                &GenerateParams {
                    max_tokens: 16,
                    ..GenerateParams::default()
                },
                None,
                Some(cancel_flag),
            )
            .unwrap();
        assert!(cancelled_toks.is_empty());
        assert_eq!(engine.kv_used_blocks(), 0);

        let (tx_drop, rx_drop) = mpsc::unbounded_channel();
        drop(rx_drop);
        let (dropped_toks, _) = engine
            .generate_tokens_cancellable(
                &[1, 2, 3, 4],
                &GenerateParams {
                    max_tokens: 16,
                    ..GenerateParams::default()
                },
                Some(tx_drop),
                None,
            )
            .unwrap();
        assert!(dropped_toks.is_empty());
        assert_eq!(engine.kv_used_blocks(), 0);

        // 2. Multi-slot batched greedy decode across prompts of varying lengths (3, 5, 7)
        // must match individual isolated greedy runs bit-for-bit!
        let prompts = vec![
            vec![1u32, 2, 3],
            vec![4u32, 5, 6, 7, 8],
            vec![2u32, 9, 4, 11, 6, 3, 12],
        ];
        let max_tok = 6usize;
        let single_params = GenerateParams {
            max_tokens: max_tok,
            temperature: 0.0,
            ..GenerateParams::default()
        };
        let expected: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| {
                engine
                    .generate_tokens_isolated(p, &single_params, None)
                    .unwrap()
                    .0
            })
            .collect();
        let (batched, bst) = engine.generate_batch_greedy(&prompts, max_tok).unwrap();
        assert_eq!(bst.slots, 3);
        assert_eq!(batched, expected);
        assert_eq!(engine.kv_used_blocks(), 0);
    }

    #[test]
    fn engine_inproc_tp2_speculative_and_prefix_parity() {
        let h = 64usize;
        let vocab = 32usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 128usize;
        let dense_inter = 32usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "minimax-m3");
        w.add_u32("minimax-m3.block_count", 1);
        w.add_u32("minimax-m3.embedding_length", h as u32);
        w.add_u32("minimax-m3.feed_forward_length", dense_inter as u32);
        w.add_u32("minimax-m3.leading_dense_block_count", 1);
        w.add_u32("minimax-m3.attention.head_count", nh as u32);
        w.add_u32("minimax-m3.attention.head_count_kv", nkv as u32);
        w.add_u32("minimax-m3.attention.key_length", hd as u32);
        w.add_u32("minimax-m3.rope.dimension_count", 64);
        w.add_f32("minimax-m3.rope.freq_base", 10_000.0);
        w.add_f32("minimax-m3.attention.layer_norm_rms_epsilon", 1e-6);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     cols: usize,
                     rows: usize,
                     seed: usize| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 3 + seed * 7) % 19) as f32 - 9.0) * 0.025)
                .collect();
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };
        add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
        add_m(&mut tensors, "output.weight", h, vocab, 2);
        add_v(&mut tensors, "output_norm.weight", h);
        add_v(&mut tensors, "blk.0.attn_norm.weight", h);
        add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
        add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
        add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
        add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
        add_v(&mut tensors, "blk.0.attn_q_norm.weight", hd);
        add_v(&mut tensors, "blk.0.attn_k_norm.weight", hd);
        add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
        add_m(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
        add_m(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
        add_m(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);
        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_tp2_spec_prefix_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
        let c0: Arc<dyn CommBackend> = world.remove(0);
        let c1: Arc<dyn CommBackend> = world.remove(0);
        let make_cfg = || EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 128,
            kv_dtype: KvDType::Q4H,
            max_batch: 16,
            ..EngineConfig::default()
        };
        let path_w = path.clone();
        let worker_handle = std::thread::spawn(move || {
            let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
            let eng1 = Engine::load_with_comm(
                dev1,
                &path_w,
                make_cfg(),
                Some(c1),
                ParallelMode::TensorParallel,
                None,
            )
            .unwrap();
            eng1.run_worker_loop().unwrap();
        });

        let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let eng0 = Engine::load_with_comm(
            dev0,
            &path,
            make_cfg(),
            Some(c0),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap();

        // Prompt length >= KV block_size (16+) with repeated 4-gram pattern to trigger both
        // cross-request prefix reuse and PLD++ speculative decoding across TP=2 ranks.
        let mut prompt: Vec<u32> = (1..=20).map(|i| (i % 8) + 1).collect();
        prompt.extend_from_slice(&[1, 2, 3, 4]);

        let (base_toks, base_st) = eng0
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 12,
                    temperature: 0.0,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(base_st.prefix_reused_tokens, 0);

        let (spec_toks, _spec_st) = eng0
            .generate_tokens(
                &prompt,
                &GenerateParams {
                    max_tokens: 12,
                    temperature: 0.0,
                    speculative_ngram: true,
                    speculative_draft_k: 4,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(spec_toks, base_toks, "TP=2 PLD++ greedy mismatch");

        let (cached_toks, cached_st) = eng0
            .generate_tokens(
                &prompt,
                &GenerateParams {
                    max_tokens: 12,
                    temperature: 0.0,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert!(
            cached_st.prefix_reused_tokens > 0,
            "expected TP=2 prefix cache reuse > 0, got {}",
            cached_st.prefix_reused_tokens
        );
        assert_eq!(cached_toks, base_toks, "TP=2 prefix-cached greedy mismatch");

        eng0.shutdown_workers().unwrap();
        worker_handle.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn engine_inproc_tp2_hy4_flash_mtp_parity() {
        let h = 64usize;
        let vocab = 32usize;
        let nh = 4usize;
        let q_lora = 32usize;
        let kv_lora = 32usize;
        let rdim = 32usize;
        let abs_dim = kv_lora + rdim;
        let key_mla = 48usize;
        let qk_nope = key_mla - rdim;
        let v_mla = 16usize;
        let hc = 2usize;
        let dense_inter = 32usize;
        let latent = 32usize;
        let d_ff_exp = 64usize;
        let n_exp = 4usize;
        let k_used = 2usize;
        let shexp_inter = 32usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "hy_v4_flash");
        w.add_u32("hy_v4_flash.block_count", 2);
        w.add_u32("hy_v4_flash.context_length", 128);
        w.add_u32("hy_v4_flash.embedding_length", h as u32);
        w.add_u32("hy_v4_flash.feed_forward_length", dense_inter as u32);
        w.add_u32("hy_v4_flash.leading_dense_block_count", 1);
        w.add_kv(
            "hy_v4_flash.attention.head_count",
            GgufValue::Array(vec![GgufValue::U32(nh as u32), GgufValue::U32(nh as u32)]),
        );
        w.add_u32("hy_v4_flash.attention.head_count_kv", 1);
        w.add_u32("hy_v4_flash.attention.q_lora_rank", q_lora as u32);
        w.add_u32("hy_v4_flash.attention.kv_lora_rank", kv_lora as u32);
        w.add_u32("hy_v4_flash.attention.key_length", abs_dim as u32);
        w.add_u32("hy_v4_flash.attention.value_length", kv_lora as u32);
        w.add_u32("hy_v4_flash.attention.key_length_mla", key_mla as u32);
        w.add_u32("hy_v4_flash.attention.value_length_mla", v_mla as u32);
        w.add_u32("hy_v4_flash.rope.dimension_count", rdim as u32);
        w.add_f32("hy_v4_flash.rope.freq_base", 1_000_000.0);
        w.add_f32("hy_v4_flash.rope.freq_base_swa", 10_000.0);
        w.add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_u32("hy_v4_flash.attention.sliding_window", 16);
        w.add_kv(
            "hy_v4_flash.attention.sliding_window_pattern",
            GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(false)]),
        );
        w.add_u32("hy_v4_flash.attention.indexer.head_count", 2);
        w.add_u32("hy_v4_flash.attention.indexer.key_length", 48);
        w.add_u32("hy_v4_flash.attention.indexer.top_k", 4);
        w.add_u32("hy_v4_flash.attention.indexer.kpool", 4);
        w.add_kv(
            "hy_v4_flash.attention.indexer.kpool_select_tail",
            GgufValue::Bool(true),
        );
        w.add_kv(
            "hy_v4_flash.attention.indexer.types",
            GgufValue::Array(vec![GgufValue::Bool(false), GgufValue::Bool(false)]),
        );
        w.add_u32("hy_v4_flash.hyper_connection.count", hc as u32);
        w.add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-6);
        w.add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0);
        w.add_u32("hy_v4_flash.expert_count", n_exp as u32);
        w.add_u32("hy_v4_flash.expert_used_count", k_used as u32);
        w.add_u32("hy_v4_flash.expert_feed_forward_length", d_ff_exp as u32);
        w.add_u32("hy_v4_flash.expert_latent_length", latent as u32);
        w.add_u32("hy_v4_flash.expert_shared_count", 1);
        w.add_u32(
            "hy_v4_flash.expert_shared_feed_forward_length",
            shexp_inter as u32,
        );
        w.add_f32("hy_v4_flash.expert_weights_scale", 2.0);
        w.add_kv("hy_v4_flash.expert_weights_norm", GgufValue::Bool(true));
        w.add_u32("hy_v4_flash.expert_gating_func", 2);
        w.add_f32("hy_v4_flash.swiglu_clamp_exp", 0.5);
        w.add_kv("hy_v4_flash.ple.layers", GgufValue::Array(Vec::new()));

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut q8_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_d = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     dims: Vec<usize>,
                     seed: usize| {
            let elems: usize = dims.iter().product();
            let data: Vec<f32> = (0..elems)
                .map(|i| (((i * 5 + seed * 11) % 23) as f32 - 11.0) * 0.025)
                .collect();
            ts.push((name.to_owned(), dims, f32_bytes(&data)));
        };
        let add_3d_q8 = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                         name: &str,
                         cols: usize,
                         rows: usize,
                         slices: usize,
                         seed: usize| {
            let mut raw = Vec::new();
            for s_i in 0..slices {
                for r_i in 0..rows {
                    let row: Vec<f32> = (0..cols)
                        .map(|c_i| {
                            ((((s_i * rows + r_i) * cols + c_i) * 5 + seed * 11) % 23) as f32 - 11.0
                        })
                        .map(|v| v * 0.025)
                        .collect();
                    raw.extend_from_slice(&dubu_core::quant::quantize_q8_0_row(&row).unwrap());
                }
            }
            ts.push((name.to_owned(), vec![cols, rows, slices], raw));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };

        add_d(&mut tensors, "token_embd.weight", vec![h, vocab], 1);
        add_d(&mut tensors, "output.weight", vec![h, vocab], 2);
        add_v(&mut tensors, "output_norm.weight", h);
        add_d(&mut tensors, "output_hc_fn.weight", vec![hc * h, hc], 3);
        add_d(&mut tensors, "output_hc_base.weight", vec![hc], 4);
        add_v(&mut tensors, "output_hc_scale.weight", 1);

        for l in 0..2usize {
            let pfx = format!("blk.{l}");
            let is_nextn = l == 1;
            let s = 10 + l * 30;
            if !is_nextn {
                add_d(
                    &mut tensors,
                    &format!("{pfx}.hc_attn_fn.weight"),
                    vec![hc * h, 2 * hc],
                    s,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.hc_attn_base.weight"),
                    vec![2 * hc],
                    s + 1,
                );
                add_v(&mut tensors, &format!("{pfx}.hc_attn_scale.weight"), 2);
                add_d(
                    &mut tensors,
                    &format!("{pfx}.hc_ffn_fn.weight"),
                    vec![hc * h, 2 * hc],
                    s + 2,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.hc_ffn_base.weight"),
                    vec![2 * hc],
                    s + 3,
                );
                add_v(&mut tensors, &format!("{pfx}.hc_ffn_scale.weight"), 2);
            } else {
                add_v(&mut tensors, &format!("{pfx}.nextn.enorm.weight"), h);
                add_v(&mut tensors, &format!("{pfx}.nextn.hnorm.weight"), h);
                add_d(
                    &mut tensors,
                    &format!("{pfx}.nextn.eh_proj.weight"),
                    vec![2 * h, h],
                    s + 4,
                );
                add_v(
                    &mut tensors,
                    &format!("{pfx}.nextn.shared_head_norm.weight"),
                    h,
                );
            }
            add_v(&mut tensors, &format!("{pfx}.attn_norm.weight"), h);
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_sinks.weight"),
                vec![nh],
                s + 5,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_q_a.weight"),
                vec![h, q_lora],
                s + 6,
            );
            add_v(&mut tensors, &format!("{pfx}.attn_q_a_norm.weight"), q_lora);
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_q_b.weight"),
                vec![q_lora, nh * key_mla],
                s + 7,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_kv_a_mqa.weight"),
                vec![h, abs_dim],
                s + 8,
            );
            add_v(
                &mut tensors,
                &format!("{pfx}.attn_kv_a_norm.weight"),
                kv_lora,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_k_b.weight"),
                vec![qk_nope, kv_lora, nh],
                s + 9,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_v_b.weight"),
                vec![kv_lora, v_mla, nh],
                s + 10,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_output.weight"),
                vec![nh * v_mla, h],
                s + 11,
            );
            add_d(
                &mut tensors,
                &format!("{pfx}.attn_gate.weight"),
                vec![h, nh * v_mla],
                s + 12,
            );
            add_v(
                &mut tensors,
                &format!("{pfx}.post_attention_norm.weight"),
                h,
            );
            if is_nextn {
                let idx_h = 2usize;
                let idx_d = 48usize;
                let kpool = 4usize;
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer.attn_k.weight"),
                    vec![h, idx_d],
                    s + 26,
                );
                add_v(&mut tensors, &format!("{pfx}.indexer.k_norm.weight"), idx_d);
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer_compressor_value.weight"),
                    vec![idx_d, idx_d],
                    s + 27,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer_compressor_gate.weight"),
                    vec![idx_d, idx_d],
                    s + 28,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer_compressor_ape.weight"),
                    vec![kpool * idx_d],
                    s + 29,
                );
                add_v(
                    &mut tensors,
                    &format!("{pfx}.indexer_compressor_norm.weight"),
                    idx_d,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer.attn_q_b.weight"),
                    vec![q_lora, idx_h * idx_d],
                    s + 30,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.indexer.proj.weight"),
                    vec![h, idx_h],
                    s + 31,
                );
            }
            add_v(&mut tensors, &format!("{pfx}.ffn_norm.weight"), h);
            add_v(&mut tensors, &format!("{pfx}.post_ffw_norm.weight"), h);
            if !is_nextn {
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_gate.weight"),
                    vec![h, dense_inter],
                    s + 13,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_up.weight"),
                    vec![h, dense_inter],
                    s + 14,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_down.weight"),
                    vec![dense_inter, h],
                    s + 15,
                );
            } else {
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_gate_inp.weight"),
                    vec![h, n_exp],
                    s + 16,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.exp_probs_b.bias"),
                    vec![n_exp],
                    s + 17,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_routed_down.weight"),
                    vec![h, latent],
                    s + 18,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_routed_up.weight"),
                    vec![latent, h],
                    s + 19,
                );
                add_3d_q8(
                    &mut q8_tensors,
                    &format!("{pfx}.ffn_gate_exps.weight"),
                    latent,
                    d_ff_exp,
                    n_exp,
                    s + 20,
                );
                add_3d_q8(
                    &mut q8_tensors,
                    &format!("{pfx}.ffn_up_exps.weight"),
                    latent,
                    d_ff_exp,
                    n_exp,
                    s + 21,
                );
                add_3d_q8(
                    &mut q8_tensors,
                    &format!("{pfx}.ffn_down_exps.weight"),
                    d_ff_exp,
                    latent,
                    n_exp,
                    s + 22,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_gate_shexp.weight"),
                    vec![h, shexp_inter],
                    s + 23,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_up_shexp.weight"),
                    vec![h, shexp_inter],
                    s + 24,
                );
                add_d(
                    &mut tensors,
                    &format!("{pfx}.ffn_down_shexp.weight"),
                    vec![shexp_inter, h],
                    s + 25,
                );
            }
        }
        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }
        for (name, dims, bytes) in &q8_tensors {
            w.add_tensor(name, dims.clone(), GgmlType::Q8_0, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_tp2_hy4_mtp_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
        let c0: Arc<dyn CommBackend> = world.remove(0);
        let c1: Arc<dyn CommBackend> = world.remove(0);
        let make_cfg = || EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 64,
            kv_dtype: KvDType::Q8_0,
            max_batch: 16,
            ..EngineConfig::default()
        };
        let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
        let path_w = path.clone();
        let worker_handle = std::thread::spawn(move || {
            let eng1 = Engine::load_with_comm(
                dev1,
                &path_w,
                make_cfg(),
                Some(c1),
                ParallelMode::TensorParallel,
                None,
            )
            .unwrap();
            assert!(
                eng1.generate_tokens(&[1u32], &GenerateParams::default(), None)
                    .is_err(),
                "rank > 0 coordinator call must be rejected"
            );
            eng1.run_worker_loop().unwrap();
        });

        let eng0 = Engine::load_with_comm(
            dev0,
            &path,
            make_cfg(),
            Some(c0),
            ParallelMode::TensorParallel,
            None,
        )
        .unwrap();

        let prompt = vec![1u32, 2, 3, 4, 5, 6];
        let (base_toks, _) = eng0
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 8,
                    temperature: 0.0,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        let (mtp_toks, mtp_st) = eng0
            .generate_tokens(
                &prompt,
                &GenerateParams {
                    max_tokens: 8,
                    temperature: 0.0,
                    speculative_mtp: true,
                    speculative_draft_k: 2,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(mtp_toks, base_toks, "TP=2 HY4-Flash MTP greedy mismatch");
        assert!(mtp_st.draft_proposed_tokens > 0);

        let oob_err = eng0
            .generate_tokens_isolated(&[999_999u32], &GenerateParams::default(), None)
            .unwrap_err()
            .to_string();
        assert!(
            oob_err.contains("out of vocab bounds"),
            "unexpected error for OOB token: {oob_err}"
        );

        let too_long = vec![1u32; eng0.max_context_len() + 1];
        let ctx_err = eng0
            .generate_tokens_isolated(&too_long, &GenerateParams::default(), None)
            .unwrap_err()
            .to_string();
        assert!(
            ctx_err.contains("exceeds max context length"),
            "unexpected error for oversized prompt: {ctx_err}"
        );

        eng0.shutdown_workers().unwrap();
        worker_handle.join().unwrap();
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn kv_compaction_allows_oversized_prompt_and_long_decode_without_leaks() {
        let h = 32usize;
        let vocab = 16usize;
        let nh = 2usize;
        let nkv = 2usize;
        let hd = 16usize;
        let inter = 32usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen3");
        w.add_u32("qwen3.block_count", 1);
        w.add_u32("qwen3.embedding_length", h as u32);
        w.add_u32("qwen3.feed_forward_length", inter as u32);
        w.add_u32("qwen3.attention.head_count", nh as u32);
        w.add_u32("qwen3.attention.head_count_kv", nkv as u32);
        w.add_u32("qwen3.attention.key_length", hd as u32);
        w.add_u32("qwen3.rope.dimension_count", hd as u32);
        w.add_f32("qwen3.rope.freq_base", 10_000.0);
        w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == 15 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", 15);

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_f =
            |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize, v: f32| {
                let mut bytes = Vec::with_capacity(len * 4);
                for _ in 0..len {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                ts.push((name.to_owned(), vec![len], bytes));
            };
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     in_d: usize,
                     out_d: usize,
                     seed: usize| {
            let mut bytes = Vec::with_capacity(in_d * out_d * 4);
            for o in 0..out_d {
                for i in 0..in_d {
                    let v = (((o * 37 + i * 13 + seed) % 19) as f32 - 9.0) * 0.02;
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            ts.push((name.to_owned(), vec![in_d, out_d], bytes));
        };

        add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
        add_m(&mut tensors, "output.weight", h, vocab, 2);
        add_f(&mut tensors, "output_norm.weight", h, 1.0);
        add_f(&mut tensors, "blk.0.attn_norm.weight", h, 1.0);
        add_f(&mut tensors, "blk.0.ffn_norm.weight", h, 1.0);
        add_f(&mut tensors, "blk.0.attn_q_norm.weight", hd, 1.0);
        add_f(&mut tensors, "blk.0.attn_k_norm.weight", hd, 1.0);
        add_m(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
        add_m(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
        add_m(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
        add_m(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
        add_m(&mut tensors, "blk.0.ffn_gate.weight", h, inter, 7);
        add_m(&mut tensors, "blk.0.ffn_up.weight", h, inter, 8);
        add_m(&mut tensors, "blk.0.ffn_down.weight", inter, h, 9);
        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_kv_compact_e2e_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 64,
            kv_dtype: KvDType::F16,
            max_batch: 8,
            ..EngineConfig::default()
        };
        let engine = Engine::load(dev, &path, cfg).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(engine.max_context_len(), 64);

        let oversized_prompt: Vec<u32> = (0..80).map(|i| (i % 14) as u32).collect();
        let err = engine
            .generate_tokens_isolated(&oversized_prompt, &GenerateParams::default(), None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds max context length"));

        for mode in [
            KvCompactionMode::SinkSliding,
            KvCompactionMode::AttentionMatching,
        ] {
            let (out, stats) = engine
                .generate_tokens_isolated(
                    &oversized_prompt,
                    &GenerateParams {
                        max_tokens: 12,
                        temperature: 0.0,
                        kv_compaction: KvCompactionParams {
                            mode,
                            sink_tokens: 8,
                            recent_tokens: 16,
                            target_tokens: 40,
                            trigger_tokens: 56,
                        },
                        ..GenerateParams::default()
                    },
                    None,
                )
                .unwrap();
            assert!(!out.is_empty());
            assert!(
                stats.kv_compactions >= 1,
                "expected kv_compactions >= 1 for {mode:?}"
            );
            assert!(
                stats.kv_tokens_evicted > 0,
                "expected kv_tokens_evicted > 0 for {mode:?}"
            );
            assert_eq!(engine.kv_used_blocks(), 0, "KV blocks leaked for {mode:?}");
        }
    }

    #[test]
    fn speculative_multi_token_matches_greedy_baseline_and_offload_gemm_runs() {
        let h = 32usize;
        let vocab = 32usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 16usize;
        let dense_inter = 32usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "llama");
        w.add_u32("llama.block_count", 1);
        w.add_u32("llama.embedding_length", h as u32);
        w.add_u32("llama.feed_forward_length", dense_inter as u32);
        w.add_u32("llama.attention.head_count", nh as u32);
        w.add_u32("llama.attention.head_count_kv", nkv as u32);
        w.add_u32("llama.attention.key_length", hd as u32);
        w.add_u32("llama.rope.dimension_count", hd as u32);
        w.add_f32("llama.rope.freq_base", 10_000.0);
        w.add_f32("llama.attention.layer_norm_rms_epsilon", 1e-6);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut tensors: Vec<(String, Vec<usize>, GgmlType, Vec<u8>)> = Vec::new();
        let add_q8 = |ts: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>,
                      name: &str,
                      cols: usize,
                      rows: usize,
                      seed: usize| {
            let mut raw = Vec::new();
            for r in 0..rows {
                let row_vals: Vec<f32> = (0..cols)
                    .map(|c| (((r * cols + c + seed * 11) % 17) as f32 - 8.0) * 0.04)
                    .collect();
                raw.extend_from_slice(&dubu_core::quantize_q8_0_row(&row_vals).unwrap());
            }
            ts.push((name.to_owned(), vec![cols, rows], GgmlType::Q8_0, raw));
        };
        let add_v =
            |ts: &mut Vec<(String, Vec<usize>, GgmlType, Vec<u8>)>, name: &str, len: usize| {
                ts.push((
                    name.to_owned(),
                    vec![len],
                    GgmlType::F32,
                    f32_bytes(&vec![1.0f32; len]),
                ));
            };

        add_q8(&mut tensors, "token_embd.weight", h, vocab, 1);
        add_q8(&mut tensors, "output.weight", h, vocab, 2);
        add_v(&mut tensors, "output_norm.weight", h);
        add_v(&mut tensors, "blk.0.attn_norm.weight", h);
        add_q8(&mut tensors, "blk.0.attn_q.weight", h, nh * hd, 3);
        add_q8(&mut tensors, "blk.0.attn_k.weight", h, nkv * hd, 4);
        add_q8(&mut tensors, "blk.0.attn_v.weight", h, nkv * hd, 5);
        add_q8(&mut tensors, "blk.0.attn_output.weight", nh * hd, h, 6);
        add_v(&mut tensors, "blk.0.ffn_norm.weight", h);
        add_q8(&mut tensors, "blk.0.ffn_gate.weight", h, dense_inter, 7);
        add_q8(&mut tensors, "blk.0.ffn_up.weight", h, dense_inter, 8);
        add_q8(&mut tensors, "blk.0.ffn_down.weight", dense_inter, h, 9);

        for (name, dims, gty, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), *gty, bytes);
        }

        let path =
            std::env::temp_dir().join(format!("dubu_engine_npu_spec_{}.gguf", std::process::id()));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 64,
            kv_dtype: KvDType::F16,
            max_batch: 32,
            npu_offload: NpuOffloadConfig {
                mode: NpuMode::Hybrid,
                draft_tokens: 3,
                prefill_min_batch: 16,
                ..NpuOffloadConfig::default()
            },
            ..EngineConfig::default()
        };
        let mut engine = Engine::load(dev, &path, cfg).unwrap();
        let _ = std::fs::remove_file(&path);

        // Prompt with repeated 3-grams and >= 16 tokens to exercise both speculative verify & prefill offload.
        let prompt = vec![0, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5];

        let (base_toks, _) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    speculative_ngram: false,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();

        let (spec_toks, spec_stats) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    speculative_ngram: true,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(
            spec_toks, base_toks,
            "multi-token speculative verification must stay identical to greedy decode"
        );

        let ref_hybrid = Arc::new(NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            draft_tokens: 3,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        }));
        engine.set_npu_session(ref_hybrid);
        let (hybrid_toks, hybrid_stats) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    speculative_ngram: true,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(hybrid_toks, base_toks);
        // Tiny 32x32 synthetic matmuls are below the calibrated handoff crossover in Hybrid mode.
        assert_eq!(hybrid_stats.npu.as_ref().unwrap().gemm_ops_offloaded, 0);

        let ref_prefill = Arc::new(NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            draft_tokens: 3,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        }));
        engine.set_npu_session(ref_prefill);
        let (npu_toks, npu_stats) = engine
            .generate_tokens_isolated(
                &prompt,
                &GenerateParams {
                    max_tokens: 6,
                    temperature: 0.0,
                    speculative_ngram: true,
                    ..GenerateParams::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(
            npu_toks, base_toks,
            "reference NPU prefill offload must match GPU greedy decode"
        );
        let npu_info = npu_stats.npu.expect("npu stats populated");
        assert!(npu_info.gemm_ops_offloaded > 0);
        let _ = spec_stats;
    }

    #[test]
    fn engine_inproc_standard_tp2_and_pp2_batch_parity() {
        let h = 32usize;
        let vocab = 32usize;
        let nh = 4usize;
        let nkv = 2usize;
        let hd = 8usize;
        let inter = 64usize;
        let n_layers = 2usize;

        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "qwen3");
        w.add_u32("qwen3.block_count", n_layers as u32);
        w.add_u32("qwen3.embedding_length", h as u32);
        w.add_u32("qwen3.feed_forward_length", inter as u32);
        w.add_u32("qwen3.attention.head_count", nh as u32);
        w.add_u32("qwen3.attention.head_count_kv", nkv as u32);
        w.add_u32("qwen3.attention.key_length", hd as u32);
        w.add_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        w.add_f32("qwen3.rope.freq_base", 1_000_000.0);

        let toks: Vec<GgufValue> = (0..vocab)
            .map(|i| {
                GgufValue::String(if i == 0 {
                    "<bos>".into()
                } else if i == vocab - 1 {
                    "<eos>".into()
                } else {
                    format!("t{i}")
                })
            })
            .collect();
        w.add_kv("tokenizer.ggml.tokens", GgufValue::Array(toks));
        w.add_str("tokenizer.ggml.model", "gpt2");
        w.add_u32("tokenizer.ggml.bos_token_id", 0);
        w.add_u32("tokenizer.ggml.eos_token_id", (vocab - 1) as u32);

        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let add_m = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>,
                     name: &str,
                     cols: usize,
                     rows: usize,
                     seed: usize| {
            let data: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 3 + seed * 7) % 19) as f32 - 9.0) * 0.03)
                .collect();
            ts.push((name.to_owned(), vec![cols, rows], f32_bytes(&data)));
        };
        let add_v = |ts: &mut Vec<(String, Vec<usize>, Vec<u8>)>, name: &str, len: usize| {
            ts.push((name.to_owned(), vec![len], f32_bytes(&vec![1.0f32; len])));
        };
        add_m(&mut tensors, "token_embd.weight", h, vocab, 1);
        add_m(&mut tensors, "output.weight", h, vocab, 2);
        add_v(&mut tensors, "output_norm.weight", h);
        for l in 0..n_layers {
            let s = 10 * l + 3;
            add_v(&mut tensors, &format!("blk.{l}.attn_norm.weight"), h);
            add_m(
                &mut tensors,
                &format!("blk.{l}.attn_q.weight"),
                h,
                nh * hd,
                s,
            );
            add_m(
                &mut tensors,
                &format!("blk.{l}.attn_k.weight"),
                h,
                nkv * hd,
                s + 1,
            );
            add_m(
                &mut tensors,
                &format!("blk.{l}.attn_v.weight"),
                h,
                nkv * hd,
                s + 2,
            );
            add_v(&mut tensors, &format!("blk.{l}.attn_q_norm.weight"), hd);
            add_v(&mut tensors, &format!("blk.{l}.attn_k_norm.weight"), hd);
            add_m(
                &mut tensors,
                &format!("blk.{l}.attn_output.weight"),
                nh * hd,
                h,
                s + 3,
            );
            add_v(&mut tensors, &format!("blk.{l}.ffn_norm.weight"), h);
            add_m(
                &mut tensors,
                &format!("blk.{l}.ffn_gate.weight"),
                h,
                inter,
                s + 4,
            );
            add_m(
                &mut tensors,
                &format!("blk.{l}.ffn_up.weight"),
                h,
                inter,
                s + 5,
            );
            add_m(
                &mut tensors,
                &format!("blk.{l}.ffn_down.weight"),
                inter,
                h,
                s + 6,
            );
        }
        for (name, dims, bytes) in &tensors {
            w.add_tensor(name, dims.clone(), GgmlType::F32, bytes);
        }

        let path = std::env::temp_dir().join(format!(
            "dubu_engine_std_tp2_pp2_batch_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let make_cfg = || EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
                ..LoadOptions::default()
            },
            max_context_len: 64,
            kv_dtype: KvDType::F16,
            max_batch: 16,
            ..EngineConfig::default()
        };

        let ref_dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let ref_eng = Engine::load(ref_dev, &path, make_cfg()).unwrap();
        let prompts = vec![
            vec![1u32, 2, 3],
            vec![4u32, 5, 6, 7],
            vec![8u32, 9],
            vec![10u32, 11, 12, 13, 14],
        ];
        let (expected_batch, _) = ref_eng.generate_batch_greedy(&prompts, 8).unwrap();
        assert_eq!(ref_eng.kv_used_blocks(), 0);

        for mode in [ParallelMode::TensorParallel, ParallelMode::PipelineParallel] {
            let mut world = dubu_dist::inproc::create_inproc_world(2, dubu_dist::WireDType::F32);
            let c0: Arc<dyn CommBackend> = world.remove(0);
            let c1: Arc<dyn CommBackend> = world.remove(0);
            let dev0 = UmaDevice::init(BackendPreference::Auto).unwrap();
            let dev1 = UmaDevice::init(BackendPreference::Auto).unwrap();
            let path_w = path.clone();
            let mut cfg0 = make_cfg();
            cfg0.max_batch = 4;
            let mut cfg1 = make_cfg();
            cfg1.max_batch = 8;
            let worker_handle = std::thread::spawn(move || {
                let eng1 =
                    Engine::load_with_comm(dev1, &path_w, cfg1, Some(c1), mode, None).unwrap();
                eng1.run_worker_loop().unwrap();
            });
            let eng0 = Engine::load_with_comm(dev0, &path, cfg0, Some(c0), mode, None).unwrap();
            let (batched, bst) = eng0.generate_batch_greedy(&prompts, 8).unwrap();
            assert_eq!(bst.slots, 4);
            assert_eq!(
                batched, expected_batch,
                "mode {mode:?} B=4 batch decode mismatch"
            );
            assert_eq!(eng0.kv_used_blocks(), 0);
            eng0.shutdown_workers().unwrap();
            worker_handle.join().unwrap();
        }
        let _ = std::fs::remove_file(&path);
    }
}
