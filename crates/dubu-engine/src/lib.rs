use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use dubu_core::{DeviceProfile, SsdOffloadStats, UmaMemoryBudget};
use dubu_dist::{CommBackend, DistConfig, ParallelMode, WorkerCommand};
use dubu_gguf::GgufFile;
use dubu_kernels::UmaDevice;
use dubu_kv::{KvDType, KvOffloadStats, PagedKvCache};
use dubu_models::{
    ExecutionScratch, Gemma4DecodeProfile, LayerSpec, LoadOptions, MiniMaxM3DecodeProfile,
    ModelArch, Qwen4DecodeProfile, ScopedForwardOptions, ScopedForwardOutput, ScopedForwardProfile,
    TransformerModel,
};
use dubu_tokenizer::{ChatMessage, Tokenizer};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;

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
}

pub type Result<T> = std::result::Result<T, EngineError>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub stop_tokens: Vec<u32>,
    pub speculative_ngram: bool,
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
}

#[derive(Debug, Clone)]
pub struct TokenEvent {
    pub token_id: u32,
    pub text: String,
    pub finished: bool,
}

pub struct EngineConfig {
    pub load_options: LoadOptions,
    pub max_context_len: usize,
    pub kv_dtype: KvDType,
    pub max_batch: usize,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            load_options: LoadOptions::default(),
            max_context_len: 4096,
            kv_dtype: KvDType::Q8_0,
            max_batch: 128,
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

/// Thread-safe UMA inference engine owning the loaded model, paged KV cache,
/// pre-allocated scratch buffers, and tokenizer.
pub struct Engine {
    pub dev: UmaDevice,
    pub model: TransformerModel,
    pub tokenizer: Tokenizer,
    pub budget: UmaMemoryBudget,
    kv: Mutex<PagedKvCache>,
    scratch: Mutex<ExecutionScratch>,
    qwen4_prefix_cache: Mutex<VecDeque<Qwen4PrefixSnapshot>>,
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
        let comm = dubu_dist::init_comm(dist_cfg)?;
        Self::load_with_comm_scoped(
            dev,
            model_path,
            cfg,
            comm,
            dist_cfg.mode,
            dist_cfg.layer_split.clone(),
            max_layers,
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
        let rank = comm.as_ref().map_or(0, |c| c.rank());
        let resolved_path = resolve_model_path(model_path.as_ref(), rank);
        let (tokenizer, model) = if dubu_core::DubuShardFile::is_dubu_shard(&resolved_path) {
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
            let model = TransformerModel::from_uma_shard_scoped(
                dev.clone(),
                &shard,
                &cfg.load_options,
                dist_arg,
                max_layers,
            )?;
            (tokenizer, model)
        } else {
            let gguf = GgufFile::open(&resolved_path)?;
            let tokenizer = Tokenizer::from_gguf(&gguf.metadata)?;
            let dist_arg = comm.map(|c| (c, parallel_mode, layer_split));
            let model = TransformerModel::from_gguf_scoped(
                dev.clone(),
                &gguf,
                &cfg.load_options,
                dist_arg,
                max_layers,
            )?;
            (tokenizer, model)
        };
        let mut budget =
            UmaMemoryBudget::for_system_uma(UmaMemoryBudget::detect_system_ram().max(8 << 30));
        let host_weights = model.weights.host_resident_bytes();
        let ssd_offload = model.weights.ssd_offload_bytes();
        let gpu_weights = model.weights.total_gpu_bytes;

        let is_compact_uma = budget.total_system_bytes <= 24 * (1u64 << 30);
        let mut eff_batch = if is_compact_uma {
            cfg.max_batch.clamp(1, 64)
        } else {
            cfg.max_batch.max(1)
        };
        let mut ctx_len = cfg
            .max_context_len
            .min(model.config.max_context_len)
            .max(64);
        let mut kv_cfg = model.config.kv_cache_config_dist(
            &dev.profile,
            ctx_len,
            cfg.kv_dtype,
            model.dist.as_ref(),
        )?;
        let mut scratch = ExecutionScratch::new(&dev, &model.config, eff_batch);

        if budget
            .admit_with_offload(
                gpu_weights,
                host_weights,
                ssd_offload,
                kv_cfg.total_bytes(),
                scratch.byte_len(),
            )
            .is_err()
        {
            if is_compact_uma && eff_batch > 32 {
                eff_batch = 32;
                scratch = ExecutionScratch::new(&dev, &model.config, eff_batch);
            }
            let fixed = gpu_weights + host_weights + scratch.byte_len();
            if fixed < budget.allocatable_bytes() && ctx_len > 256 {
                let mut lo = 64usize;
                let mut hi = ctx_len;
                let mut best = None;
                while lo <= hi {
                    let mid = (lo + hi) / 2;
                    let cand = model.config.kv_cache_config_dist(
                        &dev.profile,
                        mid,
                        cfg.kv_dtype,
                        model.dist.as_ref(),
                    )?;
                    if fixed + cand.total_bytes() <= budget.allocatable_bytes() {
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
                        allocatable_gib =
                            budget.allocatable_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                        "clamping context length to fit single-device UMA memory budget"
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
            PagedKvCache::with_ssd_spill(
                &dev,
                kv_cfg,
                dir,
                cfg.load_options.ssd_offload.kv_spill_max_bytes,
            )?
        } else {
            PagedKvCache::new(&dev, kv_cfg)?
        };
        Ok(Self {
            dev,
            model,
            tokenizer,
            budget,
            kv: Mutex::new(kv),
            scratch: Mutex::new(scratch),
            qwen4_prefix_cache: Mutex::new(VecDeque::new()),
        })
    }

    fn broadcast_cmd(&self, cmd: &WorkerCommand) -> Result<()> {
        if let Some(d) = &self.model.dist
            && d.rank() == 0
        {
            d.comm.broadcast_vec(0, cmd.encode())?;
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

        loop {
            let raw = comm.broadcast_vec(0, Vec::new())?;
            match WorkerCommand::decode(&raw)? {
                WorkerCommand::Forward {
                    tokens,
                    start_pos,
                    need_logits,
                    need_argmax,
                } => {
                    self.model.forward_logits_gpu(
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
                WorkerCommand::Shutdown => {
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
        self.generate_tokens_inner(prompt_ids, params, stream_tx, true)
    }

    /// Generate tokens without reading or pinning blocks in the cross-request prefix cache.
    pub fn generate_tokens_isolated(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        self.generate_tokens_inner(prompt_ids, params, stream_tx, false)
    }

    fn generate_tokens_inner(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        stream_tx: Option<mpsc::UnboundedSender<TokenEvent>>,
        use_prefix_cache: bool,
    ) -> Result<(Vec<u32>, GenerationStats)> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut seq = kv.new_sequence(&self.dev);
        let result = (|| -> Result<(Vec<u32>, GenerationStats)> {
            let prompt_len = prompt_ids.len().max(1);
            let is_dist = self.model.dist.is_some();
            let is_qwen4 = self.model.config.arch == ModelArch::Qwen4;
            let reused = if !use_prefix_cache || prompt_ids.is_empty() || is_dist {
                kv.ensure_capacity(&self.dev, &mut seq, prompt_len)?;
                0
            } else if is_qwen4 {
                let kv_reused =
                    kv.prepare_for_tokens_with_recurrent(&self.dev, &mut seq, prompt_ids)?;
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
                            kv.rollback(&mut seq, blocks);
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
                match matched {
                    Some(tokens) => tokens,
                    None => {
                        if kv_reused > 0 {
                            kv.rollback(&mut seq, 0);
                        }
                        kv.ensure_capacity(&self.dev, &mut seq, prompt_len)?;
                        0
                    }
                }
            } else {
                kv.prepare_for_tokens(&self.dev, &mut seq, prompt_ids)?
            };

            if let Some(d) = &self.model.dist {
                d.comm.reset_stats();
            }
            self.dev.reset_launch_count();
            let t_start = Instant::now();

            let mut all_tokens = if prompt_ids.is_empty() {
                vec![self.tokenizer.bos_token_id.unwrap_or(0)]
            } else {
                prompt_ids.to_vec()
            };

            let greedy = params.temperature <= 0.0;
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
            let client_closed = || {
                stream_tx
                    .as_ref()
                    .is_some_and(mpsc::UnboundedSender::is_closed)
            };
            // Chunked prefill for uncached prompt tail.
            let mut pos = reused;
            let mut cancelled_in_prefill = false;
            while pos < all_tokens.len() {
                if client_closed() {
                    cancelled_in_prefill = true;
                    break;
                }
                let mut chunk_end = (pos + scratch.max_batch).min(all_tokens.len());
                if q4_base_pos > pos && chunk_end > q4_base_pos {
                    chunk_end = q4_base_pos;
                }
                if q4_commit_pos > pos && chunk_end > q4_commit_pos {
                    chunk_end = q4_commit_pos;
                }
                let is_last_chunk = chunk_end == all_tokens.len();
                self.broadcast_cmd(&WorkerCommand::Forward {
                    tokens: all_tokens[pos..chunk_end].to_vec(),
                    start_pos: pos,
                    need_logits: is_last_chunk && !greedy,
                    need_argmax: is_last_chunk && greedy,
                })?;
                self.model.forward_logits_gpu(
                    &all_tokens[pos..chunk_end],
                    &mut kv,
                    &mut seq,
                    pos,
                    &mut scratch,
                )?;
                pos = chunk_end;
                let save_q4_snap = |kv_ref: &mut PagedKvCache,
                                    seq_ref: &mut dubu_kv::SequenceKv,
                                    snap_tokens: usize,
                                    pinned: bool|
                 -> Result<()> {
                    kv_ref.commit_prefix_blocks(seq_ref, &all_tokens[..snap_tokens]);
                    let snap_bufs = |map: &std::collections::HashMap<
                        usize,
                        dubu_kernels::GpuBuffer,
                    >|
                     -> Result<Vec<(usize, Vec<f32>)>> {
                        let mut out = Vec::with_capacity(map.len());
                        for (&k, buf) in map {
                            out.push((k, self.dev.read_f32(buf)?));
                        }
                        Ok(out)
                    };
                    let pooled_blocks: Vec<(usize, usize)> = seq_ref
                        .indexer_k_pooled_blocks
                        .iter()
                        .map(|(&k, &v)| (k, v))
                        .collect();
                    let snap = Qwen4PrefixSnapshot {
                        prefix_hashes: seq_ref.prefix_hashes.clone(),
                        prefix_tokens: snap_tokens,
                        pinned,
                        conv_states: snap_bufs(&seq_ref.conv_states)?,
                        ssm_states: snap_bufs(&seq_ref.ssm_states)?,
                        indexer_k_raw: snap_bufs(&seq_ref.indexer_k_raw)?,
                        indexer_k_pool: snap_bufs(&seq_ref.indexer_k_pool)?,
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
                };
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_base_pos > reused
                    && pos == q4_base_pos
                {
                    save_q4_snap(&mut kv, &mut seq, q4_base_pos, true)?;
                }
                if is_qwen4
                    && use_prefix_cache
                    && !is_dist
                    && q4_commit_pos > reused
                    && pos == q4_commit_pos
                {
                    save_q4_snap(&mut kv, &mut seq, q4_commit_pos, false)?;
                }
            }

            let mut rng = LcgRng::new(params.seed);
            let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let prefill_tokens = all_tokens.len().saturating_sub(reused).max(1);
            let prefill_tok_s = (prefill_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);

            let mut generated = Vec::new();
            let mut itl_ms = Vec::with_capacity(params.max_tokens.saturating_sub(1));
            let mut draft_proposed = 0usize;
            let mut draft_accepted = 0usize;
            let decode_start = Instant::now();

            if !cancelled_in_prefill && params.max_tokens > 0 {
                let first_tok = self.sample_next(&scratch, params, &mut rng)?;
                let stop_now = self.tokenizer.is_stop_token(first_tok)
                    || params.stop_tokens.contains(&first_tok);
                generated.push(first_tok);
                all_tokens.push(first_tok);
                if let Some(ref tx) = stream_tx {
                    let _ = tx.send(TokenEvent {
                        token_id: first_tok,
                        text: self.tokenizer.decode(&[first_tok], true),
                        finished: stop_now || params.max_tokens == 1,
                    });
                }
                if !stop_now {
                    while generated.len() < params.max_tokens {
                        if client_closed() {
                            break;
                        }
                        let step_t0 = Instant::now();
                        let cur_pos = all_tokens.len() - 1;
                        if !is_dist
                            && params.speculative_ngram
                            && greedy
                            && !seq.has_recurrent_states()
                            && generated.len() + 2 <= params.max_tokens
                            && let Some(draft) = ngram_draft(
                                &all_tokens,
                                3,
                                (params.max_tokens - generated.len() - 1).min(4),
                            )
                        {
                            draft_proposed += draft.len();
                            let checkpoint = seq.seq_len;
                            let mut verify_seq = Vec::with_capacity(1 + draft.len());
                            verify_seq.push(*all_tokens.last().unwrap());
                            verify_seq.extend_from_slice(&draft);
                            match self.model.forward_logits_last_k_gpu(
                                &verify_seq,
                                &mut kv,
                                &mut seq,
                                cur_pos,
                                &mut scratch,
                                verify_seq.len(),
                            ) {
                                Ok(preds) if preds.len() == verify_seq.len() => {
                                    let accepted = draft
                                        .iter()
                                        .zip(&preds[..draft.len()])
                                        .take_while(|(d, p)| d == p)
                                        .count();
                                    draft_accepted += accepted;
                                    if accepted < draft.len() {
                                        kv.rollback(&mut seq, checkpoint + 1 + accepted);
                                    }
                                    let elapsed_ms = step_t0.elapsed().as_secs_f64() * 1000.0;
                                    let per_tok_ms = elapsed_ms / (accepted + 1) as f64;
                                    let mut hit_stop = false;
                                    for tok in draft[..accepted]
                                        .iter()
                                        .copied()
                                        .chain(std::iter::once(preds[accepted]))
                                    {
                                        itl_ms.push(per_tok_ms);
                                        let is_stop = self.tokenizer.is_stop_token(tok)
                                            || params.stop_tokens.contains(&tok);
                                        generated.push(tok);
                                        all_tokens.push(tok);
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
                                            if seq.seq_len > all_tokens.len().saturating_sub(1) {
                                                kv.rollback(
                                                    &mut seq,
                                                    all_tokens.len().saturating_sub(1),
                                                );
                                            }
                                            hit_stop = is_stop;
                                            break;
                                        }
                                    }
                                    if hit_stop || generated.len() >= params.max_tokens {
                                        break;
                                    }
                                    continue;
                                }
                                Ok(_) | Err(dubu_models::ModelError::Unsupported(_)) => {
                                    kv.rollback(&mut seq, checkpoint);
                                }
                                Err(e) => return Err(e.into()),
                            }
                        }

                        let last_tok = *all_tokens.last().unwrap();
                        self.broadcast_cmd(&WorkerCommand::Forward {
                            tokens: vec![last_tok],
                            start_pos: cur_pos,
                            need_logits: !greedy,
                            need_argmax: greedy,
                        })?;
                        self.model.forward_logits_gpu(
                            &[last_tok],
                            &mut kv,
                            &mut seq,
                            cur_pos,
                            &mut scratch,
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
            let bytes_per_tok = self.model.bytes_per_decode_token() as f64;
            let world_sz = self.model.dist.as_ref().map_or(1, |d| d.world_size()) as f64;
            let effective_bandwidth_gbs = (decode_tok_s * bytes_per_tok) / 1.0e9;
            let peak_bandwidth_pct = (effective_bandwidth_gbs
                / (self.dev.profile.estimated_bandwidth_gbs * world_sz).max(1.0))
                * 100.0;

            if use_prefix_cache && !is_dist && self.model.config.arch != ModelArch::Qwen4 {
                kv.commit_prefix_blocks(&mut seq, &all_tokens);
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

    /// Evaluate exact next-token logit distributions for positions `eval_start..(tokens.len() - 1)`.
    ///
    /// Prefix tokens `0..eval_start` are prefilled in chunks without reading back logits; each
    /// scored step runs at `batch == 1` through the decode path so all architectures and quantized
    /// KV formats produce exact reference/candidate logits.
    pub fn eval_chunk_logits<F>(
        &self,
        tokens: &[u32],
        eval_start: usize,
        mut on_step: F,
    ) -> Result<()>
    where
        F: FnMut(usize, u32, &[f32]),
    {
        if tokens.len() < 2 || eval_start >= tokens.len() - 1 {
            return Ok(());
        }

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
                self.model
                    .forward_logits_gpu(chunk, &mut kv, &mut seq, pos, &mut scratch)?;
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
                self.model
                    .forward_logits_gpu(&[tok], &mut kv, &mut seq, step_pos, &mut scratch)?;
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
        let kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        kv.config.max_blocks * kv.config.block_size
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
                self.model
                    .forward_logits_gpu(&chunk, &mut kv, &mut seq, pos, &mut scratch)?;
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
        let res = self
            .model
            .forward_scoped(tokens, &mut kv, &mut seq, 0, &mut scratch, &cap_opts);
        kv.free_sequence(&mut seq);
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
        let chunk = &tokens[..tokens.len().min(scratch.max_batch)];
        let emb = self
            .model
            .forward_embeddings(chunk, &mut kv, &mut seq, &mut scratch)?;
        kv.free_sequence(&mut seq);
        Ok(emb)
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
        self.model
            .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
        let prof = self
            .model
            .profile_gemma4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?;
        kv.free_sequence(&mut seq);
        Ok(prof)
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
        let prof = self
            .model
            .profile_gemma4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?;
        kv.free_sequence(&mut seq);
        Ok(prof)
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
        self.model
            .forward_logits_gpu(&[1u32], &mut kv, &mut seq, 0, &mut scratch)?;
        let prof = self
            .model
            .profile_qwen4_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?;
        kv.free_sequence(&mut seq);
        Ok(prof)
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
        let prof = self
            .model
            .profile_qwen4_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?;
        kv.free_sequence(&mut seq);
        Ok(prof)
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
        let prof =
            self.model
                .profile_minimax_m3_decode(2u32, &mut kv, &mut seq, 1, &mut scratch)?;
        kv.free_sequence(&mut seq);
        self.broadcast_cmd(&WorkerCommand::ResetKv)?;
        Ok(prof)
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
        self.broadcast_cmd(&WorkerCommand::ProfilePrefill {
            tokens: tokens.clone(),
            start_pos: 0,
        })?;
        let prof =
            self.model
                .profile_minimax_m3_batch(&tokens, &mut kv, &mut seq, 0, &mut scratch)?;
        kv.free_sequence(&mut seq);
        self.broadcast_cmd(&WorkerCommand::ResetKv)?;
        Ok(prof)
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

    fn sample_next(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        if params.temperature <= 0.0 {
            return Ok(self.model.argmax_next_token(scratch)?);
        }
        if params.top_k == 0
            && params.top_p >= 1.0
            && let Some(tok) =
                self.model
                    .sample_gumbel_next_token(scratch, params.temperature, rng.next_u32())?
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

fn ngram_draft(tokens: &[u32], n: usize, max_draft: usize) -> Option<Vec<u32>> {
    if tokens.len() < n + 2 {
        return None;
    }
    let pat = &tokens[tokens.len() - n..];
    for i in (0..tokens.len() - n - 1).rev() {
        if &tokens[i..i + n] == pat {
            let end = (i + n + max_draft).min(tokens.len() - 1);
            if end > i + n {
                return Some(tokens[i + n..end].to_vec());
            }
        }
    }
    None
}

struct LcgRng(u64);

impl LcgRng {
    fn new(seed: u64) -> Self {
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

fn sample_top_k_p_pairs(
    pairs: &mut Vec<(u32, f32)>,
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut LcgRng,
) -> u32 {
    let inv_t = 1.0 / temp.max(1e-5);
    for (_, v) in pairs.iter_mut() {
        *v *= inv_t;
    }
    if top_k > 0 && top_k < pairs.len() {
        pairs.select_nth_unstable_by(top_k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(top_k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mx = pairs[0].1;
    let mut probs: Vec<(u32, f32)> = pairs.iter().map(|&(i, v)| (i, (v - mx).exp())).collect();
    let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= sum;
    }
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (idx, (_, p)) in probs.iter().enumerate() {
        cum += *p;
        if cum >= top_p {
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

fn sample_top_k_p(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut LcgRng) -> u32 {
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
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
}
