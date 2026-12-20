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

mod batcher;
#[cfg(test)]
mod tests;
mod types;
pub(crate) use types::{Qwen4PrefixSnapshot, ResolvedLora};
mod sampling;
pub(crate) use sampling::ngram_draft_smart;
mod generate;
mod inspect;
mod lifecycle;

pub use sampling::{LcgRng, sample_top_k_p, sample_top_k_p_pairs};
pub use types::{
    BatchGenerationStats, EngineConfig, EngineError, GenerateParams, GenerationStats,
    KvCompactionMode, KvCompactionParams, LoraAdapterInfo, LoraLoadSpec, Result, TokenEvent,
};

fn resolve_model_path(path: &Path, rank: usize, world_size: usize) -> std::path::PathBuf {
    dubu_core::resolve_dubu_model_path(path, rank, world_size)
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
