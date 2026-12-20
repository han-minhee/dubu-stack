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

/// Multi-order Prompt Lookup Decoding (PLD++): tries decreasing suffix lengths (`8, 6, 4, 3, 2`)
/// prioritizing longer, more-recent context matches with adaptive draft horizon up to `max_draft`.
pub(crate) fn ngram_draft_smart(tokens: &[u32], max_draft: usize) -> Option<Vec<u32>> {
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

    pub(crate) fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((self.0 >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub(crate) fn next_u32(&mut self) -> u32 {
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
