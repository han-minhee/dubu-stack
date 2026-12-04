use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;
use uma_core::{DeviceProfile, UmaMemoryBudget};
use uma_gguf::GgufFile;
use uma_kernels::UmaDevice;
use uma_kv::{KvDType, PagedKvCache};
use uma_models::{
    ExecutionScratch, Gemma4DecodeProfile, LoadOptions, ModelConfig, TransformerModel,
};
use uma_tokenizer::{ChatMessage, Tokenizer};

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] uma_core::CoreError),
    #[error("GGUF error: {0}")]
    Gguf(#[from] uma_gguf::GgufError),
    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] uma_tokenizer::TokenizerError),
    #[error("model error: {0}")]
    Model(#[from] uma_models::ModelError),
    #[error("KV error: {0}")]
    Kv(#[from] uma_kv::KvError),
    #[error("kernel error: {0}")]
    Kernel(#[from] uma_kernels::KernelError),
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
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub effective_bandwidth_gbs: f64,
    pub peak_bandwidth_pct: f64,
    pub kernel_launches: u64,
    pub draft_accepted_tokens: usize,
    pub draft_proposed_tokens: usize,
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

/// Thread-safe UMA inference engine owning the loaded model, paged KV cache,
/// pre-allocated scratch buffers, and tokenizer.
pub struct Engine {
    pub dev: UmaDevice,
    pub model: TransformerModel,
    pub tokenizer: Tokenizer,
    pub budget: UmaMemoryBudget,
    kv: Mutex<PagedKvCache>,
    scratch: Mutex<ExecutionScratch>,
}

impl Engine {
    pub fn load(dev: UmaDevice, gguf_path: impl AsRef<Path>, cfg: EngineConfig) -> Result<Self> {
        let gguf = GgufFile::open(gguf_path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf.metadata)?;
        let model_cfg = ModelConfig::from_gguf(&gguf)?;
        let ctx_len = cfg.max_context_len.min(model_cfg.max_context_len).max(64);
        let kv_cfg = model_cfg.kv_cache_config(&dev.profile, ctx_len, cfg.kv_dtype)?;

        let model = TransformerModel::from_gguf(dev.clone(), &gguf, &cfg.load_options)?;
        let scratch = ExecutionScratch::new(&dev, &model.config, cfg.max_batch);

        let mut budget =
            UmaMemoryBudget::new(UmaMemoryBudget::detect_system_ram().max(8 << 30), 0.10);
        let _ = budget.admit(
            model.weights.total_gpu_bytes,
            kv_cfg.total_bytes(),
            scratch.byte_len(),
        );

        let kv = PagedKvCache::new(&dev, kv_cfg)?;
        Ok(Self {
            dev,
            model,
            tokenizer,
            budget,
            kv: Mutex::new(kv),
            scratch: Mutex::new(scratch),
        })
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
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut scratch = self
            .scratch
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut seq = kv.new_sequence(&self.dev);
        let prompt_len = prompt_ids.len().max(1);
        let reused = if prompt_ids.is_empty() {
            0
        } else {
            kv.prepare_for_tokens(&self.dev, &mut seq, prompt_ids)?
        };

        self.dev.reset_launch_count();
        let t_start = Instant::now();

        let mut all_tokens = if prompt_ids.is_empty() {
            vec![self.tokenizer.bos_token_id.unwrap_or(0)]
        } else {
            prompt_ids.to_vec()
        };

        // Chunked prefill for uncached prompt tail.
        let mut pos = reused;
        while pos < all_tokens.len() {
            let chunk_end = (pos + scratch.max_batch).min(all_tokens.len());
            self.model.forward_logits_gpu(
                &all_tokens[pos..chunk_end],
                &mut kv,
                &mut seq,
                pos,
                &mut scratch,
            )?;
            pos = chunk_end;
        }

        let mut rng = LcgRng::new(params.seed);
        let first_tok = self.sample_next(&scratch, params, &mut rng)?;
        let ttft_ms = t_start.elapsed().as_secs_f64() * 1000.0;
        let prefill_tokens = all_tokens.len().saturating_sub(reused).max(1);
        let prefill_tok_s = (prefill_tokens as f64) / (ttft_ms / 1000.0).max(1e-6);

        let mut generated = Vec::new();
        let mut draft_proposed = 0usize;
        let mut draft_accepted = 0usize;
        let decode_start = Instant::now();

        if params.max_tokens > 0 {
            let stop_now =
                self.tokenizer.is_stop_token(first_tok) || params.stop_tokens.contains(&first_tok);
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
                    let cur_pos = all_tokens.len() - 1;
                    if params.speculative_ngram
                        && params.temperature == 0.0
                        && generated.len() + 3 <= params.max_tokens
                        && let Some(draft) = ngram_draft(&all_tokens, 3, 3)
                    {
                        draft_proposed += draft.len();
                        let checkpoint = seq.seq_len;
                        let mut verify_seq = Vec::with_capacity(1 + draft.len());
                        verify_seq.push(*all_tokens.last().unwrap());
                        verify_seq.extend_from_slice(&draft);
                        self.model.forward_logits_gpu(
                            &verify_seq,
                            &mut kv,
                            &mut seq,
                            cur_pos,
                            &mut scratch,
                        )?;
                        let next_tok = self.model.argmax_next_token(&scratch)?;
                        // Simple prompt-lookup rollback safety: verify at least 1st token matches or rollback.
                        if draft.len() == 1 && next_tok == draft[0] {
                            draft_accepted += 1;
                            generated.push(next_tok);
                            all_tokens.push(next_tok);
                            continue;
                        } else {
                            kv.rollback(&mut seq, checkpoint);
                        }
                    }

                    let last_tok = *all_tokens.last().unwrap();
                    self.model.forward_logits_gpu(
                        &[last_tok],
                        &mut kv,
                        &mut seq,
                        cur_pos,
                        &mut scratch,
                    )?;
                    let next_tok = self.sample_next(&scratch, params, &mut rng)?;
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
        let decode_tok_s = if decode_count > 0 && decode_secs > 0.0 {
            decode_count as f64 / decode_secs
        } else {
            0.0
        };
        let bytes_per_tok = self.model.bytes_per_decode_token() as f64;
        let effective_bandwidth_gbs = (decode_tok_s * bytes_per_tok) / 1.0e9;
        let peak_bandwidth_pct =
            (effective_bandwidth_gbs / self.dev.profile.estimated_bandwidth_gbs.max(1.0)) * 100.0;

        kv.commit_prefix_blocks(&mut seq, &all_tokens);
        kv.free_sequence(&mut seq);

        Ok((
            generated.clone(),
            GenerationStats {
                prompt_tokens: prompt_len,
                prefix_reused_tokens: reused,
                generated_tokens: generated.len(),
                ttft_ms,
                prefill_tok_s,
                decode_tok_s,
                effective_bandwidth_gbs,
                peak_bandwidth_pct,
                kernel_launches: self.dev.launch_count(),
                draft_accepted_tokens: draft_accepted,
                draft_proposed_tokens: draft_proposed,
            },
        ))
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

    fn sample_next(
        &self,
        scratch: &ExecutionScratch,
        params: &GenerateParams,
        rng: &mut LcgRng,
    ) -> Result<u32> {
        if params.temperature <= 0.0 {
            return Ok(self.model.argmax_next_token(scratch)?);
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
}

fn sample_top_k_p(logits: &[f32], temp: f32, top_k: usize, top_p: f32, rng: &mut LcgRng) -> u32 {
    let mut pairs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v / temp.max(1e-5)))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    if top_k > 0 && pairs.len() > top_k {
        pairs.truncate(top_k);
    }
    let mx = pairs[0].1;
    let mut probs: Vec<(u32, f32)> = pairs
        .into_iter()
        .map(|(i, v)| (i, (v - mx).exp()))
        .collect();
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

#[cfg(test)]
mod tests {
    use super::*;
    use uma_gguf::{GgmlType, GgufValue, GgufWriter};
    use uma_kernels::BackendPreference;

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
            "uma_engine_frontier_e2e_{}.gguf",
            std::process::id()
        ));
        w.write_to(&path).unwrap();

        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let cfg = EngineConfig {
            load_options: LoadOptions {
                repack_soa: true,
                use_cache: false,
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
    }
}
