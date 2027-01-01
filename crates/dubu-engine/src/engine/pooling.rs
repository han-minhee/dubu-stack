//! Batched embedding pooling (`Mean`, `LastToken`, `Cls`), Matryoshka truncation,
//! pair scoring, and document reranking helpers on [`Engine`].

use crate::engine::{Engine, Result};
use dubu_models::models::ScopedForwardOptions;
use serde::{Deserialize, Serialize};

/// Hidden-state reduction strategy for sequence embeddings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolingMode {
    #[default]
    Mean,
    LastToken,
    Cls,
}

/// Configuration for [`Engine::embed_with_options`], [`Engine::embed_batch`], and reranking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbeddingOptions {
    pub pooling: PoolingMode,
    pub dimensions: Option<usize>,
    pub normalize: bool,
}

impl Default for EmbeddingOptions {
    fn default() -> Self {
        Self {
            pooling: PoolingMode::Mean,
            dimensions: None,
            normalize: true,
        }
    }
}

/// Scored document entry returned by `rerank_scores` and [`Engine::rerank`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RerankResult {
    pub index: usize,
    pub score: f32,
}

/// Apply optional Matryoshka dimension truncation followed by optional L2 normalization.
pub fn truncate_and_normalize(vec: &mut Vec<f32>, dimensions: Option<usize>, normalize: bool) {
    if let Some(dim) = dimensions
        && dim > 0
        && dim < vec.len()
    {
        vec.truncate(dim);
    }
    if normalize {
        let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 && norm.is_finite() {
            for v in vec.iter_mut() {
                *v /= norm;
            }
        }
    }
}

/// Cosine similarity over equal-length (or truncated shared-prefix) embedding vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..n {
        let va = a[i] as f64;
        let vb = b[i] as f64;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    let denom = (na * nb).sqrt();
    if denom <= 0.0 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

/// Pool flattened `[seq_len, hidden_size]` hidden rows according to `mode`.
pub fn pool_hidden_rows(
    rows: &[f32],
    seq_len: usize,
    hidden_size: usize,
    mode: PoolingMode,
) -> Vec<f32> {
    if seq_len == 0 || hidden_size == 0 || rows.len() < seq_len * hidden_size {
        return Vec::new();
    }
    match mode {
        PoolingMode::Cls => rows[..hidden_size].to_vec(),
        PoolingMode::LastToken => rows[(seq_len - 1) * hidden_size..seq_len * hidden_size].to_vec(),
        PoolingMode::Mean => {
            let mut out = vec![0.0f32; hidden_size];
            for t in 0..seq_len {
                let row = &rows[t * hidden_size..(t + 1) * hidden_size];
                for (dst, &val) in out.iter_mut().zip(row) {
                    *dst += val;
                }
            }
            let inv = 1.0 / seq_len as f32;
            for v in &mut out {
                *v *= inv;
            }
            out
        }
    }
}

/// Rank documents against `query_embed` by descending cosine similarity (stable index tie-break).
pub fn rerank_scores(query_embed: &[f32], doc_embeds: &[Vec<f32>]) -> Vec<RerankResult> {
    let mut results: Vec<RerankResult> = doc_embeds
        .iter()
        .enumerate()
        .map(|(index, doc)| RerankResult {
            index,
            score: cosine_similarity(query_embed, doc),
        })
        .collect();
    results.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.index.cmp(&b.index))
    });
    results
}

impl Engine {
    /// Compute an embedding vector honoring [`EmbeddingOptions`] (`Mean`, `LastToken`, or `Cls`,
    /// optional Matryoshka truncation, and L2 normalization).
    pub fn embed_with_options(&self, text: &str, opts: &EmbeddingOptions) -> Result<Vec<f32>> {
        let mut tokens = self.tokenizer.encode(text, self.tokenizer.add_bos_token);
        if tokens.is_empty() {
            tokens.push(self.tokenizer.bos_token_id.unwrap_or(0));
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
        let max_len = (kv.config.max_blocks * kv.config.block_size).max(1);
        let max_chunk = scratch.max_batch.max(1);

        let res = (|| -> Result<Vec<f32>> {
            match opts.pooling {
                PoolingMode::Mean => {
                    let chunk = &tokens[..tokens.len().min(max_chunk).min(max_len).max(1)];
                    let mut emb =
                        self.model
                            .forward_embeddings(chunk, &mut kv, &mut seq, &mut scratch)?;
                    truncate_and_normalize(&mut emb, opts.dimensions, opts.normalize);
                    Ok(emb)
                }
                PoolingMode::Cls => {
                    let scoped_opts = ScopedForwardOptions {
                        layer_indices: None,
                        run_embed: true,
                        run_lm_head: false,
                        sync_profile: false,
                        capture_layer_hidden: true,
                        capture_embed_hidden: false,
                        capture_module_io: false,
                    };
                    let out = self.model.forward_scoped(
                        &tokens[..1],
                        &mut kv,
                        &mut seq,
                        0,
                        &mut scratch,
                        &scoped_opts,
                    )?;
                    let mut emb = out
                        .layer_hidden
                        .last()
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default();
                    truncate_and_normalize(&mut emb, opts.dimensions, opts.normalize);
                    Ok(emb)
                }
                PoolingMode::LastToken => {
                    let capped = &tokens[..tokens.len().min(max_len)];
                    kv.ensure_capacity(&self.dev, &mut seq, capped.len())?;
                    let mut pos = 0usize;
                    let last_start = capped.len().saturating_sub(max_chunk);
                    while pos < last_start {
                        let end = (pos + max_chunk).min(last_start);
                        self.model.forward_tokens_gpu(
                            &capped[pos..end],
                            &mut kv,
                            &mut seq,
                            pos,
                            &mut scratch,
                            false,
                        )?;
                        pos = end;
                    }
                    let scoped_opts = ScopedForwardOptions {
                        layer_indices: None,
                        run_embed: true,
                        run_lm_head: false,
                        sync_profile: false,
                        capture_layer_hidden: true,
                        capture_embed_hidden: false,
                        capture_module_io: false,
                    };
                    let out = self.model.forward_scoped(
                        &capped[pos..],
                        &mut kv,
                        &mut seq,
                        pos,
                        &mut scratch,
                        &scoped_opts,
                    )?;
                    let mut emb = out
                        .layer_hidden
                        .last()
                        .map(|(_, v)| v.clone())
                        .unwrap_or_default();
                    truncate_and_normalize(&mut emb, opts.dimensions, opts.normalize);
                    Ok(emb)
                }
            }
        })();

        kv.free_sequence(&mut seq);
        if res.is_ok()
            && self.npu.has_gemm_executor()
            && dubu_npu::npu::lane::can_dispatch_lane(
                &self.npu,
                dubu_npu::npu::lane::NpuLaneKind::Embedding,
                dubu_core::core::DType::F16,
            )
        {
            self.npu
                .record_lane_op(dubu_npu::npu::lane::NpuLaneKind::Embedding);
        }
        res
    }

    /// Compute embeddings for a batch of input texts.
    pub fn embed_batch(&self, texts: &[&str], opts: &EmbeddingOptions) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for &text in texts {
            out.push(self.embed_with_options(text, opts)?);
        }
        Ok(out)
    }

    /// Compute cosine similarity scores for `(query, document)` text pairs.
    pub fn score_pairs(&self, pairs: &[(&str, &str)], opts: &EmbeddingOptions) -> Result<Vec<f32>> {
        let mut scores = Vec::with_capacity(pairs.len());
        for &(a, b) in pairs {
            let ea = self.embed_with_options(a, opts)?;
            let eb = self.embed_with_options(b, opts)?;
            scores.push(cosine_similarity(&ea, &eb));
        }
        Ok(scores)
    }

    /// Rank `documents` against `query`, returning optional `top_n` highest-scoring entries.
    pub fn rerank(
        &self,
        query: &str,
        documents: &[&str],
        top_n: Option<usize>,
        opts: &EmbeddingOptions,
    ) -> Result<Vec<RerankResult>> {
        let q_emb = self.embed_with_options(query, opts)?;
        let d_embs = self.embed_batch(documents, opts)?;
        let mut ranked = rerank_scores(&q_emb, &d_embs);
        if let Some(limit) = top_n {
            ranked.truncate(limit);
        }
        Ok(ranked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matryoshka_truncate_and_normalize_handles_dims_and_zero_vec() {
        let mut v = vec![3.0f32, 4.0, 12.0, 0.0];
        truncate_and_normalize(&mut v, Some(2), true);
        assert_eq!(v.len(), 2);
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);

        let mut z = vec![0.0f32, 0.0, 0.0];
        truncate_and_normalize(&mut z, Some(2), true);
        assert_eq!(z, vec![0.0, 0.0]);
    }

    #[test]
    fn pool_hidden_rows_supports_mean_last_and_cls() {
        let rows = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            pool_hidden_rows(&rows, 3, 2, PoolingMode::Cls),
            vec![1.0, 2.0]
        );
        assert_eq!(
            pool_hidden_rows(&rows, 3, 2, PoolingMode::LastToken),
            vec![5.0, 6.0]
        );
        assert_eq!(
            pool_hidden_rows(&rows, 3, 2, PoolingMode::Mean),
            vec![3.0, 4.0]
        );
    }

    #[test]
    fn rerank_scores_orders_by_descending_cosine_similarity() {
        let q = vec![1.0f32, 0.0];
        let docs = vec![vec![0.0, 1.0], vec![1.0, 0.0], vec![-1.0, 0.0]];
        let ranked = rerank_scores(&q, &docs);
        assert_eq!(
            ranked.iter().map(|r| r.index).collect::<Vec<_>>(),
            vec![1, 0, 2]
        );
        assert!((ranked[0].score - 1.0).abs() < 1e-5);
        assert!(ranked[1].score.abs() < 1e-5);
        assert!((ranked[2].score + 1.0).abs() < 1e-5);
    }
}
