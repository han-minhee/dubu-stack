//! `Drama3` causal codebook-MTP audio decoder (`4` shared enrichment layers + `9` residual
//! codebook MTP layers predicting all `10` codebooks causally per acoustic frame).

use super::Drama3Config;
use super::backbone::zero_centered_rms_norm;

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for c in 0..cols {
            acc += wr[c] * x[c];
        }
        out[r] = acc;
    }
    out
}

#[derive(Debug, Clone)]
struct EnrichmentLayer {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Vec<f32>,
    final_norm: Vec<f32>,
}

/// Causal 10-codebook MTP audio decoder (`audio_decoder_mtp_shared` + `audio_decoder_mtp`).
#[derive(Debug, Clone)]
pub struct Drama3AudioDecoderMtp {
    pub config: Drama3Config,
    pub semantic_embeddings: Vec<f32>,
    shared_layers: Vec<EnrichmentLayer>,
    codebook_layers: Vec<EnrichmentLayer>,
    codebook_embeds: Vec<Vec<f32>>,
    heads: Vec<Vec<f32>>,
}

impl Drama3AudioDecoderMtp {
    pub fn new_synthetic(config: Drama3Config, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x4096_0010_0004_0009);
        let mut rng_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    (((st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale
                })
                .collect()
        };
        let d = config.hidden_size;
        let cv = config.codebook_vocab_size;
        let n_res = config.num_codebooks.saturating_sub(1);
        let mk_el = |g: &mut dyn FnMut(usize, f32) -> Vec<f32>| EnrichmentLayer {
            enorm: vec![0.0; d],
            hnorm: vec![0.0; d],
            eh_proj: g(d * 2 * d, 0.08),
            final_norm: vec![0.0; d],
        };
        Self {
            semantic_embeddings: rng_vec(cv * d, 0.1),
            shared_layers: (0..config.shared_enrichment_layers)
                .map(|_| mk_el(&mut rng_vec))
                .collect(),
            codebook_layers: (0..n_res).map(|_| mk_el(&mut rng_vec)).collect(),
            codebook_embeds: (0..n_res).map(|_| rng_vec(cv * d, 0.08)).collect(),
            heads: (0..n_res).map(|_| rng_vec(cv * d, 0.08)).collect(),
            config,
        }
    }

    /// Given the text backbone hidden vector and the sampled semantic token (`codebook 0`),
    /// causally decode all `num_codebooks` tokens for one acoustic frame.
    pub fn decode_frame_codebooks(&self, text_hidden: &[f32], semantic_code: u32) -> Vec<u32> {
        let d = self.config.hidden_size;
        let cv = self.config.codebook_vocab_size;
        let eps = self.config.rms_norm_eps;
        let sem_id = (semantic_code as usize) % cv;
        let mut emb = self.semantic_embeddings[sem_id * d..(sem_id + 1) * d].to_vec();
        let mut h = text_hidden.to_vec();

        // Shared enrichment layers
        for layer in &self.shared_layers {
            let en = zero_centered_rms_norm(&emb, &layer.enorm, eps);
            let hn = zero_centered_rms_norm(&h, &layer.hnorm, eps);
            let mut cat = Vec::with_capacity(2 * d);
            cat.extend_from_slice(&en);
            cat.extend_from_slice(&hn);
            h = zero_centered_rms_norm(
                &matvec(&layer.eh_proj, &cat, d, 2 * d),
                &layer.final_norm,
                eps,
            );
        }

        let mut out = Vec::with_capacity(self.config.num_codebooks);
        out.push(sem_id as u32);
        for (i, layer) in self.codebook_layers.iter().enumerate() {
            let en = zero_centered_rms_norm(&emb, &layer.enorm, eps);
            let hn = zero_centered_rms_norm(&h, &layer.hnorm, eps);
            let mut cat = Vec::with_capacity(2 * d);
            cat.extend_from_slice(&en);
            cat.extend_from_slice(&hn);
            h = zero_centered_rms_norm(
                &matvec(&layer.eh_proj, &cat, d, 2 * d),
                &layer.final_norm,
                eps,
            );
            let logits = matvec(&self.heads[i], &h, cv, d);
            let next_c = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(idx, _)| idx as u32)
                .unwrap_or(0);
            out.push(next_c);
            let nid = (next_c as usize) % cv;
            emb = self.codebook_embeds[i][nid * d..(nid + 1) * d].to_vec();
        }
        out
    }
}
