use serde::{Deserialize, Serialize};

use super::tzf::{Int4BlockMatrix, int4_gemm_simd, quantize_int4_blockwise};
use super::{TinyAsrConfig, TinyAsrEncoder};

/// Word with frame-derived start/end timestamps in seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WordTimestamp {
    pub token_id: u32,
    pub start_sec: f32,
    pub end_sec: f32,
}

/// Decoded ASR transcript result with optional end-of-utterance probability.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TinyAsrTranscript {
    pub token_ids: Vec<u32>,
    pub words: Vec<WordTimestamp>,
    pub eou_prob: f32,
}

/// Stateless RNN-T / TDT transducer decoder + joiner + optional EOU head.
#[derive(Debug, Clone)]
pub struct TinyAsrDecoder {
    pub config: TinyAsrConfig,
    pub embedding: Vec<f32>,   // [vocab, decoder_dim]
    pub conv_weight: Vec<f32>, // [decoder_dim, context_size]
    pub enc_proj: Int4BlockMatrix,
    pub dec_proj: Int4BlockMatrix,
    pub output_linear: Int4BlockMatrix,
    pub output_bias: Vec<f32>,
    pub eou_head: Vec<f32>, // [enc_dim]
}

impl TinyAsrDecoder {
    pub fn new_synthetic(config: TinyAsrConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0xDEAD_BEEF_CAFE_BABE);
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
        let enc_d = *config.encoder_dim.last().unwrap_or(&config.decoder_dim);
        Self {
            embedding: rng_vec(config.vocab_size * config.decoder_dim, 0.15),
            conv_weight: rng_vec(config.decoder_dim * config.context_size, 0.25),
            enc_proj: quantize_int4_blockwise(
                &rng_vec(config.joiner_dim * enc_d, 0.1),
                config.joiner_dim,
                enc_d,
                32,
            ),
            dec_proj: quantize_int4_blockwise(
                &rng_vec(config.joiner_dim * config.decoder_dim, 0.1),
                config.joiner_dim,
                config.decoder_dim,
                32,
            ),
            output_linear: quantize_int4_blockwise(
                &rng_vec(config.vocab_size * config.joiner_dim, 0.1),
                config.vocab_size,
                config.joiner_dim,
                32,
            ),
            output_bias: rng_vec(config.vocab_size, 0.01),
            eou_head: rng_vec(enc_d, 0.05),
            config,
        }
    }

    pub fn predict_context(&self, history: &[u32]) -> Vec<f32> {
        let dd = self.config.decoder_dim;
        let ctx = self.config.context_size;
        let mut out = vec![0.0f32; dd];
        for k in 0..ctx {
            let tok = history
                .get(history.len().wrapping_sub(ctx - k))
                .copied()
                .unwrap_or(self.config.blank_id) as usize;
            let tid = tok.min(self.config.vocab_size - 1);
            let emb = &self.embedding[tid * dd..(tid + 1) * dd];
            for d in 0..dd {
                out[d] += emb[d] * self.conv_weight[d * ctx + k];
            }
        }
        out
    }

    pub fn join_logits(&self, enc_frame: &[f32], dec_vec: &[f32]) -> Vec<f32> {
        let ep = int4_gemm_simd(enc_frame, &self.enc_proj, 1);
        let dp = int4_gemm_simd(dec_vec, &self.dec_proj, 1);
        let jd = self.config.joiner_dim;
        let mut h = vec![0.0f32; jd];
        for i in 0..jd {
            h[i] = (ep[i] + dp[i]).tanh();
        }
        let mut logits = int4_gemm_simd(&h, &self.output_linear, 1);
        for (l, &b) in logits.iter_mut().zip(self.output_bias.iter()) {
            *l += b;
        }
        logits
    }

    pub fn score_eou(&self, enc_frame: &[f32]) -> f32 {
        let dot: f32 = enc_frame
            .iter()
            .zip(self.eou_head.iter())
            .map(|(a, b)| a * b)
            .sum();
        1.0 / (1.0 + (-dot).exp())
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&v| (v - max_l).exp()).sum();
    let lse = max_l + sum_exp.ln();
    logits.iter().map(|&v| v - lse).collect()
}

/// Fast greedy transducer decoding over encoded frames `[n_frames, enc_dim]`.
pub fn greedy_transducer(
    decoder: &TinyAsrDecoder,
    enc_out: &[f32],
    n_frames: usize,
    frame_sec: f32,
) -> TinyAsrTranscript {
    let enc_d = *decoder
        .config
        .encoder_dim
        .last()
        .unwrap_or(&decoder.config.decoder_dim);
    let blank = decoder.config.blank_id;
    let mut tokens = Vec::new();
    let mut words = Vec::new();
    let mut hist = vec![blank; decoder.config.context_size];
    for t in 0..n_frames {
        let frame = &enc_out[t * enc_d..(t + 1) * enc_d];
        for _ in 0..2 {
            let dv = decoder.predict_context(&hist);
            let logits = decoder.join_logits(frame, &dv);
            let (best_tok, _) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap_or((blank as usize, &0.0));
            let tok = best_tok as u32;
            if tok == blank {
                break;
            }
            tokens.push(tok);
            words.push(WordTimestamp {
                token_id: tok,
                start_sec: t as f32 * frame_sec,
                end_sec: (t + 1) as f32 * frame_sec,
            });
            hist.push(tok);
            if hist.len() > decoder.config.context_size {
                hist.remove(0);
            }
        }
    }
    let eou_prob = if n_frames > 0 {
        decoder.score_eou(&enc_out[(n_frames - 1) * enc_d..n_frames * enc_d])
    } else {
        0.0
    };
    TinyAsrTranscript {
        token_ids: tokens,
        words,
        eou_prob,
    }
}

/// Second-pass beam search transducer decoding (`beam = 4` default in TinyASR).
pub fn beam_search_transducer(
    decoder: &TinyAsrDecoder,
    enc_out: &[f32],
    n_frames: usize,
    beam_size: usize,
    frame_sec: f32,
) -> TinyAsrTranscript {
    let beam = beam_size.max(1);
    if beam == 1 {
        return greedy_transducer(decoder, enc_out, n_frames, frame_sec);
    }
    let enc_d = *decoder
        .config
        .encoder_dim
        .last()
        .unwrap_or(&decoder.config.decoder_dim);
    let blank = decoder.config.blank_id;
    let mut hyps: Vec<(Vec<u32>, Vec<WordTimestamp>, f32)> = vec![(Vec::new(), Vec::new(), 0.0)];

    for t in 0..n_frames {
        let frame = &enc_out[t * enc_d..(t + 1) * enc_d];
        let mut next_hyps = Vec::with_capacity(hyps.len() * beam);
        for (toks, ws, score) in &hyps {
            let dv = decoder.predict_context(toks);
            let lp = log_softmax(&decoder.join_logits(frame, &dv));
            let mut order: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (tok_u, logp) in order.into_iter().take(beam) {
                let tok = tok_u as u32;
                let mut nt = toks.clone();
                let mut nw = ws.clone();
                if tok != blank {
                    nt.push(tok);
                    nw.push(WordTimestamp {
                        token_id: tok,
                        start_sec: t as f32 * frame_sec,
                        end_sec: (t + 1) as f32 * frame_sec,
                    });
                }
                next_hyps.push((nt, nw, score + logp));
            }
        }
        next_hyps.sort_by(|a, b| b.2.total_cmp(&a.2));
        next_hyps.truncate(beam);
        hyps = next_hyps;
    }
    let (token_ids, words, _) = hyps.into_iter().next().unwrap_or_default();
    let eou_prob = if n_frames > 0 {
        decoder.score_eou(&enc_out[(n_frames - 1) * enc_d..n_frames * enc_d])
    } else {
        0.0
    };
    TinyAsrTranscript {
        token_ids,
        words,
        eou_prob,
    }
}

/// Chunked streaming TinyASR session retaining bounded left-context frames.
pub struct TinyAsrStream<'a> {
    encoder: &'a TinyAsrEncoder,
    decoder: &'a TinyAsrDecoder,
    left_context_buf: Vec<f32>,
    frames_seen: usize,
    emitted: Vec<u32>,
}

impl<'a> TinyAsrStream<'a> {
    pub fn new(encoder: &'a TinyAsrEncoder, decoder: &'a TinyAsrDecoder) -> Self {
        Self {
            encoder,
            decoder,
            left_context_buf: Vec::new(),
            frames_seen: 0,
            emitted: Vec::new(),
        }
    }

    pub fn push_fbank_chunk(
        &mut self,
        chunk: &[f32],
        n_frames: usize,
    ) -> anyhow::Result<TinyAsrTranscript> {
        let nm = self.encoder.config.n_mels;
        let max_ctx = self.encoder.config.left_context;
        let ctx_frames = self.left_context_buf.len() / nm;
        let mut combined = Vec::with_capacity((ctx_frames + n_frames) * nm);
        combined.extend_from_slice(&self.left_context_buf);
        combined.extend_from_slice(chunk);
        let total = ctx_frames + n_frames;
        let enc_out = self.encoder.forward(&combined, total)?;
        let enc_d = *self
            .encoder
            .config
            .encoder_dim
            .last()
            .unwrap_or(&self.encoder.config.decoder_dim);
        let new_enc = &enc_out[ctx_frames * enc_d..];
        let mut tr = greedy_transducer(self.decoder, new_enc, n_frames, 0.01);
        for w in &mut tr.words {
            w.start_sec += self.frames_seen as f32 * 0.01;
            w.end_sec += self.frames_seen as f32 * 0.01;
        }
        self.emitted.extend_from_slice(&tr.token_ids);
        self.frames_seen += n_frames;
        let keep = max_ctx.min(total);
        self.left_context_buf = combined[(total - keep) * nm..].to_vec();
        Ok(tr)
    }

    pub fn emitted_tokens(&self) -> &[u32] {
        &self.emitted
    }
}
