//! Orchestrated composable sampling pipeline supporting grammar masking and raw logprobs.

use crate::engine::LcgRng;
use crate::engine::samplers::dry::apply_dry;
use crate::engine::samplers::filters::{
    apply_min_p, apply_top_n_sigma, apply_top_p, apply_typical_p, apply_xtc, compute_raw_logprobs,
    effective_dynatemp,
};
use crate::engine::samplers::mirostat::{MirostatV2State, sample_mirostat_v2};
use crate::engine::samplers::penalties::{apply_logit_bias, apply_penalties};
use crate::engine::samplers::{SampledToken, SamplerParams};
use crate::grammar::{GrammarError, GrammarSession};
use dubu_tokenizer::tokenizer::Tokenizer;
use std::collections::HashSet;

/// Stateful per-sequence sampler pipeline applying bias, penalties, DRY, grammar masks,
/// candidate filters, dynamic temperature, and Mirostat v2 / nucleus sampling.
#[derive(Debug, Clone)]
pub struct SamplerChain {
    pub params: SamplerParams,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub mirostat_state: MirostatV2State,
    dry_breakers: HashSet<u32>,
    work: Vec<f32>,
}

impl SamplerChain {
    pub fn new(params: SamplerParams, temperature: f32, top_k: usize, top_p: f32) -> Self {
        let mirostat_state = MirostatV2State::new(params.mirostat_tau);
        Self {
            params,
            temperature,
            top_k,
            top_p,
            mirostat_state,
            dry_breakers: HashSet::new(),
            work: Vec::new(),
        }
    }

    /// Resolve configured `dry_sequence_breakers` strings into matching vocabulary token IDs.
    pub fn resolve_dry_breakers(&mut self, tokenizer: &Tokenizer) {
        self.dry_breakers.clear();
        if self.params.dry_multiplier <= 0.0 || self.params.dry_sequence_breakers.is_empty() {
            return;
        }
        for id in 0..tokenizer.vocab_size() as u32 {
            let text = tokenizer.decode(&[id], false);
            if self
                .params
                .dry_sequence_breakers
                .iter()
                .any(|brk| !brk.is_empty() && text == *brk)
            {
                self.dry_breakers.insert(id);
            }
        }
    }

    /// Explicitly register DRY sequence breaker token IDs (useful in unit tests).
    pub fn with_dry_breaker_ids(mut self, ids: impl IntoIterator<Item = u32>) -> Self {
        self.dry_breakers.extend(ids);
        self
    }

    /// Sample the next token from `raw_logits`.
    ///
    /// Log-probabilities (`logprob`, `top_logprobs`) are always computed on the raw model
    /// distribution prior to penalties, temperature scaling, or grammar masking (vLLM V1 style).
    pub fn sample(
        &mut self,
        raw_logits: &[f32],
        recent_tokens: &[u32],
        rng: &mut LcgRng,
        grammar: Option<&GrammarSession>,
        want_logprobs: bool,
        top_logprobs_n: usize,
    ) -> Result<SampledToken, GrammarError> {
        if raw_logits.is_empty() {
            return Ok(SampledToken {
                token_id: 0,
                logprob: 0.0,
                top_logprobs: Vec::new(),
            });
        }

        self.work.clear();
        self.work.extend_from_slice(raw_logits);

        if !self.params.logit_bias.is_empty() {
            apply_logit_bias(&mut self.work, &self.params.logit_bias);
        }
        apply_penalties(
            &mut self.work,
            recent_tokens,
            self.params.penalty_last_n,
            self.params.repetition_penalty,
            self.params.frequency_penalty,
            self.params.presence_penalty,
        );
        if self.params.dry_multiplier > 0.0 {
            apply_dry(
                &mut self.work,
                recent_tokens,
                self.params.dry_multiplier,
                self.params.dry_base,
                self.params.dry_allowed_length,
                self.params.dry_penalty_last_n,
                &self.dry_breakers,
            );
        }
        if let Some(g) = grammar {
            g.apply_mask(&mut self.work)?;
        }

        let token_id = self.select_from_work(rng);
        let (logprob, top_logprobs) = if want_logprobs || top_logprobs_n > 0 {
            compute_raw_logprobs(raw_logits, token_id, top_logprobs_n)
        } else {
            (0.0, Vec::new())
        };
        Ok(SampledToken {
            token_id,
            logprob,
            top_logprobs,
        })
    }

    fn select_from_work(&mut self, rng: &mut LcgRng) -> u32 {
        if !self.temperature.is_finite() || self.temperature <= 0.0 {
            return argmax_clean(&self.work);
        }
        if let Some((pos_inf, _)) = self
            .work
            .iter()
            .enumerate()
            .find(|&(_, v)| v.is_infinite() && v.is_sign_positive())
        {
            return pos_inf as u32;
        }

        let mut pairs: Vec<(u32, f32)> = self
            .work
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.is_finite().then_some((i as u32, v)))
            .collect();
        if pairs.is_empty() {
            return 0;
        }
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        if self.params.top_n_sigma > 0.0 {
            apply_top_n_sigma(&mut pairs, self.params.top_n_sigma);
        }
        if self.top_k > 0 && self.top_k < pairs.len() {
            pairs.truncate(self.top_k);
        }

        let eff_temp = effective_dynatemp(
            &pairs,
            self.temperature,
            self.params.dynatemp_range,
            self.params.dynatemp_exponent,
        );
        let inv_t = 1.0 / eff_temp.max(1e-5);
        let max_l = pairs[0].1;
        let mut probs: Vec<(u32, f32)> = pairs
            .iter()
            .map(|&(id, l)| (id, ((l - max_l) * inv_t).exp()))
            .collect();
        let sum: f32 = probs.iter().map(|(_, p)| *p).sum();
        if !sum.is_finite() || sum <= 0.0 {
            return pairs[0].0;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }

        if self.params.mirostat == 2 {
            return sample_mirostat_v2(
                &probs,
                self.params.mirostat_tau,
                self.params.mirostat_eta,
                &mut self.mirostat_state,
                rng,
            );
        }

        if self.params.min_p > 0.0 {
            apply_min_p(&mut probs, self.params.min_p);
        }
        if self.params.typical_p < 1.0 {
            apply_typical_p(&mut probs, self.params.typical_p);
        }
        if self.top_p < 1.0 {
            apply_top_p(&mut probs, self.top_p);
        }
        if self.params.xtc_probability > 0.0 {
            apply_xtc(
                &mut probs,
                self.params.xtc_probability,
                self.params.xtc_threshold,
                rng,
            );
        }

        let renorm: f32 = probs.iter().map(|(_, p)| *p).sum();
        if renorm <= 0.0 || !renorm.is_finite() {
            return probs[0].0;
        }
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
}

fn argmax_clean(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (id, &v) in logits.iter().enumerate() {
        if v.is_infinite() && v.is_sign_positive() {
            return id as u32;
        }
        if v.is_finite() && v.total_cmp(&best_val).is_gt() {
            best_val = v;
            best_id = id as u32;
        }
    }
    best_id
}
