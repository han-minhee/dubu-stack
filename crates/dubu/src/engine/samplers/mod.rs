//! Composable pure-Rust anti-repetition sampler chain (logit bias, penalties, DRY,
//! Top-N-Sigma, Min-P, Typical-P, XTC, dynamic temperature, and Mirostat v2).

use serde::{Deserialize, Serialize};

mod chain;
mod dry;
mod filters;
mod mirostat;
mod penalties;
#[cfg(test)]
mod tests;

pub use chain::SamplerChain;
pub use filters::compute_raw_logprobs;
pub use mirostat::MirostatV2State;

fn default_one_f32() -> f32 {
    1.0
}

fn default_penalty_last_n() -> usize {
    64
}

fn default_dry_base() -> f32 {
    1.75
}

fn default_dry_allowed_len() -> usize {
    2
}

fn default_dry_last_n() -> isize {
    -1
}

fn default_dry_breakers() -> Vec<String> {
    vec!["\n".into(), ":".into(), "\"".into(), "*".into()]
}

fn default_xtc_threshold() -> f32 {
    0.1
}

fn default_mirostat_tau() -> f32 {
    5.0
}

fn default_mirostat_eta() -> f32 {
    0.1
}

/// Optional extended sampling parameters layered on top of `(temperature, top_k, top_p)`.
///
/// All defaults are neutral no-ops so existing callers preserve exact legacy behavior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SamplerParams {
    pub min_p: f32,
    pub typical_p: f32,
    pub top_n_sigma: f32,
    pub repetition_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub penalty_last_n: usize,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: isize,
    pub dry_sequence_breakers: Vec<String>,
    pub xtc_probability: f32,
    pub xtc_threshold: f32,
    /// `0` = disabled, `2` = Mirostat v2.
    pub mirostat: u8,
    pub mirostat_tau: f32,
    pub mirostat_eta: f32,
    pub dynatemp_range: f32,
    pub dynatemp_exponent: f32,
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            min_p: 0.0,
            typical_p: default_one_f32(),
            top_n_sigma: 0.0,
            repetition_penalty: default_one_f32(),
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            penalty_last_n: default_penalty_last_n(),
            dry_multiplier: 0.0,
            dry_base: default_dry_base(),
            dry_allowed_length: default_dry_allowed_len(),
            dry_penalty_last_n: default_dry_last_n(),
            dry_sequence_breakers: default_dry_breakers(),
            xtc_probability: 0.0,
            xtc_threshold: default_xtc_threshold(),
            mirostat: 0,
            mirostat_tau: default_mirostat_tau(),
            mirostat_eta: default_mirostat_eta(),
            dynatemp_range: 0.0,
            dynatemp_exponent: default_one_f32(),
            logit_bias: Vec::new(),
        }
    }
}

impl SamplerParams {
    /// Returns `true` when every extended sampler knob is at its neutral default.
    pub fn is_default_chain(&self) -> bool {
        self.min_p <= 0.0
            && self.typical_p >= 1.0
            && self.top_n_sigma <= 0.0
            && (self.repetition_penalty - 1.0).abs() <= f32::EPSILON
            && self.frequency_penalty == 0.0
            && self.presence_penalty == 0.0
            && self.dry_multiplier <= 0.0
            && self.xtc_probability <= 0.0
            && self.mirostat == 0
            && self.dynatemp_range <= 0.0
            && self.logit_bias.is_empty()
    }
}

/// Top alternative token and its raw log-probability (`ln p`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TopLogprob {
    pub token_id: u32,
    pub logprob: f32,
}

/// Result emitted by [`SamplerChain::sample`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampledToken {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<TopLogprob>,
}
