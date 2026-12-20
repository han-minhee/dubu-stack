//! `PipelineSession`: walks the stage list, threading hidden states through
//! backends and timing every backend call.
//!
//! Milestone-1 topology: the stage owning the embedding is stage 0 and the
//! stage owning the LM head may be any stage (with tied embeddings it is also
//! stage 0, so the final hidden state is routed back to it).

use std::time::{Duration, Instant};

use crate::backend::{Backend, BackendError, Positions};
use crate::plan::PipelinePlan;
use crate::sampler::greedy;
use crate::tensor::TensorData;

#[derive(Clone, Copy, Debug, Default)]
pub struct StageTiming {
    pub prefill: Duration,
    pub decode: Duration,
    pub decode_steps: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("stage count {stages} does not match plan ({plan})")]
    StageCountMismatch { stages: usize, plan: usize },
    #[error("plan has no stage owning the embedding / LM head where required")]
    MissingCapability,
    #[error(transparent)]
    Backend(#[from] BackendError),
}

pub struct PipelineSession {
    stages: Vec<Box<dyn Backend>>,
    plan: PipelinePlan,
    embed_stage: usize,
    head_stage: usize,
    pos: usize,
    timings: Vec<StageTiming>,
}

impl PipelineSession {
    pub fn new(stages: Vec<Box<dyn Backend>>, plan: PipelinePlan) -> Result<Self, SessionError> {
        if stages.len() != plan.stages.len() {
            return Err(SessionError::StageCountMismatch {
                stages: stages.len(),
                plan: plan.stages.len(),
            });
        }
        let embed_stage = plan
            .stages
            .iter()
            .position(|a| a.owns_embedding)
            .ok_or(SessionError::MissingCapability)?;
        let head_stage = plan
            .stages
            .iter()
            .position(|a| a.owns_head)
            .ok_or(SessionError::MissingCapability)?;
        let timings = vec![StageTiming::default(); stages.len()];
        Ok(Self {
            stages,
            plan,
            embed_stage,
            head_stage,
            pos: 0,
            timings,
        })
    }

    pub fn load(
        &mut self,
        gguf_path: &std::path::Path,
        cfg: &crate::config::ModelConfig,
    ) -> Result<(), SessionError> {
        for (stage, assignment) in self.stages.iter_mut().zip(&self.plan.stages) {
            stage.load(gguf_path, cfg, assignment)?;
        }
        Ok(())
    }

    /// Run the prompt through the pipeline; returns the first generated token.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, SessionError> {
        self.step(tokens, true)
    }

    /// Feed back one generated token; returns the next token.
    pub fn decode_step(&mut self, token: u32) -> Result<u32, SessionError> {
        self.step(&[token], false)
    }

    fn step(&mut self, tokens: &[u32], is_prefill: bool) -> Result<u32, SessionError> {
        let positions = Positions {
            start: self.pos,
            len: tokens.len(),
        };

        let mut hidden = self.timed(self.embed_stage, is_prefill, |s| s.embed(tokens))?;
        for i in 0..self.stages.len() {
            hidden = self.timed(i, is_prefill, |s| s.forward(hidden.clone(), positions))?;
        }
        let last = hidden.last_positions(1).map_err(BackendError::from)?;
        let logits = self.timed(self.head_stage, is_prefill, |s| s.lm_head(last.clone()))?;

        self.pos += tokens.len();
        if !is_prefill {
            for t in &mut self.timings {
                t.decode_steps += 1;
            }
        }
        let logits = logits.to_f32_vec().map_err(BackendError::from)?;
        Ok(greedy(&logits))
    }

    fn timed(
        &mut self,
        stage: usize,
        is_prefill: bool,
        f: impl FnOnce(&mut Box<dyn Backend>) -> Result<TensorData, BackendError>,
    ) -> Result<TensorData, SessionError> {
        let start = Instant::now();
        let out = f(&mut self.stages[stage])?;
        let dt = start.elapsed();
        let t = &mut self.timings[stage];
        if is_prefill {
            t.prefill += dt;
        } else {
            t.decode += dt;
        }
        Ok(out)
    }

    /// Start a new sequence: clears every backend's KV cache and the position.
    pub fn reset(&mut self) -> Result<(), SessionError> {
        for stage in &mut self.stages {
            stage.reset()?;
        }
        self.pos = 0;
        for t in &mut self.timings {
            *t = StageTiming::default();
        }
        Ok(())
    }

    pub fn stage_names(&self) -> Vec<String> {
        self.stages.iter().map(|s| s.name().to_string()).collect()
    }

    pub fn timings(&self) -> &[StageTiming] {
        &self.timings
    }
}
