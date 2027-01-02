//! Conditional Flow Matching (CFM) `FlowHead` DiT estimator with Adaptive Projected Guidance
//! (APG) and `TeaCache` residual reuse for `inclusionAI/GroovaMusic`.

use super::GroovaMusicConfig;
use crate::models::diffusion::teacache::{TeaCacheDecision, TeaCacheHostState};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Momentum buffer for Adaptive Projected Guidance (APG).
#[derive(Debug, Clone)]
pub struct CfmMomentumBuffer {
    pub momentum: f32,
    pub running: Vec<f32>,
}

impl CfmMomentumBuffer {
    pub fn new(momentum: f32, len: usize) -> Self {
        Self {
            momentum,
            running: vec![0.0; len],
        }
    }

    pub fn update(&mut self, delta: &[f32]) {
        for (r, &d) in self.running.iter_mut().zip(delta.iter()) {
            *r = d + self.momentum * *r;
        }
    }
}

/// Compute `dot(pos, neg) / (||neg||^2 + 1e-8)` matching `groova/model/flow_matching.py`.
pub fn optimized_scale(pos: &[f32], neg: &[f32]) -> f32 {
    let dot: f32 = pos.iter().zip(neg.iter()).map(|(a, b)| a * b).sum();
    let sq: f32 = neg.iter().map(|b| b * b).sum::<f32>() + 1e-8;
    dot / sq
}

#[derive(Debug, Clone, Copy)]
pub struct ApgConfig {
    pub guidance_scale: f32,
    pub eta: f32,
    pub momentum: f32,
    pub norm_threshold: f32,
}

impl Default for ApgConfig {
    fn default() -> Self {
        Self {
            guidance_scale: 2.0,
            eta: 1.0,
            momentum: -0.75,
            norm_threshold: 2.5,
        }
    }
}

/// Combine conditional & unconditional CFM velocities using Adaptive Projected Guidance (APG).
pub fn apg_combine(
    cond: &[f32],
    uncond: &[f32],
    cfg: ApgConfig,
    mom: &mut CfmMomentumBuffer,
) -> Vec<f32> {
    let diff: Vec<f32> = cond.iter().zip(uncond.iter()).map(|(c, u)| c - u).collect();
    mom.update(&diff);
    let mut update = mom.running.clone();
    if cfg.norm_threshold > 0.0 {
        let norm = update.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > cfg.norm_threshold {
            let s = cfg.norm_threshold / norm;
            for v in &mut update {
                *v *= s;
            }
        }
    }
    let proj_s = optimized_scale(&update, cond);
    update
        .iter()
        .zip(cond.iter())
        .map(|(&u, &c)| {
            let parallel = proj_s * c;
            let ortho = u - parallel;
            c + (cfg.guidance_scale - 1.0) * (ortho + cfg.eta * parallel)
        })
        .collect()
}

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

fn rms_norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ms = x.iter().map(|v| v * v).sum::<f32>() / (x.len().max(1) as f32);
    let inv = (ms + 1e-6).sqrt().recip();
    x.iter().zip(w.iter()).map(|(a, b)| a * inv * b).collect()
}

#[derive(Debug, Clone)]
pub struct FlowHeadBlock {
    pub dim: usize,
    pub ffn_dim: usize,
    pub norm1: Vec<f32>,
    pub q_w: Vec<f32>,
    pub k_w: Vec<f32>,
    pub v_w: Vec<f32>,
    pub o_w: Vec<f32>,
    pub norm2: Vec<f32>,
    pub gate_w: Vec<f32>,
    pub up_w: Vec<f32>,
    pub down_w: Vec<f32>,
}

/// 16-layer `FlowHead` continuous acoustic patch estimator.
#[derive(Debug, Clone)]
pub struct GroovaFlowHead {
    pub config: GroovaMusicConfig,
    pub cond_proj_w: Vec<f32>,
    pub cond_proj_b: Vec<f32>,
    pub out_proj_w: Vec<f32>,
    pub blocks: Vec<FlowHeadBlock>,
}

impl GroovaFlowHead {
    pub fn new_synthetic(config: GroovaMusicConfig, seed: u64) -> Self {
        let mut st = seed.wrapping_add(0x4F1B_BCDC_2345_6789);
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
        let d = config.dit_hidden_dim;
        let f = config.dit_ffn_dim;
        let blocks = (0..config.dit_num_layers)
            .map(|_| FlowHeadBlock {
                dim: d,
                ffn_dim: f,
                norm1: vec![1.0; d],
                q_w: rng_vec(d * d, 0.08),
                k_w: rng_vec(d * d, 0.08),
                v_w: rng_vec(d * d, 0.08),
                o_w: rng_vec(d * d, 0.08),
                norm2: vec![1.0; d],
                gate_w: rng_vec(f * d, 0.08),
                up_w: rng_vec(f * d, 0.08),
                down_w: rng_vec(d * f, 0.08),
            })
            .collect();
        Self {
            cond_proj_w: rng_vec(d * config.feat_dim, 0.08),
            cond_proj_b: vec![0.0; d],
            out_proj_w: rng_vec(config.feat_dim * d, 0.08),
            blocks,
            config,
        }
    }

    pub fn predict_velocity(&self, x_t: &[f32], t: f32, cond: &[f32]) -> Vec<f32> {
        let d = self.config.dit_hidden_dim;
        let mut h = matvec(&self.cond_proj_w, x_t, d, self.config.feat_dim);
        for i in 0..d {
            h[i] += self.cond_proj_b[i] + cond[i] + (t * std::f32::consts::PI).sin() * 0.05;
        }
        for (l_idx, blk) in self.blocks.iter().enumerate() {
            let hn = rms_norm(&h, &blk.norm1);
            let q = matvec(&blk.q_w, &hn, d, d);
            let k = matvec(&blk.k_w, &hn, d, d);
            let v = matvec(&blk.v_w, &hn, d, d);
            let cond_gate = if l_idx < self.config.cond_free_layers {
                1.0
            } else {
                0.85
            };
            let dot = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f32>() / (d as f32).sqrt();
            let w_attn = (dot.clamp(-10.0, 10.0)).tanh() * cond_gate;
            let attn: Vec<f32> = v.into_iter().map(|vv| vv * w_attn).collect();
            let ao = matvec(&blk.o_w, &attn, d, d);
            for (a, b) in h.iter_mut().zip(ao.iter()) {
                *a += *b;
            }
            let fn_in = rms_norm(&h, &blk.norm2);
            let g = matvec(&blk.gate_w, &fn_in, blk.ffn_dim, d);
            let u = matvec(&blk.up_w, &fn_in, blk.ffn_dim, d);
            let act: Vec<f32> = g.iter().zip(u.iter()).map(|(&a, &b)| silu(a) * b).collect();
            let ffn = matvec(&blk.down_w, &act, d, blk.ffn_dim);
            for (a, b) in h.iter_mut().zip(ffn.iter()) {
                *a += *b;
            }
        }
        matvec(&self.out_proj_w, &h, self.config.feat_dim, d)
    }

    /// Run Euler CFM ODE integration with APG and optional TeaCache residual reuse.
    pub fn sample_patch(
        &self,
        init_noise: &[f32],
        cond: &[f32],
        steps: usize,
        apg: ApgConfig,
        mut teacache: Option<&mut TeaCacheHostState>,
    ) -> Vec<f32> {
        let n_steps = steps.max(1);
        let dt = 1.0 / (n_steps as f32);
        let mut x = init_noise.to_vec();
        let zero_cond = vec![0.0f32; cond.len()];
        let mut mom = CfmMomentumBuffer::new(apg.momentum, x.len());
        let zeros_in = vec![0.0f32; x.len()];
        for s in 0..n_steps {
            let t = s as f32 * dt;
            let t_sig = [t, t.sin(), t.cos(), (t * 2.0).sin()];
            let vel = if let Some(tc) = teacache.as_deref_mut()
                && tc.decide(s, n_steps, &t_sig) == TeaCacheDecision::ReuseCached
            {
                let mut v = vec![0.0f32; x.len()];
                let _ = tc.apply_residual(&mut v);
                v
            } else {
                let v_c = self.predict_velocity(&x, t, cond);
                let v_u = self.predict_velocity(&x, t, &zero_cond);
                let v = apg_combine(&v_c, &v_u, apg, &mut mom);
                if let Some(tc) = teacache.as_deref_mut() {
                    let _ = tc.store_residual(&v, &zeros_in);
                }
                v
            };
            for (xi, &vi) in x.iter_mut().zip(vel.iter()) {
                *xi += dt * vi;
            }
        }
        x
    }

    /// Run Euler CFM ODE integration with APG and opt-in TaylorSeer finite-difference
    /// residual forecasting (auto-disabled for `<= 4` steps).
    pub fn sample_patch_with_taylorseer(
        &self,
        init_noise: &[f32],
        cond: &[f32],
        steps: usize,
        apg: ApgConfig,
        taylor_cfg: crate::models::diffusion::teacache::TaylorSeerConfig,
    ) -> (
        Vec<f32>,
        crate::models::diffusion::teacache::TaylorSeerStats,
    ) {
        use crate::models::diffusion::teacache::{
            TaylorSeerStats, TeaCacheHostState, resolve_taylorseer_cache,
        };
        let n_steps = steps.max(1);
        let (enabled, resolved, tc_cfg) = resolve_taylorseer_cache(taylor_cfg, n_steps);
        if !enabled {
            let out = self.sample_patch(init_noise, cond, n_steps, apg, None);
            return (out, TaylorSeerStats::auto_disabled(n_steps));
        }
        let mut tc = TeaCacheHostState::new_with_taylorseer(tc_cfg, resolved);
        let out = self.sample_patch(init_noise, cond, n_steps, apg, Some(&mut tc));
        (out, tc.taylor_stats())
    }
}
