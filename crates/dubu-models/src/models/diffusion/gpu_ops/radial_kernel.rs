//! Block-sparse Radial Attention GPU kernel driven by [`RadialBlockSchedule`].
//!
//! Uploads per-query active KV block spans in CSR format (`span_offsets`, `span_starts`,
//! `span_ends`) and executes online-softmax bidirectional attention strictly over active
//! block pairs so inactive `(q_block, k_block)` pairs are never fetched or scored.
//!
//! Supports optional joint `[prefix, video]` sequences via `prefix_tokens`:
//! - Prefix queries attend to all KV positions (`0..m_kv`).
//! - Video queries (`q >= prefix_tokens`) always attend to all prefix keys (`0..prefix_tokens`)
//!   plus only their scheduled radial video KV blocks (`prefix_tokens + kv_block * block_size`).

use anyhow::Result;
use cubecl::prelude::*;

use crate::models::diffusion::radial_attn::RadialBlockSchedule;
use dubu_kernels::kernels::{Device, GpuBuffer};

/// GPU-resident CSR block-skip schedule for [`radial_bidirectional_attention_gpu`].
pub struct GpuRadialSchedule {
    pub block_size: usize,
    pub num_blocks: usize,
    pub total_tokens: usize,
    pub active_blocks: usize,
    pub total_blocks: usize,
    pub density: f64,
    pub theoretical_speedup: f64,
    /// Length `num_blocks + 1`; query block `qb` owns spans `span_offsets[qb]..span_offsets[qb+1]`.
    pub span_offsets: GpuBuffer,
    /// Inclusive start block index of each active KV span.
    pub span_starts: GpuBuffer,
    /// Exclusive end block index of each active KV span.
    pub span_ends: GpuBuffer,
}

impl GpuRadialSchedule {
    /// Upload a host [`RadialBlockSchedule`] into compact CSR `u32` GPU buffers.
    pub fn from_schedule(dev: &Device, schedule: &RadialBlockSchedule) -> Result<Self> {
        let (offsets, starts, ends) = schedule.to_csr_spans()?;
        let safe_starts = if starts.is_empty() {
            vec![0u32]
        } else {
            starts
        };
        let safe_ends = if ends.is_empty() { vec![0u32] } else { ends };
        Ok(Self {
            block_size: schedule.block_size,
            num_blocks: schedule.num_blocks,
            total_tokens: schedule.total_tokens,
            active_blocks: schedule.active_blocks,
            total_blocks: schedule.total_blocks,
            density: schedule.density,
            theoretical_speedup: schedule.theoretical_speedup,
            span_offsets: dev.create_u32(&offsets),
            span_starts: dev.create_u32(&safe_starts),
            span_ends: dev.create_u32(&safe_ends),
        })
    }
}

#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn radial_bidirectional_sdpa_kernel(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    span_offsets: &[u32],
    span_starts: &[u32],
    span_ends: &[u32],
    m_q: u32,
    m_kv: u32,
    prefix_tokens: u32,
    block_size: u32,
    num_blocks: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    scale: f32,
) {
    let q_idx = CUBE_POS_X;
    let head = CUBE_POS_Y;
    let d = UNIT_POS_X;
    if q_idx >= m_q || head >= n_heads || d >= head_dim {
        return;
    }

    let gqa = n_heads / n_kv_heads;
    let kv_head = head / gqa;
    let q_base = ((q_idx * n_heads + head) * head_dim) as usize;
    let kv_row_stride = (n_kv_heads * head_dim) as usize;
    let kv_head_off = (kv_head * head_dim) as usize;

    let q_d = q[q_base + d as usize];
    let mut m_run = f32::new(-3.402_823_5e38);
    let mut l_run = f32::new(0.0);
    let mut acc = f32::new(0.0);

    // 1. Prefix tokens attend densely to all KV; video tokens attend densely to prefix KV.
    let dense_end = select(q_idx < prefix_tokens, m_kv, prefix_tokens);
    let mut kv_pos = 0u32;
    while kv_pos < dense_end {
        let k_base = (kv_pos as usize) * kv_row_stride + kv_head_off;
        let mut dot = f32::new(0.0);
        for j in 0..head_dim {
            dot += q[q_base + j as usize] * k[k_base + j as usize];
        }
        let s = dot * scale;
        let m_new = f32::max(m_run, s);
        let alpha = (m_run - m_new).exp();
        let p = (s - m_new).exp();
        acc = acc * alpha + p * v[k_base + d as usize];
        l_run = l_run * alpha + p;
        m_run = m_new;
        kv_pos += 1u32;
    }

    // 2. For video query tokens, iterate strictly over active radial KV block spans.
    if q_idx >= prefix_tokens && block_size > 0u32 && num_blocks > 0u32 {
        let video_q = q_idx - prefix_tokens;
        let q_blk = video_q / block_size;
        if q_blk < num_blocks {
            let s_begin = span_offsets[q_blk as usize];
            let s_end = span_offsets[(q_blk + 1u32) as usize];
            let video_kv_len = select(m_kv > prefix_tokens, m_kv - prefix_tokens, 0u32);
            let mut si = s_begin;
            while si < s_end {
                let b_start = span_starts[si as usize];
                let b_end = span_ends[si as usize];
                let tok_start = b_start * block_size;
                let tok_end_raw = b_end * block_size;
                let tok_end = select(tok_end_raw < video_kv_len, tok_end_raw, video_kv_len);
                let mut vk = tok_start;
                while vk < tok_end {
                    let kv_i = prefix_tokens + vk;
                    let k_base = (kv_i as usize) * kv_row_stride + kv_head_off;
                    let mut dot = f32::new(0.0);
                    for j in 0..head_dim {
                        dot += q[q_base + j as usize] * k[k_base + j as usize];
                    }
                    let s = dot * scale;
                    let m_new = f32::max(m_run, s);
                    let alpha = (m_run - m_new).exp();
                    let p = (s - m_new).exp();
                    acc = acc * alpha + p * v[k_base + d as usize];
                    l_run = l_run * alpha + p;
                    m_run = m_new;
                    vk += 1u32;
                }
                si += 1u32;
            }
        }
    }

    let _ = q_d;
    let inv_l = select(l_run > f32::new(0.0), f32::new(1.0) / l_run, f32::new(0.0));
    out[q_base + d as usize] = acc * inv_l;
}

/// Launch block-sparse GPU bidirectional attention strictly visiting active spans in `radial`.
///
/// `prefix_tokens` specifies leading non-video tokens (e.g., text prompt tokens in joint
/// `[text, video]` DiT sequences) that attend densely and act as dense sinks for video tokens.
#[allow(clippy::too_many_arguments)]
pub fn radial_bidirectional_attention_gpu(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    prefix_tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    radial: &GpuRadialSchedule,
) {
    if m_q == 0 || m_kv == 0 || n_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
        return;
    }
    debug_assert!(m_q <= 65535, "radial attention m_q exceeds grid_x limit");
    let dim = (head_dim as u32)
        .max(dev.profile.plane_dim.min(32))
        .min(dev.max_units_per_cube);
    unsafe {
        radial_bidirectional_sdpa_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(m_q as u32, n_heads as u32, 1),
            CubeDim::new_1d(dim),
            q.as_arg(),
            k.as_arg(),
            v.as_arg(),
            out.as_arg(),
            radial.span_offsets.as_arg(),
            radial.span_starts.as_arg(),
            radial.span_ends.as_arg(),
            m_q as u32,
            m_kv as u32,
            prefix_tokens.min(m_q).min(m_kv) as u32,
            radial.block_size as u32,
            radial.num_blocks as u32,
            n_heads as u32,
            n_kv_heads as u32,
            head_dim as u32,
            scale,
        );
    }
    dev.record_launch();
}
