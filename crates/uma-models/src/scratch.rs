use uma_core::DType;
use uma_kernels::{GpuBuffer, UmaDevice, embedding, gemm, gemv};

use crate::config::ModelConfig;

/// Pre-allocated GPU activation scratch buffers: zero heap/VRAM allocations per generated token!
pub struct ExecutionScratch {
    pub max_batch: usize,
    pub ksplit: u32,
    pub x: GpuBuffer,
    pub residual: GpuBuffer,
    pub normed: GpuBuffer,
    pub q: GpuBuffer,
    pub k: GpuBuffer,
    pub v: GpuBuffer,
    pub attn_out: GpuBuffer,
    pub attn_split_out: GpuBuffer,
    pub gate: GpuBuffer,
    pub up: GpuBuffer,
    pub ffn_out: GpuBuffer,
    pub logits: GpuBuffer,
    pub argmax_out: GpuBuffer,
    pub partial_scratch: GpuBuffer,
    pub x_q8_qs: GpuBuffer,
    pub x_q8_scales: GpuBuffer,
    pub moe_router_logits: GpuBuffer,
    pub moe_probs: GpuBuffer,
    pub moe_accum: GpuBuffer,
}

impl ExecutionScratch {
    pub fn new(dev: &UmaDevice, cfg: &ModelConfig, max_batch: usize) -> Self {
        let max_batch = max_batch.max(1);
        let ksplit = dev.profile.q4k_ksplit.max(1);
        let f = &cfg.frontier;
        let hc_mult = match cfg.arch {
            crate::config::ModelArch::Qwen4 => f.qwen4.hc_mult.max(1),
            crate::config::ModelArch::DeepSeekV41 => f.deepseek41.hc_mult.max(1),
            _ => 1,
        };
        let stream_hidden = cfg.hidden_size * hc_mult;
        let max_head_dim = cfg
            .head_dim
            .max(f.gemma4.head_dim_global)
            .max(f.gemma4.head_dim_swa);
        let max_q_dim = (cfg.n_heads * max_head_dim * 2)
            .max(f.qwen4.ssm_k_heads * f.qwen4.ssm_d_k * 2 + f.qwen4.ssm_v_heads * f.qwen4.ssm_d_v)
            .max(f.deepseek41.q_lora_rank)
            .max(f.deepseek41.o_groups * f.deepseek41.o_group_rank)
            .max(cfg.q_dim());
        let max_kv_dim = (cfg.n_kv_heads * max_head_dim)
            .max(f.gemma4.n_kv_heads_global * max_head_dim)
            .max(f.deepseek41.kv_lora_rank + f.deepseek41.csa2_indexer_dim)
            .max(cfg.kv_dim());
        let max_inter = cfg
            .intermediate_size
            .max(cfg.expert_intermediate_size)
            .max(f.shared_intermediate_size)
            .max(f.gemma4.ple_dim * cfg.n_layers)
            .max(max_q_dim + 2 * max_kv_dim);
        let max_batch_proj = max_inter.max(max_q_dim).max(stream_hidden);
        let q8_words = (max_batch * max_batch_proj)
            .div_ceil(4)
            .next_multiple_of(4)
            .max(4);
        let q8_blocks = (max_batch * max_batch_proj).div_ceil(32).max(1);

        Self {
            max_batch,
            ksplit,
            x: dev.empty_f32(max_batch * stream_hidden),
            residual: dev.empty_f32(max_batch * stream_hidden),
            normed: dev.empty_f32(max_batch * stream_hidden),
            q: dev.empty_f32(max_batch * max_q_dim),
            k: dev.empty_f32(max_batch * max_kv_dim),
            v: dev.empty_f32(max_batch * max_kv_dim),
            attn_out: dev.empty_f32(max_batch * max_q_dim),
            attn_split_out: dev.empty_f32((8 * cfg.n_heads.max(1) * (max_head_dim + 2)).max(1)),
            gate: dev.empty_f32(max_batch * max_inter),
            up: dev.empty_f32(max_batch * max_inter),
            ffn_out: dev.empty_f32(max_batch * stream_hidden),
            logits: dev.empty_f32(cfg.vocab_size),
            argmax_out: dev.empty_u32(1),
            partial_scratch: dev
                .empty_f32((max_batch * max_batch_proj).max(cfg.vocab_size) * (ksplit as usize)),
            x_q8_qs: dev.empty_u32(q8_words),
            x_q8_scales: dev.empty_f32(q8_blocks),
            moe_router_logits: dev.empty_f32(max_batch * cfg.n_experts.max(1)),
            moe_probs: dev.empty_f32(max_batch * cfg.n_experts.max(1)),
            moe_accum: dev.empty_f32(max_batch * cfg.hidden_size),
        }
    }

    pub fn byte_len(&self) -> u64 {
        (self.x.byte_len()
            + self.residual.byte_len()
            + self.normed.byte_len()
            + self.q.byte_len()
            + self.k.byte_len()
            + self.v.byte_len()
            + self.attn_out.byte_len()
            + self.attn_split_out.byte_len()
            + self.gate.byte_len()
            + self.up.byte_len()
            + self.ffn_out.byte_len()
            + self.logits.byte_len()
            + self.argmax_out.byte_len()
            + self.partial_scratch.byte_len()
            + self.x_q8_qs.byte_len()
            + self.x_q8_scales.byte_len()
            + self.moe_router_logits.byte_len()
            + self.moe_probs.byte_len()
            + self.moe_accum.byte_len()) as u64
    }
}

/// Device-resident weight matrix supporting zero-copy F32/F16, Direct GGUF Q4_K, and UMA SoA Q4_K/Q4_0/Q8_0.
pub enum WeightMatrix {
    F32 {
        buf: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    F16Packed {
        buf: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q4_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        scales_per_row_u32: usize,
    },
    Q8_0SoA {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    Q4KSoA {
        qs: GpuBuffer,
        scales_mins: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q4KDirect {
        raw_u32: GpuBuffer,
        rows: usize,
        cols: usize,
    },
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match *self {
            Self::F32 { rows, .. }
            | Self::F16Packed { rows, .. }
            | Self::Q4_0SoA { rows, .. }
            | Self::Q8_0SoA { rows, .. }
            | Self::Q4KSoA { rows, .. }
            | Self::Q4KDirect { rows, .. } => rows,
        }
    }

    pub fn cols(&self) -> usize {
        match *self {
            Self::F32 { cols, .. }
            | Self::F16Packed { cols, .. }
            | Self::Q4_0SoA { cols, .. }
            | Self::Q8_0SoA { cols, .. }
            | Self::Q4KSoA { cols, .. }
            | Self::Q4KDirect { cols, .. } => cols,
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::F32 { .. } => DType::F32,
            Self::F16Packed { .. } => DType::F16,
            Self::Q4_0SoA { .. } => DType::Q4_0,
            Self::Q8_0SoA { .. } => DType::Q8_0,
            Self::Q4KSoA { .. } | Self::Q4KDirect { .. } => DType::Q4_K,
        }
    }

    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::F32 { buf, .. }
            | Self::F16Packed { buf, .. }
            | Self::Q4KDirect { raw_u32: buf, .. } => buf.byte_len() as u64,
            Self::Q4_0SoA { qs, scales, .. } | Self::Q8_0SoA { qs, scales, .. } => {
                (qs.byte_len() + scales.byte_len()) as u64
            }
            Self::Q4KSoA {
                qs, scales_mins, ..
            } => (qs.byte_len() + scales_mins.byte_len()) as u64,
        }
    }

    /// Dispatch linear projection using `Q8_1` activation quantization for `Q8_0` weights
    /// on `batch == 1` (`dp4a` GEMV) and `batch > gemv_max` (WMMA / Split-K `dp4a` GEMM).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        batch: usize,
    ) {
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
        {
            if batch == 1
                && dev.supports_native_dp4a
                && *rows >= 64
                && cols.is_multiple_of(32)
                && x.len.is_multiple_of(4)
                && qs.len.is_multiple_of(4)
            {
                gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
                gemv::gemv_q8_0_q8_1_b1(
                    dev,
                    qs,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
                return;
            }
            if batch > gemv_max {
                gemm::gemm_q8_0_soa_with_scratch(
                    dev,
                    qs,
                    scales,
                    x,
                    out,
                    Some(partial_scratch),
                    Some(x_q8_qs),
                    Some(x_q8_scales),
                    batch,
                    *rows,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
                return;
            }
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch linear projection `out = x * W^T` selecting GEMV (`<= dense_gemv_max_batch`)
    /// or tiled shared-memory GEMM (`> dense_gemv_max_batch`).
    pub fn linear(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if batch <= gemv_max {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemv::gemv_f32(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemv::gemv_f16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemv::gemv_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                        batch,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    // Use K-splitting only for decode/tiny-batch wide matrices exceeding LLC.
                    let use_ksplit = if *cols >= 2048
                        && (*rows * *cols) > (dev.profile.last_level_cache_bytes / 2)
                    {
                        dev.profile.q4k_ksplit
                    } else {
                        1
                    };
                    gemv::gemv_q4k_soa(
                        dev,
                        qs,
                        scales_mins,
                        x,
                        out,
                        Some(partial_scratch),
                        *rows,
                        *cols,
                        batch,
                        use_ksplit,
                    );
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q4k_direct(dev, raw_u32, x, out, *rows, *cols, batch);
                }
            }
        } else {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemm::gemm_f32(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemm::gemm_f16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Q4_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q4_0_soa(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *scales_per_row_u32,
                    );
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    rows,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                } => {
                    gemm::gemm_q8_0_soa_strided(
                        dev,
                        qs,
                        scales,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q4k_soa(dev, qs, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q4KDirect {
                    raw_u32,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q4k_direct(dev, raw_u32, x, out, *rows, *cols, batch.min(8));
                }
            }
        }
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`).
    pub fn embed_gather(
        &self,
        dev: &UmaDevice,
        token_ids: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) {
        match self {
            Self::F32 { buf, cols, .. } => {
                embedding::embedding_f32(dev, buf, token_ids, out, batch, *cols);
            }
            Self::F16Packed { buf, cols, .. } => {
                embedding::embedding_f16_packed(dev, buf, token_ids, out, batch, *cols);
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_strided(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                );
            }
            Self::Q4KSoA {
                qs,
                scales_mins,
                cols,
                ..
            } => {
                embedding::embedding_q4k_soa(dev, qs, scales_mins, token_ids, out, batch, *cols);
            }
            Self::Q4_0SoA { .. } | Self::Q4KDirect { .. } => {
                panic!("unsupported embedding dtype {:?}", self.dtype());
            }
        }
    }
}
