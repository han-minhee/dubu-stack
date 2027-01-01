use crate::models::config::ModelConfig;
use dubu_kernels::kernels::{Device, GpuBuffer, sampling};

pub mod batch_sample;
mod dequant;
mod linear;
#[cfg(test)]
mod tests;
mod weight_matrix;

pub use weight_matrix::HostMatrixLayout;
pub use weight_matrix::HostSpilledMatrix;
pub use weight_matrix::WeightMatrix;
pub use weight_matrix::use_dp4a_gemv;
pub use weight_matrix::use_dp4a_unfused_gemv;

pub const SAMPLE_MAX_CANDIDATES: usize = 4096;

pub const SAMPLE_MAX_FILTER_CUBES: usize = 64;

pub const MAX_SPEC_VERIFY: usize = 16;

/// Pre-allocated GPU scratch buffers for a single Inkling 2 / Inkling 2 Loop visit (zero allocs per token).
pub struct Inkling2VisitScratch {
    pub cap_batch: usize,
    pub cap_ctrl_rank: usize,
    pub depth_mix_out: GpuBuffer,
    pub ctrl_out: GpuBuffer,
    pub lc_msgs: GpuBuffer,
    pub normed: [GpuBuffer; 3],
    pub k_raw: GpuBuffer,
    pub v_raw: GpuBuffer,
    pub k_dyn: GpuBuffer,
    pub v_dyn: GpuBuffer,
    pub k_conv_out: GpuBuffer,
    pub v_conv_out: GpuBuffer,
    pub q_clipped: GpuBuffer,
    pub k_clipped: GpuBuffer,
    pub v_normed: GpuBuffer,
    pub r_raw: GpuBuffer,
    pub r_clipped: GpuBuffer,
    pub sink_logits: GpuBuffer,
    pub attn_gate: GpuBuffer,
    pub attn_post_out: GpuBuffer,
    pub ffn_mixed: GpuBuffer,
    pub moe_raw: GpuBuffer,
    pub visit_out_a: GpuBuffer,
    pub visit_out_b: GpuBuffer,
    pub prelude_cur: GpuBuffer,
    pub lc_gcat: GpuBuffer,
    pub lc_gate: GpuBuffer,
    pub lc_gain: GpuBuffer,
    pub lc_forget: GpuBuffer,
    pub final_cur: GpuBuffer,
    pub last_h: GpuBuffer,
    pub bank_slots: Vec<GpuBuffer>,
}

/// Pre-allocated GPU activation scratch buffers: zero heap/VRAM allocations per generated token!
pub use dubu_core::core::MAX_SPEC_VERIFY_K;

/// Maximum concurrent active decode slots supported by continuous batching (`1..=64`).
pub const MAX_DECODE_BATCH: usize = 64;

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
    pub verify_logits: GpuBuffer,
    pub token_ids_buf: GpuBuffer,
    pub argmax_out: GpuBuffer,
    pub argmax_stage1_vals: GpuBuffer,
    pub argmax_stage1_idxs: GpuBuffer,
    pub batch_argmax_out: GpuBuffer,
    pub cand_wg_counts: GpuBuffer,
    pub cand_wg_offsets: GpuBuffer,
    pub cand_total: GpuBuffer,
    pub cand_ids: GpuBuffer,
    pub cand_vals: GpuBuffer,
    pub batch_sample_inv_temps: GpuBuffer,
    pub batch_sample_seeds: GpuBuffer,
    pub batch_sample_windows: GpuBuffer,
    pub batch_sample_wg_counts: GpuBuffer,
    pub batch_sample_cand_ids: GpuBuffer,
    pub batch_sample_cand_vals: GpuBuffer,
    pub partial_scratch: GpuBuffer,
    pub x_q8_qs: GpuBuffer,
    pub x_q8_scales: GpuBuffer,
    pub x_q8_qs_alt: GpuBuffer,
    pub x_q8_scales_alt: GpuBuffer,
    pub x_q8_sums: GpuBuffer,
    pub x_q8_sums_alt: GpuBuffer,
    pub moe_router_logits: GpuBuffer,
    pub moe_probs: GpuBuffer,
    pub moe_accum: GpuBuffer,
    pub lora_h: GpuBuffer,
    // Qwen 4 persistent zero-alloc scratch
    pub q4_xn: GpuBuffer,
    pub q4_hc_lo_inj: GpuBuffer,
    pub q4_hc_lo: GpuBuffer,
    pub q4_hc_inj: GpuBuffer,
    pub q4_hc_gate: GpuBuffer,
    pub q4_cur: GpuBuffer,
    pub q4_block_out: GpuBuffer,
    pub q4_ba: GpuBuffer,
    pub q4_dn_q: GpuBuffer,
    pub q4_dn_k: GpuBuffer,
    pub q4_dn_v: GpuBuffer,
    pub q4_dn_beta: GpuBuffer,
    pub q4_dn_g: GpuBuffer,
    pub q4_dn_out: GpuBuffer,
    pub q4_wy_w: GpuBuffer,
    pub q4_wy_u: GpuBuffer,
    pub q4_wy_gcum: GpuBuffer,
    pub q4_wy_m: GpuBuffer,
    pub q4_q_gate: GpuBuffer,
    pub q4_idx_q: GpuBuffer,
    pub q4_idx_k: GpuBuffer,
    pub q4_qsa_scores: GpuBuffer,
    pub q4_qsa_sel_pos: GpuBuffer,
    pub q4_qsa_sel_cnt: GpuBuffer,
    pub q4_moe_top_idx: GpuBuffer,
    pub q4_moe_top_w: GpuBuffer,
    pub q4_moe_act_qs: GpuBuffer,
    pub q4_moe_act_sc: GpuBuffer,
    pub moe_act_q8_sums: GpuBuffer,
    pub q4_moe_act: GpuBuffer,
    pub q4_moe_act_rot: GpuBuffer,
    pub q4_moe_expert_offsets: GpuBuffer,
    pub q4_moe_sorted_tok: GpuBuffer,
    pub q4_moe_sorted_w: GpuBuffer,
    pub q4_moe_slot_to_sorted: GpuBuffer,
    pub q4_moe_grouped_x_qs: GpuBuffer,
    pub q4_moe_grouped_x_sc: GpuBuffer,
    pub q4_moe_grouped_out: GpuBuffer,
    pub q4_moe_sh_out: GpuBuffer,
    pub q4_moe_sh_gate: GpuBuffer,
    pub q4_ple_k: GpuBuffer,
    pub q4_ple_q: GpuBuffer,
    pub q4_ple_v: GpuBuffer,
    pub q4_ple_conv: GpuBuffer,
    pub q4_ple_emb: GpuBuffer,
    pub q4_mtp_prev_hc: GpuBuffer,
    pub q4_mtp_te: GpuBuffer,
    pub q4_mtp_te_n: GpuBuffer,
    pub q4_mtp_hs_n: GpuBuffer,
    pub q4_mtp_te_rep: GpuBuffer,
    pub q4_mtp_eh_in: GpuBuffer,
    // Fixed 16-byte GPU step metadata buffer (e.g. indirect token position for whole-model graphs).
    pub step_meta: GpuBuffer,
    // Multi-slot batched decode tables
    pub batch_block_tables: GpuBuffer,
    pub batch_positions: GpuBuffer,
    pub batch_seq_lens: GpuBuffer,
    // Compact b=1 decode comm staging (fixed h-sized buffers never inflated by prefill batches)
    pub comm_b1_len: usize,
    pub comm_b1_bf16_tx: GpuBuffer,
    pub comm_b1_bf16_rx: GpuBuffer,
    pub comm_b1_f32: GpuBuffer,
    // MiniMax M3.1-Flash zero-alloc scratch
    pub mm_normed_fwht: GpuBuffer,
    pub mm_q_rot: GpuBuffer,
    pub mm_attn_out_rot: GpuBuffer,
    pub mm_attn_partial_out: GpuBuffer,
    pub mm_attn_partial_ml: GpuBuffer,
    pub mm_iq: GpuBuffer,
    pub mm_iq_rot: GpuBuffer,
    pub mm_ik: GpuBuffer,
    pub mm_msa_scores: GpuBuffer,
    pub mm_msa_sel_blocks: GpuBuffer,
    pub mm_msa_stage_vals: GpuBuffer,
    pub mm_msa_stage_idxs: GpuBuffer,
    pub mm_msa_sel_pos: GpuBuffer,
    pub mm_msa_sel_cnt: GpuBuffer,
    pub mm_moe_top_idx: GpuBuffer,
    pub mm_moe_top_w: GpuBuffer,
    pub mm_moe_act: GpuBuffer,
    pub mm_moe_act_rot: GpuBuffer,
    pub mm_shared_out: GpuBuffer,
    pub mm_dense_act_rot: GpuBuffer,
    pub mm_comm_buf: GpuBuffer,
    pub mm_comm_bf16_tx: GpuBuffer,
    pub mm_comm_bf16_rx: GpuBuffer,
    pub mm_comm_bf16_tx_host: Vec<u8>,
    pub mm_comm_bf16_rx_host: Vec<u8>,
    pub mm_moe_slot_out: GpuBuffer,
    pub mm_moe_tile_meta: GpuBuffer,
    pub mm_moe_tile_count: GpuBuffer,
    pub mm_moe_super_meta: GpuBuffer,
    pub mm_moe_super_count: GpuBuffer,
    pub mm_comm_host: Vec<f32>,
    // HY4-Flash zero-alloc scratch
    pub hy4_hc_mixes: GpuBuffer,
    pub hy4_hc_pre: GpuBuffer,
    pub hy4_hc_post: GpuBuffer,
    pub hy4_cur: GpuBuffer,
    pub hy4_block_out: GpuBuffer,
    pub hy4_q_a: GpuBuffer,
    pub hy4_q_nope: GpuBuffer,
    pub hy4_q_pe: GpuBuffer,
    pub hy4_q_abs: GpuBuffer,
    pub hy4_q_gate: GpuBuffer,
    pub hy4_idx_q: GpuBuffer,
    pub hy4_idx_w: GpuBuffer,
    pub hy4_idx_k: GpuBuffer,
    pub hy4_idx_iv: GpuBuffer,
    pub hy4_idx_ig: GpuBuffer,
    pub hy4_idx_scores: GpuBuffer,
    pub hy4_idx_sel_pos: GpuBuffer,
    pub hy4_idx_sel_cnt: GpuBuffer,
    pub hy4_moe_top_idx: GpuBuffer,
    pub hy4_moe_top_w: GpuBuffer,
    pub hy4_moe_act: GpuBuffer,
    pub hy4_latent_in: GpuBuffer,
    pub hy4_latent_out: GpuBuffer,
    pub hy4_shexp_out: GpuBuffer,
    pub hy4_engram_rows: GpuBuffer,
    pub hy4_engram_valid: GpuBuffer,
    pub hy4_engram_normed: GpuBuffer,
    pub hy4_engram_kv: GpuBuffer,
    pub hy4_engram_bias: GpuBuffer,
    pub hy4_engram_gate: GpuBuffer,
    pub hy4_mtp_h: GpuBuffer,
    pub moe_spec_expert_budget: Option<usize>,
    pub inkling2_visit: Option<Inkling2VisitScratch>,
}

impl ExecutionScratch {
    pub fn new(dev: &Device, cfg: &ModelConfig, max_batch: usize) -> Self {
        let max_batch = max_batch.max(1);
        let ksplit = dev.profile.q4k_ksplit.max(1);
        let f = &cfg.frontier;
        let hc_mult = match cfg.arch {
            crate::models::config::ModelArch::Qwen4 => f.qwen4.hc_mult.max(1),
            crate::models::config::ModelArch::DeepSeekV41 => f.deepseek41.hc_mult.max(1),
            crate::models::config::ModelArch::Hy4Flash => f.hy4.hc_mult.max(1),
            crate::models::config::ModelArch::Ernie55 => f.ernie55.hc_mult.max(1),
            crate::models::config::ModelArch::NemoChonk => f.nemochonk.hc_mult.max(1),
            _ => 1,
        };
        let stream_hidden = cfg.hidden_size * hc_mult;
        let is_gemma4 = cfg.arch == crate::models::config::ModelArch::Gemma4;
        let is_qwen4 = cfg.arch == crate::models::config::ModelArch::Qwen4;
        let is_dsv41 = cfg.arch == crate::models::config::ModelArch::DeepSeekV41;
        let is_hy4 = cfg.arch == crate::models::config::ModelArch::Hy4Flash;
        let is_ernie55 = cfg.arch == crate::models::config::ModelArch::Ernie55;
        let is_ling3 = cfg.arch == crate::models::config::ModelArch::Ling3;
        let is_nemochonk = cfg.arch == crate::models::config::ModelArch::NemoChonk;
        let is_mm = cfg.arch == crate::models::config::ModelArch::MiniMaxM3;
        let is_inkling = matches!(
            cfg.arch,
            crate::models::config::ModelArch::Inkling2
                | crate::models::config::ModelArch::Inkling2Loop
        );
        let max_head_dim = cfg
            .head_dim
            .max(if is_gemma4 {
                f.gemma4.head_dim_global.max(f.gemma4.head_dim_swa)
            } else {
                0
            })
            .max(if is_hy4 { f.hy4.kv_lora_rank } else { 0 })
            .max(if is_ernie55 {
                f.ernie55
                    .hca_head_dim
                    .max(f.ernie55.kv_lora_rank + f.rope_dim)
            } else {
                0
            })
            .max(if is_ling3 {
                f.ling3.kv_lora_rank + f.ling3.qk_rope_head_dim
            } else {
                0
            });
        let hy4_max_nh = if is_hy4 {
            cfg.n_heads
                .max(f.hy4.head_counts.iter().copied().max().unwrap_or(0))
                .max(1)
        } else {
            cfg.n_heads.max(1)
        };
        let needs_gated_q = is_qwen4
            || is_mm
            || is_hy4
            || is_ernie55
            || is_nemochonk
            || is_inkling
            || is_dsv41
            || is_ling3;
        let max_q_dim = (hy4_max_nh * max_head_dim * if needs_gated_q { 2 } else { 1 })
            .max(if is_qwen4 {
                f.qwen4.ssm_k_heads * f.qwen4.ssm_d_k * 2
                    + f.qwen4.ssm_v_heads * (f.qwen4.ssm_d_v * 2 + 2)
            } else {
                0
            })
            .max(if is_dsv41 {
                f.deepseek41
                    .q_lora_rank
                    .max(f.deepseek41.o_groups * f.deepseek41.o_group_rank)
            } else {
                0
            })
            .max(if is_ernie55 {
                f.ernie55.o_groups * f.ernie55.o_lora_rank
            } else {
                0
            })
            .max(if is_hy4 {
                hy4_max_nh * f.hy4.kv_lora_rank.max(max_head_dim)
            } else {
                0
            })
            .max(if is_ling3 {
                hy4_max_nh * (f.ling3.kv_lora_rank + f.ling3.qk_rope_head_dim)
            } else {
                0
            })
            .max(cfg.q_dim());
        let max_kv_dim = if is_gemma4 {
            (f.gemma4.n_kv_heads_swa * f.gemma4.head_dim_swa)
                .max(f.gemma4.n_kv_heads_global * f.gemma4.head_dim_global)
                .max(cfg.kv_dim())
        } else {
            (cfg.n_kv_heads * max_head_dim)
                .max(if is_dsv41 {
                    f.deepseek41.kv_lora_rank + f.deepseek41.csa2_indexer_dim
                } else {
                    0
                })
                .max(if is_ernie55 {
                    f.ernie55.kv_lora_rank + f.rope_dim
                } else {
                    0
                })
                .max(if is_ling3 {
                    f.ling3.kv_lora_rank + f.ling3.qk_rope_head_dim
                } else {
                    0
                })
                .max(cfg.kv_dim())
        };
        let wqkv_rows = if is_gemma4 {
            (cfg.n_heads * f.gemma4.head_dim_global
                + 2 * f.gemma4.n_kv_heads_global * f.gemma4.head_dim_global)
                .max(
                    cfg.n_heads * f.gemma4.head_dim_swa
                        + 2 * f.gemma4.n_kv_heads_swa * f.gemma4.head_dim_swa,
                )
        } else {
            max_q_dim + 2 * max_kv_dim
        };
        let max_inter = cfg
            .intermediate_size
            .max(cfg.expert_intermediate_size)
            .max(f.shared_intermediate_size)
            .max(if is_gemma4 {
                f.gemma4.ple_dim * cfg.n_layers
            } else {
                0
            })
            .max(wqkv_rows);
        let max_batch_proj = max_inter.max(max_q_dim).max(
            if cfg.arch == crate::models::config::ModelArch::Inkling2Loop {
                stream_hidden * 2
            } else {
                stream_hidden
            },
        );
        let q8_words = (max_batch * max_batch_proj)
            .div_ceil(4)
            .next_multiple_of(4)
            .max(4);
        let q8_blocks = (max_batch * max_batch_proj).div_ceil(32).max(1);
        // `x_q8_*_alt` is only batched on Qwen4 QSA; other archs use it solely for B=1 fused GEMV.
        let q8_alt_batch = if is_qwen4 { max_batch } else { 1 };
        let q8_alt_words = (q8_alt_batch * max_batch_proj)
            .div_ceil(4)
            .next_multiple_of(4)
            .max(4);
        let q8_alt_blocks = (q8_alt_batch * max_batch_proj).div_ceil(32).max(1);
        let hc_lr = f.qwen4.hc_low_rank.max(256);
        let q4_k_used = cfg.n_experts_used.max(1);
        let q4_n_exp = cfg.n_experts.max(1);
        let q4_d_ff = cfg.expert_intermediate_size.max(1);
        let q4_s_dk = (f.qwen4.ssm_k_heads * f.qwen4.ssm_d_k).max(1);
        let q4_s_dv = (f.qwen4.ssm_v_heads * f.qwen4.ssm_d_v).max(1);
        let q4_s_nvh = f.qwen4.ssm_v_heads.max(1);
        let q4_idx_h = f.qwen4.qsa_indexer_heads.max(1);
        let q4_idx_d = f.qwen4.qsa_indexer_dim.max(1);
        let q4_qsa_ratio = f.qwen4.qsa_compress_ratio.max(1);
        let q4_max_pools = cfg.max_context_len.div_ceil(q4_qsa_ratio).max(1);
        let q4_max_sel = (f.qwen4.qsa_top_k + q4_qsa_ratio).max(1);
        let q4_ple_v_dim = (f.qwen4.ple_n_heads * cfg.head_dim).max(stream_hidden);
        let routed_len = |n: usize| {
            if is_qwen4
                || is_inkling
                || is_ernie55
                || is_dsv41
                || is_hy4
                || is_nemochonk
                || is_ling3
            {
                n.max(1)
            } else {
                1
            }
        };
        let q4_len = |n: usize| if is_qwen4 { n.max(1) } else { 1 };
        let q4_ple_len = |n: usize| {
            if is_qwen4 && !f.qwen4.ple_layers.is_empty() {
                n.max(1)
            } else {
                1
            }
        };
        let hy4_len = |n: usize| {
            if is_hy4 || is_ernie55 || is_nemochonk || is_ling3 {
                n.max(1)
            } else {
                1
            }
        };
        let hy4_idx_h = f
            .hy4
            .indexer_heads
            .max(f.ernie55.indexer_n_heads)
            .max(f.nemochonk.indexer_n_heads)
            .max(1);
        let hy4_idx_d = f
            .hy4
            .indexer_dim
            .max(f.ernie55.indexer_head_dim)
            .max(f.nemochonk.indexer_head_dim)
            .max(1);
        let hy4_kpool = f.hy4.indexer_kpool.max(1);
        let hy4_init_pools = if is_ernie55 || is_nemochonk {
            cfg.max_context_len.clamp(1, 8192)
        } else {
            cfg.max_context_len.div_ceil(hy4_kpool).clamp(1, 8192)
        };
        let hy4_max_sel = f
            .hy4
            .indexer_top_k
            .saturating_add(hy4_kpool)
            .max(f.ernie55.indexer_top_k + f.sliding_window)
            .max(f.nemochonk.indexer_top_k)
            .max(64);
        let hy4_lat = f
            .hy4
            .expert_latent_length
            .max(f.ernie55.expert_latent_size)
            .max(f.nemochonk.moe_latent_size)
            .max(cfg.expert_intermediate_size)
            .max(1);
        let hy4_nope = f
            .hy4
            .key_length_mla
            .max(f.ernie55.mla_qk_head_dim)
            .saturating_sub(f.rope_dim)
            .max(1);
        let hy4_eng_cols = (f.hy4.engram_ngram_size.saturating_sub(1).max(1)
            * f.hy4.engram_heads_per_ngram.max(1))
        .max(1);
        let hy4_ple_dim = f.hy4.engram_ple_dim.max(1);
        let mm_len = |n: usize| if is_mm { n.max(1) } else { 1 };
        let mm_msa_k = f.minimax_m3.msa_top_k.max(1);
        let mm_msa_bsize = f.minimax_m3.msa_block_size.max(1);
        let mm_msa_init_blocks = cfg.max_context_len.div_ceil(mm_msa_bsize).clamp(1, 4096);
        let mm_ik_h = f.minimax_m3.msa_indexer_heads.max(cfg.n_kv_heads).max(1);
        let mm_ik_d = f.minimax_m3.msa_indexer_dim.max(1);
        let mm_split_batch = max_batch.min(8);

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
            attn_split_out: dev.empty_f32((64 * hy4_max_nh * (max_head_dim + 2)).max(1)),
            gate: dev.empty_f32(max_batch * max_inter),
            up: dev.empty_f32(max_batch * max_inter),
            ffn_out: dev.empty_f32(max_batch * stream_hidden),
            logits: dev.empty_f32(cfg.vocab_size),
            verify_logits: dev.empty_f32(1),
            token_ids_buf: dev.empty_u32(max_batch),
            argmax_out: dev.empty_u32(2),
            argmax_stage1_vals: dev.empty_f32(MAX_SPEC_VERIFY * sampling::ARGMAX_MAX_STAGE1_CUBES),
            argmax_stage1_idxs: dev.empty_u32(MAX_SPEC_VERIFY * sampling::ARGMAX_MAX_STAGE1_CUBES),
            batch_argmax_out: dev.empty_u32(MAX_SPEC_VERIFY),
            cand_wg_counts: dev.empty_u32(SAMPLE_MAX_FILTER_CUBES),
            cand_wg_offsets: dev.empty_u32(SAMPLE_MAX_FILTER_CUBES),
            cand_total: dev.empty_u32(1),
            cand_ids: dev.empty_u32(SAMPLE_MAX_CANDIDATES),
            cand_vals: dev.empty_f32(SAMPLE_MAX_CANDIDATES),
            batch_sample_inv_temps: dev.empty_f32(1),
            batch_sample_seeds: dev.empty_u32(1),
            batch_sample_windows: dev.empty_f32(1),
            batch_sample_wg_counts: dev.empty_u32(1),
            batch_sample_cand_ids: dev.empty_u32(1),
            batch_sample_cand_vals: dev.empty_f32(1),
            partial_scratch: dev.empty_f32(
                (max_batch * max_batch_proj)
                    .max(max_batch_proj.max(cfg.vocab_size) * (ksplit as usize)),
            ),
            x_q8_qs: dev.empty_u32(q8_words),
            x_q8_scales: dev.empty_f32(q8_blocks),
            x_q8_qs_alt: dev.empty_u32(q8_alt_words),
            x_q8_scales_alt: dev.empty_f32(q8_alt_blocks),
            x_q8_sums: dev.empty_u32(q8_blocks),
            x_q8_sums_alt: dev.empty_u32(q8_alt_blocks),
            moe_router_logits: dev.empty_f32(max_batch * (cfg.n_experts.max(1) + 1)),
            moe_probs: dev.empty_f32(max_batch * cfg.n_experts.max(1)),
            moe_accum: dev.empty_f32(max_batch * cfg.hidden_size),
            lora_h: dev.empty_f32((max_batch * 256).max(256)),
            q4_xn: dev.empty_f32(q4_len(max_batch * stream_hidden)),
            q4_hc_lo_inj: dev.empty_f32(q4_len(max_batch * (hc_lr + hc_mult).max(stream_hidden))),
            q4_hc_lo: dev.empty_f32(q4_len(max_batch * hc_lr)),
            q4_hc_inj: dev.empty_f32(q4_len(max_batch * hc_mult)),
            q4_hc_gate: dev.empty_f32(q4_len(max_batch * stream_hidden)),
            q4_cur: dev.empty_f32(q4_len(max_batch * cfg.hidden_size)),
            q4_block_out: dev.empty_f32(q4_len(max_batch * cfg.hidden_size)),
            q4_ba: dev.empty_f32(q4_len(max_batch * 2 * q4_s_nvh)),
            q4_dn_q: dev.empty_f32(q4_len(max_batch * q4_s_dk)),
            q4_dn_k: dev.empty_f32(q4_len(max_batch * q4_s_dk)),
            q4_dn_v: dev.empty_f32(q4_len(max_batch * q4_s_dv)),
            q4_dn_beta: dev.empty_f32(q4_len(max_batch * q4_s_nvh)),
            q4_dn_g: dev.empty_f32(q4_len(max_batch * q4_s_nvh)),
            q4_dn_out: dev.empty_f32(q4_len(max_batch * q4_s_dv)),
            q4_wy_w: dev.empty_f32(q4_len(max_batch * q4_s_nvh * 128).next_multiple_of(4)),
            q4_wy_u: dev.empty_f32(q4_len(max_batch * q4_s_dv)),
            q4_wy_gcum: dev.empty_f32(q4_len(max_batch * q4_s_nvh)),
            q4_wy_m: dev.empty_f32(q4_len(max_batch.div_ceil(32) * q4_s_nvh * 1024)),
            q4_q_gate: dev.empty_f32(q4_len(max_batch * cfg.n_heads.max(1) * max_head_dim)),
            q4_idx_q: dev.empty_f32(q4_len(max_batch * q4_idx_h * q4_idx_d)),
            q4_idx_k: dev.empty_f32(q4_len(max_batch * q4_idx_d)),
            q4_qsa_scores: dev.empty_f32(q4_len(max_batch * q4_max_pools)),
            q4_qsa_sel_pos: dev.empty_u32(q4_len(max_batch * q4_max_sel)),
            q4_qsa_sel_cnt: dev.empty_u32(q4_len(max_batch)),
            q4_moe_top_idx: dev.empty_u32(routed_len(max_batch * q4_k_used)),
            q4_moe_top_w: dev.empty_f32(routed_len(max_batch * q4_k_used)),
            q4_moe_act_qs: dev.empty_u32(if cfg.n_experts > 0 {
                (max_batch * q4_k_used * q4_d_ff.div_ceil(32) * 8)
                    .next_multiple_of(4)
                    .max(4)
            } else {
                1
            }),
            q4_moe_act_sc: dev.empty_f32(if cfg.n_experts > 0 {
                (max_batch * q4_k_used * q4_d_ff.div_ceil(32)).max(1)
            } else {
                1
            }),
            moe_act_q8_sums: dev.empty_u32(if cfg.n_experts > 0 {
                (max_batch * q4_k_used * q4_d_ff.div_ceil(32)).max(1)
            } else {
                1
            }),
            q4_moe_act: dev.empty_f32(routed_len(max_batch * q4_k_used * q4_d_ff)),
            q4_moe_act_rot: dev.empty_f32(routed_len(max_batch * q4_k_used * q4_d_ff)),
            q4_moe_expert_offsets: dev.empty_u32(q4_len(q4_n_exp + 1)),
            q4_moe_sorted_tok: dev.empty_u32(q4_len(max_batch * q4_k_used)),
            q4_moe_sorted_w: dev.empty_f32(q4_len(max_batch * q4_k_used)),
            q4_moe_slot_to_sorted: dev.empty_u32(q4_len(max_batch * q4_k_used)),
            q4_moe_grouped_x_qs: dev.empty_u32(q4_len(
                (max_batch * q4_k_used * cfg.hidden_size.div_ceil(32) * 8)
                    .next_multiple_of(4)
                    .max(4),
            )),
            q4_moe_grouped_x_sc: dev
                .empty_f32(q4_len(max_batch * q4_k_used * cfg.hidden_size.div_ceil(32))),
            q4_moe_grouped_out: dev.empty_f32(q4_len(max_batch * q4_k_used * cfg.hidden_size)),
            q4_moe_sh_out: dev.empty_f32(q4_len(max_batch * cfg.hidden_size)),
            q4_moe_sh_gate: dev.empty_f32(q4_len(max_batch)),
            q4_ple_k: dev.empty_f32(q4_ple_len(max_batch * stream_hidden)),
            q4_ple_q: dev.empty_f32(q4_ple_len(max_batch * stream_hidden)),
            q4_ple_v: dev.empty_f32(q4_ple_len(max_batch * q4_ple_v_dim)),
            q4_ple_conv: dev.empty_f32(q4_ple_len(max_batch * stream_hidden)),
            q4_ple_emb: dev.empty_f32(q4_ple_len(max_batch * f.qwen4.ple_n_heads * cfg.head_dim)),
            q4_mtp_prev_hc: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_te: dev.empty_f32(q4_len(cfg.hidden_size)),
            q4_mtp_te_n: dev.empty_f32(q4_len(cfg.hidden_size)),
            q4_mtp_hs_n: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_te_rep: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_eh_in: dev.empty_f32(q4_len(2 * stream_hidden)),
            step_meta: dev.zeros_u32(4),
            batch_block_tables: dev
                .empty_u32(MAX_SPEC_VERIFY_K * cfg.max_context_len.div_ceil(16).max(64)),
            batch_positions: dev.empty_u32(MAX_SPEC_VERIFY_K),
            batch_seq_lens: dev.empty_u32(MAX_SPEC_VERIFY_K),
            comm_b1_len: cfg.hidden_size,
            comm_b1_bf16_tx: dev.empty_u32(cfg.hidden_size.div_ceil(2).max(1)),
            comm_b1_bf16_rx: dev.empty_u32(cfg.hidden_size.div_ceil(2).max(1)),
            comm_b1_f32: dev.empty_f32(cfg.hidden_size.max(1)),
            mm_normed_fwht: dev.empty_f32(
                if is_mm || is_inkling || is_ernie55 || is_dsv41 || is_hy4 || is_nemochonk {
                    (max_batch * cfg.hidden_size.max(hy4_lat)).max(1)
                } else {
                    1
                },
            ),
            mm_q_rot: dev.empty_f32(mm_len(max_batch * max_q_dim)),
            mm_attn_out_rot: dev.empty_f32(mm_len(max_batch * max_q_dim)),
            mm_attn_partial_out: dev.empty_f32(mm_len(
                mm_split_batch * cfg.n_heads.max(1) * 8 * max_head_dim,
            )),
            mm_attn_partial_ml: dev.empty_f32(mm_len(mm_split_batch * cfg.n_heads.max(1) * 8 * 2)),
            mm_iq: dev.empty_f32(mm_len(max_batch * mm_ik_h * mm_ik_d)),
            mm_iq_rot: dev.empty_f32(mm_len(max_batch * mm_ik_h * mm_ik_d)),
            mm_ik: dev.empty_f32(mm_len(max_batch * mm_ik_d)),
            mm_msa_scores: dev.empty_f32(mm_len(
                max_batch * cfg.n_kv_heads.max(1) * mm_msa_init_blocks,
            )),
            mm_msa_sel_blocks: dev.empty_u32(mm_len(max_batch * cfg.n_kv_heads.max(1) * mm_msa_k)),
            mm_msa_stage_vals: dev.empty_f32(mm_len(max_batch * cfg.n_kv_heads.max(1) * mm_msa_k)),
            mm_msa_stage_idxs: dev.empty_u32(mm_len(max_batch * cfg.n_kv_heads.max(1) * mm_msa_k)),
            mm_msa_sel_pos: dev.empty_u32(mm_len(max_batch * cfg.n_kv_heads.max(1) * mm_msa_k)),
            mm_msa_sel_cnt: dev.empty_u32(mm_len(max_batch * cfg.n_kv_heads.max(1))),
            mm_moe_top_idx: dev.empty_u32(mm_len(max_batch * q4_k_used)),
            mm_moe_top_w: dev.empty_f32(mm_len(max_batch * q4_k_used)),
            mm_moe_act: dev.empty_f32(mm_len(max_batch * q4_k_used * q4_d_ff)),
            mm_moe_act_rot: dev.empty_f32(mm_len(max_batch * q4_k_used * q4_d_ff)),
            mm_shared_out: dev.empty_f32(mm_len(max_batch * cfg.hidden_size)),
            mm_dense_act_rot: dev.empty_f32(mm_len(max_batch * max_inter)),
            mm_comm_buf: dev.empty_f32(if is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                max_batch * cfg.hidden_size
            } else {
                mm_len(cfg.hidden_size)
            }),
            mm_comm_bf16_tx: dev.empty_u32(if is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                (max_batch * cfg.hidden_size).div_ceil(2)
            } else {
                mm_len(cfg.hidden_size.div_ceil(2))
            }),
            mm_comm_bf16_rx: dev.empty_u32(if is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                (max_batch * cfg.hidden_size).div_ceil(2)
            } else {
                mm_len(cfg.hidden_size.div_ceil(2))
            }),
            mm_comm_bf16_tx_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                Vec::with_capacity(max_batch * cfg.hidden_size * 2)
            } else {
                Vec::new()
            },
            mm_comm_bf16_rx_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                Vec::with_capacity(max_batch * cfg.hidden_size * 2)
            } else {
                Vec::new()
            },
            mm_moe_slot_out: dev.empty_f32(if is_qwen4 {
                (4 * q4_k_used * cfg.hidden_size).max(1)
            } else {
                1
            }),
            mm_moe_tile_meta: dev.empty_u32(
                if is_mm
                    || is_qwen4
                    || is_inkling
                    || is_ernie55
                    || is_dsv41
                    || is_hy4
                    || is_nemochonk
                {
                    let max_slots = max_batch * cfg.n_experts_used.max(8);
                    (max_slots / 16 + 512).max(896) * 34
                } else {
                    1
                },
            ),
            mm_moe_tile_count: dev.empty_u32(1),
            mm_moe_super_meta: dev
                .empty_u32(q4_len((max_batch * q4_k_used / 32 + 512).max(384) * 68)),
            mm_moe_super_count: dev.empty_u32(q4_len(1)),
            mm_comm_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 || is_nemochonk {
                Vec::with_capacity(max_batch * cfg.hidden_size)
            } else {
                Vec::new()
            },
            hy4_hc_mixes: dev.empty_f32(hy4_len(max_batch * (hc_mult + 2) * hc_mult)),
            hy4_hc_pre: dev.empty_f32(hy4_len(max_batch * hc_mult)),
            hy4_hc_post: dev.empty_f32(hy4_len(max_batch * hc_mult)),
            hy4_cur: dev.empty_f32(hy4_len(max_batch * cfg.hidden_size)),
            hy4_block_out: dev.empty_f32(hy4_len(max_batch * cfg.hidden_size)),
            hy4_q_a: dev.empty_f32(hy4_len(
                max_batch * f.hy4.q_lora_rank.max(f.ernie55.q_lora_rank).max(1),
            )),
            hy4_q_nope: dev.empty_f32(hy4_len(max_batch * hy4_max_nh * hy4_nope)),
            hy4_q_pe: dev.empty_f32(hy4_len(max_batch * hy4_max_nh * f.rope_dim.max(1))),
            hy4_q_abs: dev.empty_f32(hy4_len(max_batch * hy4_max_nh * max_head_dim)),
            hy4_q_gate: dev.empty_f32(hy4_len(
                max_batch
                    * hy4_max_nh
                        .saturating_mul(f.hy4.value_length_mla.max(f.ernie55.mla_v_head_dim))
                        .max(f.ernie55.o_groups * f.ernie55.o_lora_rank)
                        .max(1),
            )),
            hy4_idx_q: dev.empty_f32(hy4_len(max_batch * hy4_idx_h * hy4_idx_d)),
            hy4_idx_w: dev.empty_f32(hy4_len(max_batch * hy4_idx_h)),
            hy4_idx_k: dev.empty_f32(hy4_len(max_batch * hy4_idx_d)),
            hy4_idx_iv: dev.empty_f32(hy4_len(max_batch * hy4_idx_d)),
            hy4_idx_ig: dev.empty_f32(hy4_len(max_batch * hy4_idx_d)),
            hy4_idx_scores: dev.empty_f32(hy4_len(max_batch * hy4_init_pools)),
            hy4_idx_sel_pos: dev.empty_u32(hy4_len(max_batch * hy4_max_sel)),
            hy4_idx_sel_cnt: dev.empty_u32(hy4_len(max_batch)),
            hy4_moe_top_idx: dev.empty_u32(hy4_len(max_batch * q4_k_used)),
            hy4_moe_top_w: dev.empty_f32(hy4_len(max_batch * q4_k_used)),
            hy4_moe_act: dev.empty_f32(hy4_len(max_batch * q4_k_used * q4_d_ff)),
            hy4_latent_in: dev.empty_f32(hy4_len(max_batch * hy4_lat)),
            hy4_latent_out: dev.empty_f32(hy4_len(max_batch * hy4_lat)),
            hy4_shexp_out: dev.empty_f32(hy4_len(max_batch * cfg.hidden_size)),
            hy4_engram_rows: dev.empty_f32(hy4_len(max_batch * hy4_eng_cols * hy4_ple_dim)),
            hy4_engram_valid: dev.empty_f32(hy4_len(max_batch * hy4_eng_cols)),
            hy4_engram_normed: dev.empty_f32(hy4_len(max_batch * hy4_eng_cols * hy4_ple_dim)),
            hy4_engram_kv: dev.empty_f32(hy4_len(max_batch * 5 * cfg.hidden_size)),
            hy4_engram_bias: dev.empty_f32(hy4_len(max_batch * 5)),
            hy4_engram_gate: dev.empty_f32(hy4_len(max_batch * hc_mult)),
            hy4_mtp_h: dev.empty_f32(hy4_len(max_batch * cfg.hidden_size)),
            moe_spec_expert_budget: None,
            inkling2_visit: None,
        }
    }

    pub fn upload_tokens(&self, dev: &Device, tokens: &[u32]) -> GpuBuffer {
        if tokens.len() == 1 && self.token_ids_buf.len >= 1 {
            sampling::write_u32_at(dev, &self.token_ids_buf, 0, tokens[0]);
            self.token_ids_buf.clone()
        } else {
            dev.create_u32(tokens)
        }
    }

    /// Write token IDs into the persistent `token_ids_buf` without allocating or launching a kernel.
    pub fn upload_tokens_in_place(&self, dev: &Device, tokens: &[u32]) -> GpuBuffer {
        if !tokens.is_empty() && tokens.len() <= self.token_ids_buf.len {
            dev.write_u32(&self.token_ids_buf, tokens);
            self.token_ids_buf.clone()
        } else {
            self.upload_tokens(dev, tokens)
        }
    }

    pub fn ensure_verify_logits(&mut self, dev: &Device, k: usize, vocab_size: usize) {
        let needed = (k * vocab_size).max(1);
        if self.verify_logits.len < needed {
            self.verify_logits = dev.empty_f32(needed);
        }
        let stage1_needed = k * sampling::ARGMAX_MAX_STAGE1_CUBES;
        if self.argmax_stage1_vals.len < stage1_needed {
            self.argmax_stage1_vals = dev.empty_f32(stage1_needed);
            self.argmax_stage1_idxs = dev.empty_u32(stage1_needed);
        }
        if self.batch_argmax_out.len < k * 2 {
            self.batch_argmax_out = dev.empty_u32(k * 2);
        }
    }

    pub fn ensure_batch_kv(&mut self, dev: &Device, tables_len: usize, batch: usize) {
        if self.batch_block_tables.len < tables_len.max(1) {
            self.batch_block_tables =
                dev.empty_u32(tables_len.max(1).next_power_of_two().max(tables_len));
        }
        if self.batch_positions.len < batch.max(1) {
            self.batch_positions = dev.empty_u32(batch.max(1).next_power_of_two().max(batch));
        }
        if self.batch_seq_lens.len < batch.max(1) {
            self.batch_seq_lens = dev.empty_u32(batch.max(1).next_power_of_two().max(batch));
        }
    }

    /// Lazily size persistent GPU scratch buffers for batched multi-slot sampling (`1..=MAX_DECODE_BATCH`).
    pub fn ensure_batch_sample_buffers(&mut self, dev: &Device, batch: usize) {
        let b = batch.max(1);
        let stage1_needed = b * sampling::ARGMAX_MAX_STAGE1_CUBES;
        if self.argmax_stage1_vals.len < stage1_needed {
            self.argmax_stage1_vals = dev.empty_f32(stage1_needed);
            self.argmax_stage1_idxs = dev.empty_u32(stage1_needed);
        }
        if self.batch_argmax_out.len < b * 2 {
            self.batch_argmax_out = dev.empty_u32(b * 2);
        }
        if self.batch_sample_inv_temps.len < b {
            let cap = b.next_power_of_two().max(b);
            self.batch_sample_inv_temps = dev.empty_f32(cap);
            self.batch_sample_seeds = dev.empty_u32(cap);
            self.batch_sample_windows = dev.empty_f32(cap);
        }
        let wg_needed = b * batch_sample::BATCH_SAMPLE_FILTER_CUBES;
        if self.batch_sample_wg_counts.len < wg_needed {
            self.batch_sample_wg_counts = dev.empty_u32(wg_needed);
        }
        let cand_needed = wg_needed * batch_sample::BATCH_SAMPLE_CAP_PER_CUBE;
        if self.batch_sample_cand_ids.len < cand_needed {
            self.batch_sample_cand_ids = dev.empty_u32(cand_needed);
            self.batch_sample_cand_vals = dev.empty_f32(cand_needed);
        }
    }

    pub fn ensure_q4_qsa(&mut self, dev: &Device, batch: usize, n_pools: usize, max_sel: usize) {
        let needed_scores = (batch * n_pools).max(1);
        if self.q4_qsa_scores.len < needed_scores {
            self.q4_qsa_scores = dev.empty_f32(needed_scores.next_power_of_two());
        }
        let needed_sel = (batch * max_sel).max(1);
        if self.q4_qsa_sel_pos.len < needed_sel {
            self.q4_qsa_sel_pos = dev.empty_u32(needed_sel.next_power_of_two());
        }
        if self.q4_qsa_sel_cnt.len < batch {
            self.q4_qsa_sel_cnt = dev.empty_u32(batch.next_power_of_two());
        }
    }

    pub fn ensure_mm_moe_slot_out(&mut self, dev: &Device, needed: usize) {
        if self.mm_moe_slot_out.len < needed {
            self.mm_moe_slot_out = dev.empty_f32(needed);
        }
    }

    pub fn ensure_mm_moe_tile_meta(&mut self, dev: &Device, needed: usize) {
        if self.mm_moe_tile_meta.len < needed {
            self.mm_moe_tile_meta = dev.empty_u32(needed);
        }
    }

    pub fn ensure_hy4_moe_grouped(
        &mut self,
        dev: &Device,
        batch: usize,
        n_experts: usize,
        k_used: usize,
        d_ff: usize,
        h: usize,
    ) {
        let off_len = n_experts + 1;
        if self.q4_moe_expert_offsets.len < off_len {
            self.q4_moe_expert_offsets = dev.empty_u32(off_len.next_power_of_two().max(off_len));
        }
        let slots = (batch * k_used).max(1);
        if self.q4_moe_sorted_tok.len < slots {
            self.q4_moe_sorted_tok = dev.empty_u32(slots.next_power_of_two().max(slots));
        }
        if self.q4_moe_sorted_w.len < slots {
            self.q4_moe_sorted_w = dev.empty_f32(slots.next_power_of_two().max(slots));
        }
        if self.q4_moe_slot_to_sorted.len < slots {
            self.q4_moe_slot_to_sorted = dev.empty_u32(slots.next_power_of_two().max(slots));
        }
        let act_len = (slots * d_ff).max(1);
        if self.hy4_moe_act.len < act_len {
            self.hy4_moe_act = dev.empty_f32(act_len.next_power_of_two().max(act_len));
        }
        let out_len = (slots * h).max(1);
        if self.q4_moe_grouped_out.len < out_len {
            self.q4_moe_grouped_out = dev.empty_f32(out_len.next_power_of_two().max(out_len));
        }
    }

    pub fn ensure_q8_moe_grouped(
        &mut self,
        dev: &Device,
        batch: usize,
        n_experts: usize,
        k_used: usize,
        d_ff: usize,
        h: usize,
    ) {
        let off_len = n_experts + 1;
        if self.q4_moe_expert_offsets.len < off_len {
            self.q4_moe_expert_offsets = dev.empty_u32(off_len.next_power_of_two().max(off_len));
        }
        let slots = (batch * k_used).max(1);
        if self.q4_moe_sorted_tok.len < slots {
            self.q4_moe_sorted_tok = dev.empty_u32(slots.next_power_of_two().max(slots));
        }
        if self.q4_moe_sorted_w.len < slots {
            self.q4_moe_sorted_w = dev.empty_f32(slots.next_power_of_two().max(slots));
        }
        if self.q4_moe_slot_to_sorted.len < slots {
            self.q4_moe_slot_to_sorted = dev.empty_u32(slots.next_power_of_two().max(slots));
        }
        let x_sc_len = (slots * h.div_ceil(32)).max(1);
        if self.q4_moe_grouped_x_sc.len < x_sc_len {
            self.q4_moe_grouped_x_sc = dev.empty_f32(x_sc_len.next_power_of_two().max(x_sc_len));
        }
        let x_qs_len = (x_sc_len * 8).next_multiple_of(4).max(4);
        if self.q4_moe_grouped_x_qs.len < x_qs_len {
            self.q4_moe_grouped_x_qs = dev.empty_u32(x_qs_len.next_power_of_two().max(x_qs_len));
        }
        let act_sc_len = (slots * d_ff.div_ceil(32)).max(1);
        if self.q4_moe_act_sc.len < act_sc_len {
            self.q4_moe_act_sc = dev.empty_f32(act_sc_len.next_power_of_two().max(act_sc_len));
        }
        let act_qs_len = (act_sc_len * 8).next_multiple_of(4).max(4);
        if self.q4_moe_act_qs.len < act_qs_len {
            self.q4_moe_act_qs = dev.empty_u32(act_qs_len.next_power_of_two().max(act_qs_len));
        }
        let out_len = (slots * h).max(1);
        if self.q4_moe_grouped_out.len < out_len {
            self.q4_moe_grouped_out = dev.empty_f32(out_len.next_power_of_two().max(out_len));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ensure_inkling2_visit(
        &mut self,
        dev: &Device,
        batch: usize,
        h: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        n_rel: usize,
        k_conv: usize,
        ctrl_rank: usize,
    ) -> &mut Inkling2VisitScratch {
        let need_new = match &self.inkling2_visit {
            Some(v) => v.cap_batch < batch || v.cap_ctrl_rank < ctrl_rank,
            None => true,
        };
        if need_new {
            let cap_batch = batch.max(self.inkling2_visit.as_ref().map_or(0, |v| v.cap_batch));
            let cap_ctrl_rank = ctrl_rank
                .max(self.inkling2_visit.as_ref().map_or(0, |v| v.cap_ctrl_rank))
                .max(1);
            let kv_dim = nkv * hd;
            self.inkling2_visit = Some(Inkling2VisitScratch {
                cap_batch,
                cap_ctrl_rank,
                depth_mix_out: dev.empty_f32((3 * cap_batch * h).max(1)),
                ctrl_out: dev.empty_f32((4 * cap_batch * h).max(1)),
                lc_msgs: dev.empty_f32((4 * cap_batch * h).max(1)),
                normed: std::array::from_fn(|_| dev.empty_f32((cap_batch * h).max(1))),
                k_raw: dev.empty_f32((cap_batch * kv_dim).max(1)),
                v_raw: dev.empty_f32((cap_batch * kv_dim).max(1)),
                k_dyn: dev.empty_f32((cap_batch * nkv * k_conv).max(1)),
                v_dyn: dev.empty_f32((cap_batch * nkv * k_conv).max(1)),
                k_conv_out: dev.empty_f32((cap_batch * kv_dim).max(1)),
                v_conv_out: dev.empty_f32((cap_batch * kv_dim).max(1)),
                q_clipped: dev.empty_f32((cap_batch * nh * hd).max(1)),
                k_clipped: dev.empty_f32((cap_batch * kv_dim).max(1)),
                v_normed: dev.empty_f32((cap_batch * kv_dim).max(1)),
                r_raw: dev.empty_f32((cap_batch * nh * n_rel).max(1)),
                r_clipped: dev.empty_f32((cap_batch * nh * n_rel).max(1)),
                sink_logits: dev.empty_f32((cap_batch * nh).max(1)),
                attn_gate: dev.empty_f32((cap_batch * nh * hd).max(1)),
                attn_post_out: dev.empty_f32((cap_batch * h).max(1)),
                ffn_mixed: dev.empty_f32((cap_batch * h).max(1)),
                moe_raw: dev.empty_f32((cap_batch * h).max(1)),
                visit_out_a: dev.empty_f32((cap_batch * h).max(1)),
                visit_out_b: dev.empty_f32((cap_batch * h).max(1)),
                prelude_cur: dev.empty_f32((cap_batch * h).max(1)),
                lc_gcat: dev.empty_f32((cap_batch * 2 * h).max(1)),
                lc_gate: dev.empty_f32((cap_batch * cap_ctrl_rank).max(1)),
                lc_gain: dev.empty_f32((cap_batch * h).max(1)),
                lc_forget: dev.empty_f32((cap_batch * h).max(1)),
                final_cur: dev.empty_f32((cap_batch * h).max(1)),
                last_h: dev.empty_f32((cap_batch * h).max(1)),
                bank_slots: Vec::new(),
            });
        }
        self.inkling2_visit.as_mut().unwrap()
    }

    pub fn ensure_mm_msa_scores(&mut self, dev: &Device, needed: usize, needed_sel: usize) {
        if self.mm_msa_scores.len < needed {
            self.mm_msa_scores = dev.empty_f32(needed.next_power_of_two().max(needed));
        }
        if self.mm_msa_sel_blocks.len < needed_sel {
            self.mm_msa_sel_blocks = dev.empty_u32(needed_sel.next_power_of_two().max(needed_sel));
        }
    }

    pub fn ensure_mm_msa_stage(&mut self, dev: &Device, needed: usize) {
        if self.mm_msa_stage_vals.len < needed {
            let cap = needed.next_power_of_two().max(needed);
            self.mm_msa_stage_vals = dev.empty_f32(cap);
            self.mm_msa_stage_idxs = dev.empty_u32(cap);
        }
    }

    pub fn ensure_mm_msa_legacy_sel(&mut self, dev: &Device, needed_pos: usize, needed_cnt: usize) {
        if self.mm_msa_sel_pos.len < needed_pos {
            self.mm_msa_sel_pos = dev.empty_u32(needed_pos.next_power_of_two().max(needed_pos));
        }
        if self.mm_msa_sel_cnt.len < needed_cnt {
            self.mm_msa_sel_cnt = dev.empty_u32(needed_cnt.next_power_of_two().max(needed_cnt));
        }
    }

    pub fn ensure_mm_comm_buf(&mut self, dev: &Device, len: usize) {
        let exact = len.max(1);
        if self.mm_comm_buf.len != exact {
            self.mm_comm_buf = dev.empty_f32(exact);
            self.mm_comm_bf16_tx = dev.empty_u32(exact.div_ceil(2));
            self.mm_comm_bf16_rx = dev.empty_u32(exact.div_ceil(2));
        } else if self.mm_comm_bf16_rx.len != exact.div_ceil(2) {
            self.mm_comm_bf16_rx = dev.empty_u32(exact.div_ceil(2));
        }
        if self.mm_comm_bf16_tx_host.capacity() < exact * 2 {
            self.mm_comm_bf16_tx_host.reserve(exact * 2);
            self.mm_comm_bf16_rx_host.reserve(exact * 2);
        }
        if self.mm_comm_host.capacity() < exact {
            self.mm_comm_host.reserve(exact);
        }
    }

    /// Grow-only upload of batched decode metadata (`batch * max_blocks` and `batch`) so
    /// fluctuating batch sizes (`1..=MAX_DECODE_BATCH`) upload in place without per-step allocations.
    pub fn upload_batch_decode_tables(
        &mut self,
        dev: &Device,
        flat_tables: &[u32],
        positions: &[u32],
        seq_lens: &[u32],
    ) {
        self.ensure_batch_kv(dev, flat_tables.len(), positions.len().max(seq_lens.len()));
        if !flat_tables.is_empty() {
            dev.write_u32(&self.batch_block_tables, flat_tables);
        }
        if !positions.is_empty() {
            dev.write_u32(&self.batch_positions, positions);
        }
        if !seq_lens.is_empty() {
            dev.write_u32(&self.batch_seq_lens, seq_lens);
        }
    }

    pub fn ensure_hy4_idx(&mut self, dev: &Device, batch: usize, n_pools: usize, max_sel: usize) {
        let needed_scores = (batch * n_pools).max(1);
        if self.hy4_idx_scores.len < needed_scores {
            self.hy4_idx_scores =
                dev.empty_f32(needed_scores.next_power_of_two().max(needed_scores));
        }
        let needed_sel = (batch * max_sel).max(1);
        if self.hy4_idx_sel_pos.len < needed_sel {
            self.hy4_idx_sel_pos = dev.empty_u32(needed_sel.next_power_of_two().max(needed_sel));
        }
        if self.hy4_idx_sel_cnt.len < batch {
            self.hy4_idx_sel_cnt = dev.empty_u32(batch.next_power_of_two().max(batch));
        }
    }

    pub fn ensure_mm_attn_partial(&mut self, dev: &Device, out_len: usize, ml_len: usize) {
        if self.mm_attn_partial_out.len < out_len {
            self.mm_attn_partial_out = dev.empty_f32(out_len.next_power_of_two().max(out_len));
        }
        if self.mm_attn_partial_ml.len < ml_len {
            self.mm_attn_partial_ml = dev.empty_f32(ml_len.next_power_of_two().max(ml_len));
        }
    }

    pub fn ensure_gpu_f32(dev: &Device, buf: &mut GpuBuffer, needed: usize) {
        if buf.len < needed {
            *buf = dev.empty_f32(needed.next_power_of_two().max(4));
        }
    }

    pub fn ensure_gpu_u32(dev: &Device, buf: &mut GpuBuffer, needed: usize) {
        if buf.len < needed {
            *buf = dev.empty_u32(needed.next_power_of_two().max(4));
        }
    }

    pub fn ensure_x_q8_1(&mut self, dev: &Device, batch: usize, cols: usize) {
        let n = batch * cols;
        let need_words = n.div_ceil(4).next_multiple_of(4).max(4);
        let need_blocks = n.div_ceil(32).max(1);
        if self.x_q8_qs.len < need_words {
            self.x_q8_qs = dev.empty_u32(need_words.next_power_of_two().max(4));
        }
        if self.x_q8_scales.len < need_blocks {
            self.x_q8_scales = dev.empty_f32(need_blocks.next_power_of_two().max(4));
        }
        if self.x_q8_sums.len < need_blocks {
            self.x_q8_sums = dev.empty_u32(need_blocks.next_power_of_two().max(4));
        }
        if self.x_q8_qs_alt.len < need_words {
            self.x_q8_qs_alt = dev.empty_u32(need_words.next_power_of_two().max(4));
        }
        if self.x_q8_scales_alt.len < need_blocks {
            self.x_q8_scales_alt = dev.empty_f32(need_blocks.next_power_of_two().max(4));
        }
        if self.x_q8_sums_alt.len < need_blocks {
            self.x_q8_sums_alt = dev.empty_u32(need_blocks.next_power_of_two().max(4));
        }
    }

    pub fn ensure_mm_normed_fwht(&mut self, dev: &Device, needed: usize) {
        if self.mm_normed_fwht.len < needed {
            self.mm_normed_fwht = dev.empty_f32(needed.next_power_of_two().max(4));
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
            + self.verify_logits.byte_len()
            + self.token_ids_buf.byte_len()
            + self.argmax_out.byte_len()
            + self.argmax_stage1_vals.byte_len()
            + self.argmax_stage1_idxs.byte_len()
            + self.batch_argmax_out.byte_len()
            + self.cand_wg_counts.byte_len()
            + self.cand_wg_offsets.byte_len()
            + self.cand_total.byte_len()
            + self.cand_ids.byte_len()
            + self.cand_vals.byte_len()
            + self.batch_sample_inv_temps.byte_len()
            + self.batch_sample_seeds.byte_len()
            + self.batch_sample_windows.byte_len()
            + self.batch_sample_wg_counts.byte_len()
            + self.batch_sample_cand_ids.byte_len()
            + self.batch_sample_cand_vals.byte_len()
            + self.partial_scratch.byte_len()
            + self.x_q8_qs.byte_len()
            + self.x_q8_scales.byte_len()
            + self.x_q8_qs_alt.byte_len()
            + self.x_q8_scales_alt.byte_len()
            + self.x_q8_sums.byte_len()
            + self.x_q8_sums_alt.byte_len()
            + self.moe_router_logits.byte_len()
            + self.moe_probs.byte_len()
            + self.moe_accum.byte_len()
            + self.lora_h.byte_len()
            + self.q4_xn.byte_len()
            + self.q4_hc_lo_inj.byte_len()
            + self.q4_hc_lo.byte_len()
            + self.q4_hc_inj.byte_len()
            + self.q4_hc_gate.byte_len()
            + self.q4_cur.byte_len()
            + self.q4_block_out.byte_len()
            + self.q4_ba.byte_len()
            + self.q4_dn_q.byte_len()
            + self.q4_dn_k.byte_len()
            + self.q4_dn_v.byte_len()
            + self.q4_dn_beta.byte_len()
            + self.q4_dn_g.byte_len()
            + self.q4_dn_out.byte_len()
            + self.q4_wy_w.byte_len()
            + self.q4_wy_u.byte_len()
            + self.q4_wy_gcum.byte_len()
            + self.q4_wy_m.byte_len()
            + self.q4_q_gate.byte_len()
            + self.q4_idx_q.byte_len()
            + self.q4_idx_k.byte_len()
            + self.q4_qsa_scores.byte_len()
            + self.q4_qsa_sel_pos.byte_len()
            + self.q4_qsa_sel_cnt.byte_len()
            + self.q4_moe_top_idx.byte_len()
            + self.q4_moe_top_w.byte_len()
            + self.q4_moe_act_qs.byte_len()
            + self.q4_moe_act_sc.byte_len()
            + self.moe_act_q8_sums.byte_len()
            + self.q4_moe_act.byte_len()
            + self.q4_moe_act_rot.byte_len()
            + self.q4_moe_expert_offsets.byte_len()
            + self.q4_moe_sorted_tok.byte_len()
            + self.q4_moe_sorted_w.byte_len()
            + self.q4_moe_slot_to_sorted.byte_len()
            + self.q4_moe_grouped_x_qs.byte_len()
            + self.q4_moe_grouped_x_sc.byte_len()
            + self.q4_moe_grouped_out.byte_len()
            + self.q4_moe_sh_out.byte_len()
            + self.q4_moe_sh_gate.byte_len()
            + self.q4_ple_k.byte_len()
            + self.q4_ple_q.byte_len()
            + self.q4_ple_v.byte_len()
            + self.q4_ple_conv.byte_len()
            + self.q4_ple_emb.byte_len()
            + self.q4_mtp_prev_hc.byte_len()
            + self.q4_mtp_te.byte_len()
            + self.q4_mtp_te_n.byte_len()
            + self.q4_mtp_hs_n.byte_len()
            + self.q4_mtp_te_rep.byte_len()
            + self.q4_mtp_eh_in.byte_len()
            + self.step_meta.byte_len()
            + self.batch_block_tables.byte_len()
            + self.batch_positions.byte_len()
            + self.batch_seq_lens.byte_len()
            + self.comm_b1_bf16_tx.byte_len()
            + self.comm_b1_bf16_rx.byte_len()
            + self.comm_b1_f32.byte_len()
            + self.mm_normed_fwht.byte_len()
            + self.mm_q_rot.byte_len()
            + self.mm_attn_out_rot.byte_len()
            + self.mm_attn_partial_out.byte_len()
            + self.mm_attn_partial_ml.byte_len()
            + self.mm_iq.byte_len()
            + self.mm_iq_rot.byte_len()
            + self.mm_ik.byte_len()
            + self.mm_msa_scores.byte_len()
            + self.mm_msa_sel_blocks.byte_len()
            + self.mm_msa_stage_vals.byte_len()
            + self.mm_msa_stage_idxs.byte_len()
            + self.mm_msa_sel_pos.byte_len()
            + self.mm_msa_sel_cnt.byte_len()
            + self.mm_moe_top_idx.byte_len()
            + self.mm_moe_top_w.byte_len()
            + self.mm_moe_act.byte_len()
            + self.mm_moe_act_rot.byte_len()
            + self.mm_shared_out.byte_len()
            + self.mm_dense_act_rot.byte_len()
            + self.mm_comm_buf.byte_len()
            + self.mm_comm_bf16_tx.byte_len()
            + self.mm_comm_bf16_rx.byte_len()
            + self.mm_moe_slot_out.byte_len()
            + self.mm_moe_tile_meta.byte_len()
            + self.mm_moe_tile_count.byte_len()
            + self.mm_moe_super_meta.byte_len()
            + self.mm_moe_super_count.byte_len()
            + self.hy4_hc_mixes.byte_len()
            + self.hy4_hc_pre.byte_len()
            + self.hy4_hc_post.byte_len()
            + self.hy4_cur.byte_len()
            + self.hy4_block_out.byte_len()
            + self.hy4_q_a.byte_len()
            + self.hy4_q_nope.byte_len()
            + self.hy4_q_pe.byte_len()
            + self.hy4_q_abs.byte_len()
            + self.hy4_q_gate.byte_len()
            + self.hy4_idx_q.byte_len()
            + self.hy4_idx_w.byte_len()
            + self.hy4_idx_k.byte_len()
            + self.hy4_idx_iv.byte_len()
            + self.hy4_idx_ig.byte_len()
            + self.hy4_idx_scores.byte_len()
            + self.hy4_idx_sel_pos.byte_len()
            + self.hy4_idx_sel_cnt.byte_len()
            + self.hy4_moe_top_idx.byte_len()
            + self.hy4_moe_top_w.byte_len()
            + self.hy4_moe_act.byte_len()
            + self.hy4_latent_in.byte_len()
            + self.hy4_latent_out.byte_len()
            + self.hy4_shexp_out.byte_len()
            + self.hy4_engram_rows.byte_len()
            + self.hy4_engram_valid.byte_len()
            + self.hy4_engram_normed.byte_len()
            + self.hy4_engram_kv.byte_len()
            + self.hy4_engram_bias.byte_len()
            + self.hy4_engram_gate.byte_len()
            + self.hy4_mtp_h.byte_len()) as u64
    }
}
