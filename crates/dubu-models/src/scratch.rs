use dubu_core::DType;
use dubu_kernels::{GpuBuffer, UmaDevice, embedding, gemm, gemv, sampling, uma_quant_kernels};

use crate::config::ModelConfig;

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
pub const MAX_SPEC_VERIFY_K: usize = 16;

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
    pub q4_mtp_prev_hc: GpuBuffer,
    pub q4_mtp_te: GpuBuffer,
    pub q4_mtp_te_n: GpuBuffer,
    pub q4_mtp_hs_n: GpuBuffer,
    pub q4_mtp_te_rep: GpuBuffer,
    pub q4_mtp_eh_in: GpuBuffer,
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
    pub fn new(dev: &UmaDevice, cfg: &ModelConfig, max_batch: usize) -> Self {
        let max_batch = max_batch.max(1);
        let ksplit = dev.profile.q4k_ksplit.max(1);
        let f = &cfg.frontier;
        let hc_mult = match cfg.arch {
            crate::config::ModelArch::Qwen4 => f.qwen4.hc_mult.max(1),
            crate::config::ModelArch::DeepSeekV41 => f.deepseek41.hc_mult.max(1),
            crate::config::ModelArch::Hy4Flash => f.hy4.hc_mult.max(1),
            crate::config::ModelArch::Ernie55 => f.ernie55.hc_mult.max(1),
            _ => 1,
        };
        let stream_hidden = cfg.hidden_size * hc_mult;
        let max_head_dim = cfg
            .head_dim
            .max(f.gemma4.head_dim_global)
            .max(f.gemma4.head_dim_swa)
            .max(f.hy4.kv_lora_rank)
            .max(f.ernie55.hca_head_dim)
            .max(f.ernie55.kv_lora_rank + f.rope_dim);
        let max_q_dim = (cfg.n_heads * max_head_dim * 2)
            .max(
                f.qwen4.ssm_k_heads * f.qwen4.ssm_d_k * 2
                    + f.qwen4.ssm_v_heads * (f.qwen4.ssm_d_v * 2 + 2),
            )
            .max(f.deepseek41.q_lora_rank)
            .max(f.deepseek41.o_groups * f.deepseek41.o_group_rank)
            .max(f.ernie55.o_groups * f.ernie55.o_lora_rank)
            .max(cfg.n_heads * f.hy4.kv_lora_rank.max(max_head_dim))
            .max(cfg.q_dim());
        let max_kv_dim = (cfg.n_kv_heads * max_head_dim)
            .max(f.gemma4.n_kv_heads_global * max_head_dim)
            .max(f.deepseek41.kv_lora_rank + f.deepseek41.csa2_indexer_dim)
            .max(f.ernie55.kv_lora_rank + f.rope_dim)
            .max(cfg.kv_dim());
        let max_inter = cfg
            .intermediate_size
            .max(cfg.expert_intermediate_size)
            .max(f.shared_intermediate_size)
            .max(f.gemma4.ple_dim * cfg.n_layers)
            .max(max_q_dim + 2 * max_kv_dim);
        let max_batch_proj =
            max_inter
                .max(max_q_dim)
                .max(if cfg.arch == crate::config::ModelArch::Inkling2Loop {
                    stream_hidden * 2
                } else {
                    stream_hidden
                });
        let q8_words = (max_batch * max_batch_proj)
            .div_ceil(4)
            .next_multiple_of(4)
            .max(4);
        let q8_blocks = (max_batch * max_batch_proj).div_ceil(32).max(1);

        let is_inkling = matches!(
            cfg.arch,
            crate::config::ModelArch::Inkling2 | crate::config::ModelArch::Inkling2Loop
        );
        let is_ernie55 = cfg.arch == crate::config::ModelArch::Ernie55;
        let is_dsv41 = cfg.arch == crate::config::ModelArch::DeepSeekV41;
        let is_hy4 = cfg.arch == crate::config::ModelArch::Hy4Flash;
        let is_mm = cfg.arch == crate::config::ModelArch::MiniMaxM3;
        let is_qwen4 = cfg.arch == crate::config::ModelArch::Qwen4;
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
            if is_qwen4 || is_inkling || is_ernie55 || is_dsv41 || is_hy4 {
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
        let hy4_len = |n: usize| if is_hy4 || is_ernie55 { n.max(1) } else { 1 };
        let hy4_idx_h = f.hy4.indexer_heads.max(f.ernie55.indexer_n_heads).max(1);
        let hy4_idx_d = f.hy4.indexer_dim.max(f.ernie55.indexer_head_dim).max(1);
        let hy4_kpool = f.hy4.indexer_kpool.max(1);
        let hy4_init_pools = if is_ernie55 {
            cfg.max_context_len.clamp(1, 8192)
        } else {
            cfg.max_context_len.div_ceil(hy4_kpool).clamp(1, 8192)
        };
        let hy4_max_sel = f
            .hy4
            .indexer_top_k
            .saturating_add(hy4_kpool)
            .max(f.ernie55.indexer_top_k + f.sliding_window)
            .max(64);
        let hy4_lat = f
            .hy4
            .expert_latent_length
            .max(f.ernie55.expert_latent_size)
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
            attn_split_out: dev.empty_f32((64 * cfg.n_heads.max(1) * (max_head_dim + 2)).max(1)),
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
            partial_scratch: dev
                .empty_f32((max_batch * max_batch_proj).max(cfg.vocab_size) * (ksplit as usize)),
            x_q8_qs: dev.empty_u32(q8_words),
            x_q8_scales: dev.empty_f32(q8_blocks),
            x_q8_qs_alt: dev.empty_u32(q8_words),
            x_q8_scales_alt: dev.empty_f32(q8_blocks),
            x_q8_sums: dev.empty_u32(q8_blocks),
            x_q8_sums_alt: dev.empty_u32(q8_blocks),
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
            q4_mtp_prev_hc: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_te: dev.empty_f32(q4_len(cfg.hidden_size)),
            q4_mtp_te_n: dev.empty_f32(q4_len(cfg.hidden_size)),
            q4_mtp_hs_n: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_te_rep: dev.empty_f32(q4_len(stream_hidden)),
            q4_mtp_eh_in: dev.empty_f32(q4_len(2 * stream_hidden)),
            batch_block_tables: dev
                .empty_u32(MAX_SPEC_VERIFY_K * cfg.max_context_len.div_ceil(16).max(64)),
            batch_positions: dev.empty_u32(MAX_SPEC_VERIFY_K),
            batch_seq_lens: dev.empty_u32(MAX_SPEC_VERIFY_K),
            comm_b1_len: cfg.hidden_size,
            comm_b1_bf16_tx: dev.empty_u32(cfg.hidden_size.div_ceil(2).max(1)),
            comm_b1_bf16_rx: dev.empty_u32(cfg.hidden_size.div_ceil(2).max(1)),
            comm_b1_f32: dev.empty_f32(cfg.hidden_size.max(1)),
            mm_normed_fwht: dev.empty_f32(
                if is_mm || is_inkling || is_ernie55 || is_dsv41 || is_hy4 {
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
            mm_comm_buf: dev.empty_f32(if is_hy4 || is_ernie55 || is_dsv41 {
                max_batch * cfg.hidden_size
            } else {
                mm_len(cfg.hidden_size)
            }),
            mm_comm_bf16_tx: dev.empty_u32(if is_hy4 || is_ernie55 || is_dsv41 {
                (max_batch * cfg.hidden_size).div_ceil(2)
            } else {
                mm_len(cfg.hidden_size.div_ceil(2))
            }),
            mm_comm_bf16_rx: dev.empty_u32(if is_hy4 || is_ernie55 || is_dsv41 {
                (max_batch * cfg.hidden_size).div_ceil(2)
            } else {
                mm_len(cfg.hidden_size.div_ceil(2))
            }),
            mm_comm_bf16_tx_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 {
                Vec::with_capacity(max_batch * cfg.hidden_size * 2)
            } else {
                Vec::new()
            },
            mm_comm_bf16_rx_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 {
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
                if is_mm || is_qwen4 || is_inkling || is_ernie55 || is_dsv41 || is_hy4 {
                    896 * 34
                } else {
                    1
                },
            ),
            mm_moe_tile_count: dev.empty_u32(1),
            mm_comm_host: if is_mm || is_hy4 || is_ernie55 || is_dsv41 {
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
            hy4_q_nope: dev.empty_f32(hy4_len(max_batch * cfg.n_heads.max(1) * hy4_nope)),
            hy4_q_pe: dev.empty_f32(hy4_len(max_batch * cfg.n_heads.max(1) * f.rope_dim.max(1))),
            hy4_q_abs: dev.empty_f32(hy4_len(max_batch * cfg.n_heads.max(1) * max_head_dim)),
            hy4_q_gate: dev.empty_f32(hy4_len(
                max_batch
                    * cfg
                        .n_heads
                        .max(1)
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

    pub fn upload_tokens(&self, dev: &UmaDevice, tokens: &[u32]) -> GpuBuffer {
        if tokens.len() == 1 && self.token_ids_buf.len >= 1 {
            sampling::write_u32_at(dev, &self.token_ids_buf, 0, tokens[0]);
            self.token_ids_buf.clone()
        } else {
            dev.create_u32(tokens)
        }
    }

    /// Write token IDs into the persistent `token_ids_buf` without allocating or launching a kernel.
    pub fn upload_tokens_in_place(&self, dev: &UmaDevice, tokens: &[u32]) -> GpuBuffer {
        if !tokens.is_empty() && tokens.len() <= self.token_ids_buf.len {
            dev.write_u32(&self.token_ids_buf, tokens);
            self.token_ids_buf.clone()
        } else {
            self.upload_tokens(dev, tokens)
        }
    }

    pub fn ensure_verify_logits(&mut self, dev: &UmaDevice, k: usize, vocab_size: usize) {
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

    pub fn ensure_batch_kv(&mut self, dev: &UmaDevice, tables_len: usize, batch: usize) {
        if self.batch_block_tables.len < tables_len.max(1) {
            self.batch_block_tables = dev.empty_u32(tables_len.max(1));
        }
        if self.batch_positions.len < batch.max(1) {
            self.batch_positions = dev.empty_u32(batch.max(1));
        }
        if self.batch_seq_lens.len < batch.max(1) {
            self.batch_seq_lens = dev.empty_u32(batch.max(1));
        }
    }

    pub fn ensure_q4_qsa(&mut self, dev: &UmaDevice, batch: usize, n_pools: usize, max_sel: usize) {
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

    pub fn ensure_mm_moe_slot_out(&mut self, dev: &UmaDevice, needed: usize) {
        if self.mm_moe_slot_out.len < needed {
            self.mm_moe_slot_out = dev.empty_f32(needed);
        }
    }

    pub fn ensure_hy4_moe_grouped(
        &mut self,
        dev: &UmaDevice,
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
        dev: &UmaDevice,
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
        dev: &UmaDevice,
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

    pub fn ensure_mm_msa_scores(&mut self, dev: &UmaDevice, needed: usize, needed_sel: usize) {
        if self.mm_msa_scores.len < needed {
            self.mm_msa_scores = dev.empty_f32(needed.next_power_of_two().max(needed));
        }
        if self.mm_msa_sel_blocks.len < needed_sel {
            self.mm_msa_sel_blocks = dev.empty_u32(needed_sel.next_power_of_two().max(needed_sel));
        }
    }

    pub fn ensure_mm_msa_stage(&mut self, dev: &UmaDevice, needed: usize) {
        if self.mm_msa_stage_vals.len < needed {
            let cap = needed.next_power_of_two().max(needed);
            self.mm_msa_stage_vals = dev.empty_f32(cap);
            self.mm_msa_stage_idxs = dev.empty_u32(cap);
        }
    }

    pub fn ensure_mm_msa_legacy_sel(
        &mut self,
        dev: &UmaDevice,
        needed_pos: usize,
        needed_cnt: usize,
    ) {
        if self.mm_msa_sel_pos.len < needed_pos {
            self.mm_msa_sel_pos = dev.empty_u32(needed_pos.next_power_of_two().max(needed_pos));
        }
        if self.mm_msa_sel_cnt.len < needed_cnt {
            self.mm_msa_sel_cnt = dev.empty_u32(needed_cnt.next_power_of_two().max(needed_cnt));
        }
    }

    pub fn ensure_mm_comm_buf(&mut self, dev: &UmaDevice, len: usize) {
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

    /// Resize batched decode metadata buffers to exact `batch * max_blocks` and `batch` so
    /// subsequent steps upload in place without allocating new GPU buffers.
    pub fn upload_batch_decode_tables(
        &mut self,
        dev: &UmaDevice,
        flat_tables: &[u32],
        positions: &[u32],
        seq_lens: &[u32],
    ) {
        let tbl_len = flat_tables.len().max(1);
        let b_len = positions.len().max(1);
        if self.batch_block_tables.len != tbl_len {
            self.batch_block_tables = dev.create_u32(flat_tables);
        } else {
            dev.write_u32(&self.batch_block_tables, flat_tables);
        }
        if self.batch_positions.len != b_len {
            self.batch_positions = dev.create_u32(positions);
        } else {
            dev.write_u32(&self.batch_positions, positions);
        }
        if self.batch_seq_lens.len != b_len {
            self.batch_seq_lens = dev.create_u32(seq_lens);
        } else {
            dev.write_u32(&self.batch_seq_lens, seq_lens);
        }
    }

    pub fn ensure_hy4_idx(
        &mut self,
        dev: &UmaDevice,
        batch: usize,
        n_pools: usize,
        max_sel: usize,
    ) {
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

    pub fn ensure_mm_attn_partial(&mut self, dev: &UmaDevice, out_len: usize, ml_len: usize) {
        if self.mm_attn_partial_out.len < out_len {
            self.mm_attn_partial_out = dev.empty_f32(out_len.next_power_of_two().max(out_len));
        }
        if self.mm_attn_partial_ml.len < ml_len {
            self.mm_attn_partial_ml = dev.empty_f32(ml_len.next_power_of_two().max(ml_len));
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
            + self.q4_mtp_prev_hc.byte_len()
            + self.q4_mtp_te.byte_len()
            + self.q4_mtp_te_n.byte_len()
            + self.q4_mtp_hs_n.byte_len()
            + self.q4_mtp_te_rep.byte_len()
            + self.q4_mtp_eh_in.byte_len()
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

/// Device-resident weight matrix supporting zero-copy F32/F16/BF16, Direct GGUF Q4_K,
/// UMA SoA Q4_K/Q4_0/Q8_0, and UMA frontier quants (UQ4_BF, U_PROG24, U3_TMAC, U3_TMAC_64, U2_TMAC).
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
    Bf16Packed {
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
    Q5KSoA {
        qs: GpuBuffer,
        qh: GpuBuffer,
        scales_mins: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q6KSoA {
        ql: GpuBuffer,
        qh: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Q4KDirect {
        raw_u32: GpuBuffer,
        rows: usize,
        cols: usize,
    },
    Uq4Bf {
        qs: GpuBuffer,
        scales_mins: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UProg24 {
        plane_hi: GpuBuffer,
        plane_lo: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Tmac {
        bitplanes: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Tmac64 {
        bitplanes: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2Tmac {
        bitplanes: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U2I8_64 {
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U3Sliced {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    USpq3Ldlq {
        plane_b2: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        outliers: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    URes24 {
        plane_base: GpuBuffer,
        scales_base: GpuBuffer,
        plane_res: GpuBuffer,
        scales_res: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UProg45 {
        plane_b4: GpuBuffer,
        plane_b1: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UProg46 {
        plane_b4: GpuBuffer,
        plane_b2: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    U8H {
        qs: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    UXshTcq {
        trellis_words: GpuBuffer,
        scales: GpuBuffer,
        rows: usize,
        cols: usize,
        padded_rows: usize,
    },
    RowChunked {
        chunks: Vec<WeightMatrix>,
        rows: usize,
        cols: usize,
        dtype: DType,
    },
    /// 2D matrix spilled to OS process Host RAM outside WDDM's GPU commit cap,
    /// streamed on demand into `UmaDevice`'s reusable staging slots (`0..4`).
    HostSpilled(Box<HostSpilledMatrix>),
}

/// Layout tag describing how plane byte buffers in [`HostSpilledMatrix`] map back to a GPU [`WeightMatrix`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostMatrixLayout {
    F32,
    F16Packed,
    Bf16Packed,
    Q4_0SoA {
        scales_per_row_u32: usize,
    },
    Q8_0SoA {
        qs_row_stride_u32: usize,
        scales_per_row_u32: usize,
    },
    Q4KSoA,
    Q5KSoA,
    Q6KSoA,
    Q4KDirect,
    Uq4Bf,
    UProg24,
    U3Tmac,
    U3Tmac64,
    U2Tmac,
    U2I8,
    U2I8_64,
    U3Sliced,
    USpq3Ldlq,
    URes24,
    UProg45,
    UProg46,
    U8H,
    UXshTcq,
}

impl HostMatrixLayout {
    pub fn dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16Packed => DType::F16,
            Self::Bf16Packed => DType::BF16,
            Self::Q4_0SoA { .. } => DType::Q4_0,
            Self::Q8_0SoA { .. } => DType::Q8_0,
            Self::Q4KSoA | Self::Q4KDirect => DType::Q4_K,
            Self::Q5KSoA => DType::Q5_K,
            Self::Q6KSoA => DType::Q6_K,
            Self::Uq4Bf => DType::UQ4_BF,
            Self::UProg24 => DType::U_PROG24,
            Self::U3Tmac => DType::U3_TMAC,
            Self::U3Tmac64 => DType::U3_TMAC_64,
            Self::U2Tmac => DType::U2_TMAC,
            Self::U2I8 => DType::U2_I8,
            Self::U2I8_64 => DType::U2_I8_64,
            Self::U3Sliced => DType::U3_SLICED,
            Self::USpq3Ldlq => DType::U_SPQ3_LDLQ,
            Self::URes24 => DType::U_RES24,
            Self::UProg45 => DType::U_PROG45,
            Self::UProg46 => DType::U_PROG46,
            Self::U8H => DType::U8_H,
            Self::UXshTcq => DType::U_XSH_TCQ,
        }
    }

    pub fn expects_fwht_input(self) -> bool {
        matches!(
            self,
            Self::UProg24
                | Self::U3Tmac
                | Self::U3Tmac64
                | Self::U2Tmac
                | Self::U2I8
                | Self::U2I8_64
                | Self::U3Sliced
                | Self::USpq3Ldlq
                | Self::URes24
                | Self::UProg45
                | Self::UProg46
                | Self::U8H
                | Self::UXshTcq
        )
    }
}

/// Host-RAM-backed 2D matrix planes streamed into reusable GPU staging slots during forward execution.
#[derive(Debug, Clone)]
pub struct HostSpilledMatrix {
    pub layout: HostMatrixLayout,
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub planes: Vec<Vec<u8>>,
}

impl HostSpilledMatrix {
    pub fn host_bytes(&self) -> u64 {
        self.planes.iter().map(|p| p.len() as u64).sum()
    }

    /// Stage this host matrix's plane bytes into `dev` reusable staging slots (`0..planes.len()`).
    pub fn materialize_staged(&self, dev: &UmaDevice) -> WeightMatrix {
        let mut bufs: Vec<GpuBuffer> = self
            .planes
            .iter()
            .enumerate()
            .map(|(i, p)| dev.stage_u32_bytes(i, p))
            .collect();
        let mut next = || bufs.remove(0);
        let rows = self.rows;
        let cols = self.cols;
        let padded_rows = self.padded_rows;
        match self.layout {
            HostMatrixLayout::F32 => WeightMatrix::F32 {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::F16Packed => WeightMatrix::F16Packed {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Bf16Packed => WeightMatrix::Bf16Packed {
                buf: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q4_0SoA { scales_per_row_u32 } => WeightMatrix::Q4_0SoA {
                qs: next(),
                scales: next(),
                rows,
                cols,
                scales_per_row_u32,
            },
            HostMatrixLayout::Q8_0SoA {
                qs_row_stride_u32,
                scales_per_row_u32,
            } => WeightMatrix::Q8_0SoA {
                qs: next(),
                scales: next(),
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            HostMatrixLayout::Q4KSoA => WeightMatrix::Q4KSoA {
                qs: next(),
                scales_mins: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q5KSoA => WeightMatrix::Q5KSoA {
                qs: next(),
                qh: next(),
                scales_mins: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q6KSoA => WeightMatrix::Q6KSoA {
                ql: next(),
                qh: next(),
                scales: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Q4KDirect => WeightMatrix::Q4KDirect {
                raw_u32: next(),
                rows,
                cols,
            },
            HostMatrixLayout::Uq4Bf => WeightMatrix::Uq4Bf {
                qs: next(),
                scales_mins: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UProg24 => WeightMatrix::UProg24 {
                plane_hi: next(),
                plane_lo: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U3Tmac => WeightMatrix::U3Tmac {
                bitplanes: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U3Tmac64 => WeightMatrix::U3Tmac64 {
                bitplanes: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U2Tmac => WeightMatrix::U2Tmac {
                bitplanes: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U2I8 => WeightMatrix::U2I8 {
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U2I8_64 => WeightMatrix::U2I8_64 {
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U3Sliced => WeightMatrix::U3Sliced {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::USpq3Ldlq => WeightMatrix::USpq3Ldlq {
                plane_b2: next(),
                plane_b1: next(),
                scales: next(),
                outliers: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::URes24 => WeightMatrix::URes24 {
                plane_base: next(),
                scales_base: next(),
                plane_res: next(),
                scales_res: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UProg45 => WeightMatrix::UProg45 {
                plane_b4: next(),
                plane_b1: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UProg46 => WeightMatrix::UProg46 {
                plane_b4: next(),
                plane_b2: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::U8H => WeightMatrix::U8H {
                qs: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
            HostMatrixLayout::UXshTcq => WeightMatrix::UXshTcq {
                trellis_words: next(),
                scales: next(),
                rows,
                cols,
                padded_rows,
            },
        }
    }
}

pub fn use_dp4a_gemv(dev: &UmaDevice) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("UMA_GEMV_DP4A")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("false") | Some("no") => Some(false),
            Some("1") | Some("true") | Some("yes") => Some(true),
            _ => None,
        }
    });
    ov.unwrap_or(dev.supports_native_dp4a) && dev.supports_f16
}

/// Returns whether unfused `batch == 1` `Q8_0` projections (`wo`, `ffn_down`) should run
/// explicit `quantize_f32_to_q8_1` + `dp4a` GEMV (`UMA_GEMV_DP4A_UNFUSED=0` uses `f16s` directly).
pub fn use_dp4a_unfused_gemv(dev: &UmaDevice) -> bool {
    static OVERRIDE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let ov = *OVERRIDE.get_or_init(|| {
        match std::env::var("UMA_GEMV_DP4A_UNFUSED")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("0") | Some("false") | Some("no") => Some(false),
            Some("1") | Some("true") | Some("yes") => Some(true),
            _ => None,
        }
    });
    use_dp4a_gemv(dev) && ov.unwrap_or(true)
}

impl WeightMatrix {
    pub fn rows(&self) -> usize {
        match *self {
            Self::F32 { rows, .. }
            | Self::F16Packed { rows, .. }
            | Self::Bf16Packed { rows, .. }
            | Self::Q4_0SoA { rows, .. }
            | Self::Q8_0SoA { rows, .. }
            | Self::Q4KSoA { rows, .. }
            | Self::Q5KSoA { rows, .. }
            | Self::Q6KSoA { rows, .. }
            | Self::Q4KDirect { rows, .. }
            | Self::Uq4Bf { rows, .. }
            | Self::UProg24 { rows, .. }
            | Self::U3Tmac { rows, .. }
            | Self::U3Tmac64 { rows, .. }
            | Self::U2Tmac { rows, .. }
            | Self::U2I8 { rows, .. }
            | Self::U2I8_64 { rows, .. }
            | Self::U3Sliced { rows, .. }
            | Self::USpq3Ldlq { rows, .. }
            | Self::URes24 { rows, .. }
            | Self::UProg45 { rows, .. }
            | Self::UProg46 { rows, .. }
            | Self::U8H { rows, .. }
            | Self::UXshTcq { rows, .. }
            | Self::RowChunked { rows, .. } => rows,
            Self::HostSpilled(ref h) => h.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match *self {
            Self::F32 { cols, .. }
            | Self::F16Packed { cols, .. }
            | Self::Bf16Packed { cols, .. }
            | Self::Q4_0SoA { cols, .. }
            | Self::Q8_0SoA { cols, .. }
            | Self::Q4KSoA { cols, .. }
            | Self::Q5KSoA { cols, .. }
            | Self::Q6KSoA { cols, .. }
            | Self::Q4KDirect { cols, .. }
            | Self::Uq4Bf { cols, .. }
            | Self::UProg24 { cols, .. }
            | Self::U3Tmac { cols, .. }
            | Self::U3Tmac64 { cols, .. }
            | Self::U2Tmac { cols, .. }
            | Self::U2I8 { cols, .. }
            | Self::U2I8_64 { cols, .. }
            | Self::U3Sliced { cols, .. }
            | Self::USpq3Ldlq { cols, .. }
            | Self::URes24 { cols, .. }
            | Self::UProg45 { cols, .. }
            | Self::UProg46 { cols, .. }
            | Self::U8H { cols, .. }
            | Self::UXshTcq { cols, .. }
            | Self::RowChunked { cols, .. } => cols,
            Self::HostSpilled(ref h) => h.cols,
        }
    }

    pub fn dtype(&self) -> DType {
        match self {
            Self::F32 { .. } => DType::F32,
            Self::F16Packed { .. } => DType::F16,
            Self::Bf16Packed { .. } => DType::BF16,
            Self::Q4_0SoA { .. } => DType::Q4_0,
            Self::Q8_0SoA { .. } => DType::Q8_0,
            Self::Q4KSoA { .. } | Self::Q4KDirect { .. } => DType::Q4_K,
            Self::Q5KSoA { .. } => DType::Q5_K,
            Self::Q6KSoA { .. } => DType::Q6_K,
            Self::Uq4Bf { .. } => DType::UQ4_BF,
            Self::UProg24 { .. } => DType::U_PROG24,
            Self::U3Tmac { .. } => DType::U3_TMAC,
            Self::U3Tmac64 { .. } => DType::U3_TMAC_64,
            Self::U2Tmac { .. } => DType::U2_TMAC,
            Self::U2I8 { .. } => DType::U2_I8,
            Self::U2I8_64 { .. } => DType::U2_I8_64,
            Self::U3Sliced { .. } => DType::U3_SLICED,
            Self::USpq3Ldlq { .. } => DType::U_SPQ3_LDLQ,
            Self::URes24 { .. } => DType::U_RES24,
            Self::UProg45 { .. } => DType::U_PROG45,
            Self::UProg46 { .. } => DType::U_PROG46,
            Self::U8H { .. } => DType::U8_H,
            Self::UXshTcq { .. } => DType::U_XSH_TCQ,
            Self::RowChunked { dtype, .. } => *dtype,
            Self::HostSpilled(h) => h.layout.dtype(),
        }
    }

    pub fn expects_fwht_input(&self) -> bool {
        match self {
            Self::RowChunked { chunks, .. } => chunks.first().is_some_and(Self::expects_fwht_input),
            Self::HostSpilled(h) => h.layout.expects_fwht_input(),
            _ => matches!(
                self,
                Self::UProg24 { .. }
                    | Self::U3Tmac { .. }
                    | Self::U3Tmac64 { .. }
                    | Self::U2Tmac { .. }
                    | Self::U2I8 { .. }
                    | Self::U2I8_64 { .. }
                    | Self::U3Sliced { .. }
                    | Self::USpq3Ldlq { .. }
                    | Self::URes24 { .. }
                    | Self::UProg45 { .. }
                    | Self::UProg46 { .. }
                    | Self::U8H { .. }
                    | Self::UXshTcq { .. }
            ),
        }
    }

    pub fn gpu_bytes(&self) -> u64 {
        match self {
            Self::F32 { buf, .. }
            | Self::F16Packed { buf, .. }
            | Self::Bf16Packed { buf, .. }
            | Self::Q4KDirect { raw_u32: buf, .. } => buf.byte_len() as u64,
            Self::Q4_0SoA { qs, scales, .. }
            | Self::Q8_0SoA { qs, scales, .. }
            | Self::U3Tmac {
                bitplanes: qs,
                scales,
                ..
            }
            | Self::U3Tmac64 {
                bitplanes: qs,
                scales,
                ..
            }
            | Self::U2Tmac {
                bitplanes: qs,
                scales,
                ..
            }
            | Self::U2I8 {
                plane_b2: qs,
                scales,
                ..
            }
            | Self::U2I8_64 {
                plane_b2: qs,
                scales,
                ..
            }
            | Self::U8H { qs, scales, .. }
            | Self::UXshTcq {
                trellis_words: qs,
                scales,
                ..
            } => (qs.byte_len() + scales.byte_len()) as u64,
            Self::Q4KSoA {
                qs, scales_mins, ..
            }
            | Self::Uq4Bf {
                qs, scales_mins, ..
            } => (qs.byte_len() + scales_mins.byte_len()) as u64,
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                ..
            }
            | Self::U3Sliced {
                plane_b2: plane_hi,
                plane_b1: plane_lo,
                scales,
                ..
            }
            | Self::UProg45 {
                plane_b4: plane_hi,
                plane_b1: plane_lo,
                scales,
                ..
            }
            | Self::UProg46 {
                plane_b4: plane_hi,
                plane_b2: plane_lo,
                scales,
                ..
            }
            | Self::Q5KSoA {
                qs: plane_hi,
                qh: plane_lo,
                scales_mins: scales,
                ..
            }
            | Self::Q6KSoA {
                ql: plane_hi,
                qh: plane_lo,
                scales,
                ..
            } => (plane_hi.byte_len() + plane_lo.byte_len() + scales.byte_len()) as u64,
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                ..
            } => {
                (plane_b2.byte_len()
                    + plane_b1.byte_len()
                    + scales.byte_len()
                    + outliers.byte_len()) as u64
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                ..
            } => {
                (plane_base.byte_len()
                    + scales_base.byte_len()
                    + plane_res.byte_len()
                    + scales_res.byte_len()) as u64
            }
            Self::RowChunked { chunks, .. } => chunks.iter().map(Self::gpu_bytes).sum(),
            Self::HostSpilled(_) => 0,
        }
    }

    /// Bytes held in Host RAM outside WDDM's GPU memory heap.
    pub fn host_bytes(&self) -> u64 {
        match self {
            Self::HostSpilled(h) => h.host_bytes(),
            Self::RowChunked { chunks, .. } => chunks.iter().map(Self::host_bytes).sum(),
            _ => 0,
        }
    }

    fn copy_chunk_rows_out(
        dev: &UmaDevice,
        tmp: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        c_rows: usize,
        total_rows: usize,
        row_off: usize,
    ) {
        if batch == 1 {
            crate::arch::copy_slice(dev, tmp, out, 0, row_off, c_rows);
        } else {
            dubu_kernels::sampling::copy_rows_strided_2d(
                dev, tmp, out, batch, c_rows, total_rows, row_off,
            );
        }
    }

    /// Return whether this matrix is eligible for `b=1` `Q8_0 x Q8_1` dp4a GEMV (`rows >= 64`).
    pub fn can_gemv_q8_0_b1(&self) -> bool {
        matches!(
            self,
            Self::Q8_0SoA {
                qs,
                rows,
                cols,
                qs_row_stride_u32,
                ..
            } if *rows >= 64
                && cols.is_multiple_of(32)
                && qs.len.is_multiple_of(4)
                && qs_row_stride_u32.is_multiple_of(4)
        )
    }

    /// Return whether this matrix is eligible for `b=1` `Q4_K x Q8_1` dp4a GEMV (`rows >= 64`).
    pub fn can_gemv_q4k_q8_1_b1(&self) -> bool {
        matches!(
            self,
            Self::Q4KSoA { qs, rows, cols, .. }
                if *rows >= 64
                    && *cols >= 256
                    && cols.is_multiple_of(256)
                    && qs.len.is_multiple_of(4)
        )
    }

    /// Execute `batch == 1` `Q8_0 x Q8_1` or `Q4_K x Q8_1` dp4a GEMV consuming pre-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_q8_1(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_q8_1(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
            && dev.supports_f16
            && *rows >= 64
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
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
            return true;
        }
        if let Self::RowChunked { chunks, rows, .. } = self
            && !chunks.is_empty()
        {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_q8_1(dev, x_q8_qs, x_q8_scales, &tmp) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, 1, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        if let Self::Q4KSoA {
            qs,
            scales_mins,
            rows,
            cols,
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
    }

    /// Execute `Q8_0 x Q8_1` `dp4a` GEMV for `batch in 1..=gemv_max` consuming pre-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_q8_1_batch(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_q8_1_batch(dev, x_q8_qs, x_q8_scales, out, batch);
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if (1..=gemv_max).contains(&batch)
            && let Self::RowChunked { chunks, rows, .. } = self
            && !chunks.is_empty()
        {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_q8_1_batch(dev, x_q8_qs, x_q8_scales, &tmp, batch) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        if (1..=gemv_max).contains(&batch)
            && dev.supports_f16
            && let Self::Q8_0SoA {
                qs,
                scales,
                rows,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            } = self
            && *rows >= 64
            && cols.is_multiple_of(32)
            && qs.len.is_multiple_of(4)
            && qs_row_stride_u32.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            if batch == 1 {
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
            } else {
                gemv::gemv_q8_0_q8_1_small_batch(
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
                    batch,
                );
            }
            return true;
        }
        if batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
    }

    /// Execute `batch == 1` `U_PROG24` `dp4a` GEMV consuming pre-FWHT-quantized `(x_q8_qs, x_q8_scales)`.
    pub fn linear_prequantized_fwht_q8_1(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
        {
            uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                dev,
                plane_hi,
                plane_lo,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
    }

    /// Return whether `batch == 1` native `dp4a + Q8_1_BlockSum` v3 GEMV is supported on `dev`.
    pub fn supports_fwht_q8_1_dp4a(&self, dev: &UmaDevice) -> bool {
        if !dev.supports_native_dp4a
            || !dev.supports_f16
            || dev.plane_size_min < 16
            || !self.cols().is_multiple_of(32)
        {
            return false;
        }
        match self {
            Self::RowChunked { chunks, .. } => {
                !chunks.is_empty() && chunks.iter().all(|c| c.supports_fwht_q8_1_dp4a(dev))
            }
            Self::UProg24 {
                plane_hi, plane_lo, ..
            } => plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2),
            Self::U2I8 { .. }
            | Self::U2I8_64 { .. }
            | Self::U3Sliced { .. }
            | Self::USpq3Ldlq { .. }
            | Self::URes24 { .. }
            | Self::UProg45 { .. }
            | Self::UProg46 { .. }
            | Self::U8H { .. } => true,
            _ => false,
        }
    }

    /// Execute `batch == 1` `dp4a + Q8_1_BlockSum` GEMV consuming pre-FWHT-quantized
    /// `(x_q8_qs, x_q8_scales, x_q8_sums)` across all v3 formats (and `RowChunked`).
    pub fn linear_prequantized_fwht_q8_1_blocksum(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if !dev.supports_native_dp4a
            || !dev.supports_f16
            || dev.plane_size_min < 16
            || !self.cols().is_multiple_of(32)
            || !x_q8_qs.len.is_multiple_of(4)
        {
            return false;
        }
        if let Self::RowChunked { chunks, rows, .. } = self {
            if !self.supports_fwht_q8_1_dp4a(dev) {
                return false;
            }
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            if max_c_rows == 0 {
                return false;
            }
            let tmp = dev.empty_f32(max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                if !chunk.linear_prequantized_fwht_q8_1_blocksum(
                    dev,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    &tmp,
                ) {
                    return false;
                }
                Self::copy_chunk_rows_out(dev, &tmp, out, 1, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return true;
        }
        let cols = self.cols();
        match self {
            Self::U2I8 {
                plane_b2,
                scales,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
                    dev,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::U2I8_64 {
                plane_b2,
                scales,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_u2_i8_q8_1_dp4a(
                    dev,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    true,
                );
                true
            }
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_u3_sliced_q8_1_dp4a(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_uspq3_ldlq_q8_1_dp4a(
                    dev,
                    plane_b2,
                    plane_b1,
                    scales,
                    outliers,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                ..
            } if plane_hi.len.is_multiple_of(2) && plane_lo.len.is_multiple_of(2) => {
                uma_quant_kernels::gemv_uprog24_full_q8_1_blocksum_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_ures24_q8_1_dp4a(
                    dev,
                    plane_base,
                    scales_base,
                    plane_res,
                    scales_res,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            Self::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_uprog45_q8_1_dp4a(
                    dev,
                    plane_b4,
                    plane_b1,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    false,
                );
                true
            }
            Self::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_uprog46_q8_1_dp4a(
                    dev,
                    plane_b4,
                    plane_b2,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    x_q8_sums,
                    out,
                    *rows,
                    cols,
                    6,
                );
                true
            }
            Self::U8H {
                qs, scales, rows, ..
            } => {
                dubu_kernels::uma_quant_v3_kernels::gemv_u8_h_q8_1_dp4a(
                    dev,
                    qs,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    cols,
                );
                true
            }
            _ => false,
        }
    }

    /// Dispatch pre-FWHT `Q8_1` linear projection for `UProg24` across `batch == 1` (GEMV),
    /// `batch in 2..=15` (multi-token verify GEMV), or `batch >= 16` (`64×64` DP4A GEMM).
    pub fn linear_prequantized_fwht_q8_1_batch(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1_batch(
                dev,
                x_q8_qs,
                x_q8_scales,
                out,
                batch,
            );
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
        {
            if batch == 1
                && plane_hi.len.is_multiple_of(2)
                && plane_lo.len.is_multiple_of(2)
                && x_q8_qs.len.is_multiple_of(4)
            {
                uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                );
                return true;
            }
            if (2..=15).contains(&batch)
                && plane_hi.len.is_multiple_of(2)
                && plane_lo.len.is_multiple_of(2)
                && x_q8_qs.len.is_multiple_of(4)
            {
                uma_quant_kernels::gemv_uprog24_verify_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    *rows,
                    *cols,
                    batch,
                );
                return true;
            }
            if batch >= 16 {
                uma_quant_kernels::gemm_uprog24_full_q8_1_dp4a(
                    dev,
                    plane_hi,
                    plane_lo,
                    scales,
                    x_q8_qs,
                    x_q8_scales,
                    out,
                    batch,
                    *rows,
                    *cols,
                );
                return true;
            }
        }
        false
    }

    /// Dispatch pre-FWHT `Q8_1` `2.25 bpw` draft (`plane_hi` only) GEMV for `UProg24` (`batch == 1`).
    pub fn linear_prequantized_fwht_q8_1_draft(
        &self,
        dev: &UmaDevice,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        out: &GpuBuffer,
    ) -> bool {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            return staged.linear_prequantized_fwht_q8_1_draft(dev, x_q8_qs, x_q8_scales, out);
        }
        if let Self::UProg24 {
            plane_hi,
            scales,
            rows,
            cols,
            ..
        } = self
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && plane_hi.len.is_multiple_of(2)
            && x_q8_qs.len.is_multiple_of(4)
        {
            uma_quant_kernels::gemv_uprog24_draft_q8_1_dp4a(
                dev,
                plane_hi,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return true;
        }
        false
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
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
            return;
        }
        if self.expects_fwht_input()
            && (batch > 1 || !dev.supports_native_dp4a || !dev.supports_f16)
        {
            self.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear_with_q8_1(dev, x, &tmp, partial_scratch, x_q8_qs, x_q8_scales, batch);
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && x.len.is_multiple_of(4)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, 1, *cols);
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return;
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
        {
            if (1..=gemv_max).contains(&batch)
                && use_dp4a_unfused_gemv(dev)
                && *rows >= 64
                && cols.is_multiple_of(32)
                && x.len.is_multiple_of(4)
                && qs.len.is_multiple_of(4)
                && qs_row_stride_u32.is_multiple_of(4)
            {
                gemv::quantize_f32_to_q8_1(dev, x, x_q8_qs, x_q8_scales, batch, *cols);
                if batch == 1 {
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
                } else {
                    gemv::gemv_q8_0_q8_1_small_batch(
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
                        batch,
                    );
                }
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
        if let Self::UProg24 { cols, .. } = self
            && dev.supports_native_dp4a
            && !dev.supports_cmma_f16_f32
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && x.len.is_multiple_of(4)
            && x_q8_qs.len >= (batch * cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= batch * cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, batch * *cols);
            if self.linear_prequantized_fwht_q8_1_batch(dev, x_q8_qs, x_q8_scales, out, batch) {
                return;
            }
        }
        if let Self::UProg24 {
            plane_hi,
            plane_lo,
            scales,
            rows,
            cols,
            ..
        } = self
            && batch == 1
            && dev.supports_native_dp4a
            && dev.supports_f16
            && dev.plane_size_min >= 16
            && cols.is_multiple_of(32)
            && x.len.is_multiple_of(4)
            && plane_hi.len.is_multiple_of(2)
            && plane_lo.len.is_multiple_of(2)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1(dev, x, x_q8_qs, x_q8_scales, *cols);
            uma_quant_kernels::gemv_uprog24_full_q8_1_dp4a(
                dev,
                plane_hi,
                plane_lo,
                scales,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch linear projection using online FWHT + `Q8_1_BlockSum` for all v3 formats when
    /// `batch == 1` on `dp4a` targets, falling back cleanly to [`Self::linear_with_q8_1`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_blocksum(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        if batch == 1
            && self.supports_fwht_q8_1_dp4a(dev)
            && x.len.is_multiple_of(4)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
            && x_q8_sums.len >= cols / 32
        {
            uma_quant_kernels::fwht_rows_block32_q8_1_blocksum(
                dev,
                x,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                cols,
            );
            if self.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
            ) {
                return;
            }
        }
        self.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Reuse precomputed `(x_q8_qs, x_q8_scales, x_q8_sums)` for paired v3 projections at `batch == 1`,
    /// falling back to [`Self::linear_with_q8_1_reuse_x`] otherwise.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x_blocksum(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        x_q8_sums: &GpuBuffer,
        batch: usize,
    ) {
        let cols = self.cols();
        if batch == 1
            && self.supports_fwht_q8_1_dp4a(dev)
            && x_q8_qs.len >= (cols / 4).next_multiple_of(4)
            && x_q8_scales.len >= cols / 32
            && x_q8_sums.len >= cols / 32
            && self.linear_prequantized_fwht_q8_1_blocksum(
                dev,
                x_q8_qs,
                x_q8_scales,
                x_q8_sums,
                out,
            )
        {
            return;
        }
        self.linear_with_q8_1_reuse_x(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Dispatch linear projection like [`Self::linear_with_q8_1`], reusing pre-quantized `(x_q8_qs, x_q8_scales)`
    /// for `batch > dense_gemv_max_batch` (avoiding duplicate `Q8_1` quantization across paired projections).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_with_q8_1_reuse_x(
        &self,
        dev: &UmaDevice,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        batch: usize,
    ) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear_with_q8_1_reuse_x(
                dev,
                x,
                out,
                partial_scratch,
                x_q8_qs,
                x_q8_scales,
                batch,
            );
            return;
        }
        if self.expects_fwht_input()
            && (batch > 1 || !dev.supports_native_dp4a || !dev.supports_f16)
        {
            self.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear_with_q8_1_reuse_x(
                    dev,
                    x,
                    &tmp,
                    partial_scratch,
                    x_q8_qs,
                    x_q8_scales,
                    batch,
                );
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch == 1
            && use_dp4a_unfused_gemv(dev)
            && dev.supports_native_dp4a
            && dev.supports_f16
            && let Self::Q4KSoA {
                qs,
                scales_mins,
                rows,
                cols,
            } = self
            && *rows >= 64
            && *cols >= 256
            && cols.is_multiple_of(256)
            && qs.len.is_multiple_of(4)
            && x_q8_qs.len.is_multiple_of(4)
        {
            gemv::gemv_q4k_soa_q8_1_b1(
                dev,
                qs,
                scales_mins,
                x_q8_qs,
                x_q8_scales,
                out,
                *rows,
                *cols,
            );
            return;
        }
        if let Self::Q8_0SoA {
            qs,
            scales,
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        } = self
        {
            if (1..=gemv_max).contains(&batch)
                && use_dp4a_unfused_gemv(dev)
                && *rows >= 64
                && cols.is_multiple_of(32)
                && qs.len.is_multiple_of(4)
                && qs_row_stride_u32.is_multiple_of(4)
                && x_q8_qs.len.is_multiple_of(4)
            {
                if batch == 1 {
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
                } else {
                    gemv::gemv_q8_0_q8_1_small_batch(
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
                        batch,
                    );
                }
                return;
            }
            if batch > gemv_max {
                gemm::gemm_q8_0_soa_with_prequantized_scratch(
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
        self.linear_with_q8_1(dev, x, out, partial_scratch, x_q8_qs, x_q8_scales, batch);
    }

    /// Dispatch linear projection on an ALREADY block-32 FWHT-rotated activation `x_rot`.
    /// For non-FWHT weight formats, callers must pass unrotated input via [`Self::linear`].
    pub fn linear_pre_fwht(
        &self,
        dev: &UmaDevice,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
            }
            Self::UProg24 {
                plane_hi,
                plane_lo,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    uma_quant_kernels::gemv_uprog24_full(
                        dev, plane_hi, plane_lo, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    uma_quant_kernels::gemm_uprog24_full(
                        dev, plane_hi, plane_lo, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U3Tmac64 {
                bitplanes,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    uma_quant_kernels::gemv_u3_tmac_64_rowquad(
                        dev, bitplanes, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    uma_quant_kernels::gemm_u3_tmac_64(
                        dev, bitplanes, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U2Tmac {
                bitplanes,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    uma_quant_kernels::gemv_u2_tmac_rowquad(
                        dev, bitplanes, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    uma_quant_kernels::gemm_u2_tmac(
                        dev, bitplanes, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U3Tmac {
                bitplanes,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    uma_quant_kernels::gemv_u3_tmac_rowquad(
                        dev, bitplanes, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    let row_in = dev.empty_f32(*cols);
                    let row_out = dev.empty_f32(*rows);
                    // Fallback: copy per token through `gemv_u3_tmac_rowquad` if `U3_TMAC` is ever batched.
                    for t in 0..batch {
                        crate::arch::copy_slice(dev, x_rot, &row_in, t * *cols, 0, *cols);
                        uma_quant_kernels::gemv_u3_tmac_rowquad(
                            dev, bitplanes, scales, &row_in, &row_out, *rows, *cols,
                        );
                        crate::arch::copy_slice(dev, &row_out, out, 0, t * *rows, *rows);
                    }
                }
            }
            Self::U2I8 {
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_u2_i8(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_u2_i8(
                        dev, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U2I8_64 {
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_u2_i8_64(
                        dev, plane_b2, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_u2_i8_64(
                        dev, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U3Sliced {
                plane_b2,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::USpq3Ldlq {
                plane_b2,
                plane_b1,
                scales,
                outliers,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uspq3_ldlq(
                        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_uspq3_ldlq(
                        dev, plane_b2, plane_b1, scales, outliers, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::URes24 {
                plane_base,
                scales_base,
                plane_res,
                scales_res,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_ures24(
                        dev,
                        plane_base,
                        scales_base,
                        plane_res,
                        scales_res,
                        x_rot,
                        out,
                        *rows,
                        *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_ures24(
                        dev,
                        plane_base,
                        scales_base,
                        plane_res,
                        scales_res,
                        x_rot,
                        out,
                        batch,
                        *rows,
                        *cols,
                    );
                }
            }
            Self::UProg45 {
                plane_b4,
                plane_b1,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, *rows, *cols, false,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::UProg46 {
                plane_b4,
                plane_b2,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, *rows, *cols, 6,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::U8H {
                qs,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_u8_h(
                        dev, qs, scales, x_rot, out, *rows, *cols,
                    );
                } else {
                    dubu_kernels::uma_quant_v3_kernels::gemm_u8_h(
                        dev, qs, scales, x_rot, out, batch, *rows, *cols,
                    );
                }
            }
            Self::UXshTcq {
                trellis_words,
                scales,
                rows,
                cols,
                ..
            } => {
                if batch == 1 {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uxsh_tcq(
                        dev,
                        trellis_words,
                        scales,
                        x_rot,
                        out,
                        *rows,
                        *cols,
                    );
                } else {
                    let row_in = dev.empty_f32(*cols);
                    let row_out = dev.empty_f32(*rows);
                    for t in 0..batch {
                        crate::arch::copy_slice(dev, x_rot, &row_in, t * *cols, 0, *cols);
                        dubu_kernels::uma_quant_v3_kernels::gemv_uxsh_tcq(
                            dev,
                            trellis_words,
                            scales,
                            &row_in,
                            &row_out,
                            *rows,
                            *cols,
                        );
                        crate::arch::copy_slice(dev, &row_out, out, 0, t * *rows, *rows);
                    }
                }
            }
            Self::RowChunked { chunks, rows, .. } => {
                let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
                let tmp = dev.empty_f32(batch * max_c_rows);
                let mut row_off = 0usize;
                for chunk in chunks {
                    let c_rows = chunk.rows();
                    chunk.linear_pre_fwht(dev, x_rot, &tmp, partial_scratch, batch);
                    Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                    row_off += c_rows;
                }
            }
            _ => self.linear(dev, x_rot, out, partial_scratch, batch),
        }
    }

    /// Draft-mode `linear_pre_fwht`: for progressive formats at `batch == 1`, reads only base prefix planes.
    pub fn linear_draft_pre_fwht(
        &self,
        dev: &UmaDevice,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if batch == 1 {
            match self {
                Self::HostSpilled(h) => {
                    let staged = h.materialize_staged(dev);
                    staged.linear_draft_pre_fwht(dev, x_rot, out, partial_scratch, batch);
                    return;
                }
                Self::UProg24 {
                    plane_hi,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    uma_quant_kernels::gemv_uprog24_draft(
                        dev, plane_hi, scales, x_rot, out, *rows, *cols,
                    );
                    return;
                }
                Self::U3Sliced {
                    plane_b2,
                    plane_b1,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_v3_kernels::gemv_u3_sliced(
                        dev, plane_b2, plane_b1, scales, x_rot, out, *rows, *cols, true,
                    );
                    return;
                }
                Self::URes24 {
                    plane_base,
                    scales_base,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_v3_kernels::gemv_ures24_draft(
                        dev,
                        plane_base,
                        scales_base,
                        x_rot,
                        out,
                        *rows,
                        *cols,
                    );
                    return;
                }
                Self::UProg45 {
                    plane_b4,
                    plane_b1,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uprog45(
                        dev, plane_b4, plane_b1, scales, x_rot, out, *rows, *cols, true,
                    );
                    return;
                }
                Self::UProg46 {
                    plane_b4,
                    plane_b2,
                    scales,
                    rows,
                    cols,
                    ..
                } => {
                    dubu_kernels::uma_quant_v3_kernels::gemv_uprog46(
                        dev, plane_b4, plane_b2, scales, x_rot, out, *rows, *cols, 4,
                    );
                    return;
                }
                _ => {}
            }
        }
        self.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
    }

    /// Dispatch linear projection `out = x * W^T`, optionally offloading compute-bound prefill
    /// projections (all `WeightMatrix` formats via `npu_bridge` + bounded FP16 cache) through
    /// an active [`dubu_npu::NpuSession`].
    /// Falls back transparently to CubeCL GPU kernels on any mismatch or runtime error.
    pub fn linear_maybe_npu(
        &self,
        dev: &UmaDevice,
        npu: Option<&dubu_npu::NpuSession>,
        x: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::npu_bridge::try_linear_npu(dev, session, self, x, out, batch, false)
        {
            return;
        }
        self.linear(dev, x, out, partial_scratch, batch);
    }

    /// Dispatch pre-FWHT linear projection `out = x_rot * W^T`, optionally offloading compute-bound
    /// prefill projections through an active [`dubu_npu::NpuSession`].
    pub fn linear_pre_fwht_maybe_npu(
        &self,
        dev: &UmaDevice,
        npu: Option<&dubu_npu::NpuSession>,
        x_rot: &GpuBuffer,
        out: &GpuBuffer,
        partial_scratch: &GpuBuffer,
        batch: usize,
    ) {
        if let Some(session) = npu
            && crate::npu_bridge::try_linear_npu(dev, session, self, x_rot, out, batch, true)
        {
            return;
        }
        self.linear_pre_fwht(dev, x_rot, out, partial_scratch, batch);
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
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.linear(dev, x, out, partial_scratch, batch);
            return;
        }
        if self.expects_fwht_input() {
            let needed = batch * self.cols();
            if partial_scratch.len >= needed {
                uma_quant_kernels::fwht_rows_block32(dev, x, partial_scratch, needed);
                self.linear_pre_fwht(dev, partial_scratch, out, partial_scratch, batch);
            } else {
                let tmp_rot = dev.empty_f32(needed);
                uma_quant_kernels::fwht_rows_block32(dev, x, &tmp_rot, needed);
                self.linear_pre_fwht(dev, &tmp_rot, out, partial_scratch, batch);
            }
            return;
        }
        let gemv_max = dev.profile.dense_gemv_max_batch.min(8);
        if let Self::RowChunked { chunks, rows, .. } = self {
            let max_c_rows = chunks.iter().map(Self::rows).max().unwrap_or(0);
            let tmp = dev.empty_f32(batch * max_c_rows);
            let mut row_off = 0usize;
            for chunk in chunks {
                let c_rows = chunk.rows();
                chunk.linear(dev, x, &tmp, partial_scratch, batch);
                Self::copy_chunk_rows_out(dev, &tmp, out, batch, c_rows, *rows, row_off);
                row_off += c_rows;
            }
            return;
        }
        if batch <= gemv_max {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemv::gemv_f32(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemv::gemv_f16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemv::gemv_bf16_packed(dev, buf, x, out, *rows, *cols, batch);
                }
                Self::Uq4Bf {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                    ..
                } => {
                    if batch == 1 {
                        if rows.is_multiple_of(4)
                            && cols.is_multiple_of(64)
                            && qs.len.is_multiple_of(4)
                        {
                            uma_quant_kernels::gemv_uq4_bf_vec4(
                                dev,
                                qs,
                                scales_mins,
                                x,
                                out,
                                *rows,
                                *cols,
                            );
                        } else {
                            uma_quant_kernels::gemv_uq4_bf_rowquad(
                                dev,
                                qs,
                                scales_mins,
                                x,
                                out,
                                *rows,
                                *cols,
                            );
                        }
                    } else {
                        uma_quant_kernels::gemm_uq4_bf(
                            dev,
                            qs,
                            scales_mins,
                            x,
                            out,
                            batch,
                            *rows,
                            *cols,
                        );
                    }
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
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q5k_soa(dev, qs, qh, scales_mins, x, out, *rows, *cols, batch);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemv::gemv_q6k_soa(dev, ql, qh, scales, x, out, *rows, *cols, batch);
                }
                Self::UProg24 { .. }
                | Self::U3Tmac { .. }
                | Self::U3Tmac64 { .. }
                | Self::U2Tmac { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::UXshTcq { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        } else {
            match self {
                Self::F32 { buf, rows, cols } => {
                    gemm::gemm_f32(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::F16Packed { buf, rows, cols } => {
                    gemm::gemm_f16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    gemm::gemm_bf16_packed(dev, buf, x, out, batch, *rows, *cols);
                }
                Self::Uq4Bf {
                    qs,
                    scales_mins,
                    rows,
                    cols,
                    ..
                } => {
                    uma_quant_kernels::gemm_uq4_bf(
                        dev,
                        qs,
                        scales_mins,
                        x,
                        out,
                        batch,
                        *rows,
                        *cols,
                    );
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
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q5k_soa(dev, qs, qh, scales_mins, x, out, batch, *rows, *cols);
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    rows,
                    cols,
                } => {
                    gemm::gemm_q6k_soa(dev, ql, qh, scales, x, out, batch, *rows, *cols);
                }
                Self::UProg24 { .. }
                | Self::U3Tmac { .. }
                | Self::U3Tmac64 { .. }
                | Self::U2Tmac { .. }
                | Self::U2I8 { .. }
                | Self::U2I8_64 { .. }
                | Self::U3Sliced { .. }
                | Self::USpq3Ldlq { .. }
                | Self::URes24 { .. }
                | Self::UProg45 { .. }
                | Self::UProg46 { .. }
                | Self::U8H { .. }
                | Self::UXshTcq { .. }
                | Self::RowChunked { .. }
                | Self::HostSpilled(_) => unreachable!(),
            }
        }
    }

    /// Gather token embeddings for `token_ids` into `out` (`[batch, cols]`), supporting vocab sharding.
    pub fn embed_gather_sharded(
        &self,
        dev: &UmaDevice,
        token_ids: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        vocab_offset: usize,
        local_vocab: usize,
    ) {
        match self {
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather_sharded(dev, token_ids, out, batch, vocab_offset, local_vocab);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut wrote = false;
                let mut chunk_off = 0usize;
                let tmp = dev.empty_f32(len);
                for chunk in chunks {
                    let c_rows = chunk.rows();
                    let lo = chunk_off.max(vocab_offset);
                    let hi = (chunk_off + c_rows).min(vocab_offset + local_vocab);
                    if lo < hi {
                        let dst = if !wrote { out } else { &tmp };
                        chunk.embed_gather_sharded(dev, token_ids, dst, batch, lo, hi - lo);
                        if wrote {
                            crate::arch::add_inplace(dev, out, &tmp, len);
                        } else {
                            wrote = true;
                        }
                    }
                    chunk_off += c_rows;
                }
            }
            Self::Bf16Packed { buf, cols, .. } => {
                embedding::embedding_bf16_sharded(
                    dev,
                    buf,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    vocab_offset,
                    local_vocab,
                );
            }
            Self::Q8_0SoA {
                qs,
                scales,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
                ..
            } => {
                embedding::embedding_q8_0_soa_sharded(
                    dev,
                    qs,
                    scales,
                    token_ids,
                    out,
                    batch,
                    *cols,
                    *qs_row_stride_u32,
                    *scales_per_row_u32,
                    vocab_offset,
                    local_vocab,
                );
            }
            _ => {
                assert_eq!(
                    vocab_offset,
                    0,
                    "vocab-sharded embedding requires BF16Packed or Q8_0SoA (got {:?})",
                    self.dtype()
                );
                let _ = local_vocab;
                self.embed_gather(dev, token_ids, out, batch);
            }
        }
    }

    /// Gather token embeddings for `tokens` into `out` (`[tokens.len(), cols]`).
    /// Uses scalar kernel-arg dispatch for `tokens.len() == 1` to avoid per-step GPU buffer allocation.
    pub fn embed_gather_tokens(&self, dev: &UmaDevice, tokens: &[u32], out: &GpuBuffer) {
        if let Self::HostSpilled(h) = self {
            let staged = h.materialize_staged(dev);
            staged.embed_gather_tokens(dev, tokens, out);
            return;
        }
        if tokens.len() == 1 {
            let tok = tokens[0];
            match self {
                Self::F32 { buf, cols, .. } => {
                    embedding::embedding_f32_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::F16Packed { buf, cols, .. } => {
                    embedding::embedding_f16_packed_single(dev, buf, tok, out, *cols);
                    return;
                }
                Self::Bf16Packed { buf, rows, cols } => {
                    embedding::embedding_bf16_sharded_single(dev, buf, tok, out, *cols, 0, *rows);
                    return;
                }
                Self::Q8_0SoA {
                    qs,
                    scales,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                    ..
                } => {
                    embedding::embedding_q8_0_soa_strided_single(
                        dev,
                        qs,
                        scales,
                        tok,
                        out,
                        *cols,
                        *qs_row_stride_u32,
                        *scales_per_row_u32,
                    );
                    return;
                }
                Self::Q4KSoA {
                    qs,
                    scales_mins,
                    cols,
                    ..
                } => {
                    embedding::embedding_q4k_soa_single(dev, qs, scales_mins, tok, out, *cols);
                    return;
                }
                Self::Q5KSoA {
                    qs,
                    qh,
                    scales_mins,
                    cols,
                    ..
                } => {
                    embedding::embedding_q5k_soa_single(dev, qs, qh, scales_mins, tok, out, *cols);
                    return;
                }
                Self::Q6KSoA {
                    ql,
                    qh,
                    scales,
                    cols,
                    ..
                } => {
                    embedding::embedding_q6k_soa_single(dev, ql, qh, scales, tok, out, *cols);
                    return;
                }
                Self::RowChunked { chunks, rows, .. } => {
                    let tok_u = tok as usize;
                    assert!(
                        tok_u < *rows,
                        "RowChunked embed_gather_tokens out of range: tok={tok_u} rows={rows}"
                    );
                    let mut row_off = 0usize;
                    for chunk in chunks {
                        let c_rows = chunk.rows();
                        if tok_u < row_off + c_rows {
                            chunk.embed_gather_tokens(dev, &[(tok_u - row_off) as u32], out);
                            return;
                        }
                        row_off += c_rows;
                    }
                    unreachable!();
                }
                _ => {}
            }
        }
        let g_tok = dev.create_u32(tokens);
        self.embed_gather(dev, &g_tok, out, tokens.len());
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
            Self::HostSpilled(h) => {
                let staged = h.materialize_staged(dev);
                staged.embed_gather(dev, token_ids, out, batch);
            }
            Self::F32 { buf, cols, .. } => {
                embedding::embedding_f32(dev, buf, token_ids, out, batch, *cols);
            }
            Self::F16Packed { buf, cols, .. } => {
                embedding::embedding_f16_packed(dev, buf, token_ids, out, batch, *cols);
            }
            Self::Bf16Packed { buf, rows, cols } => {
                embedding::embedding_bf16_sharded(dev, buf, token_ids, out, batch, *cols, 0, *rows);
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
            Self::Q5KSoA {
                qs,
                qh,
                scales_mins,
                cols,
                ..
            } => {
                embedding::embedding_q5k_soa(
                    dev,
                    qs,
                    qh,
                    scales_mins,
                    token_ids,
                    out,
                    batch,
                    *cols,
                );
            }
            Self::Q6KSoA {
                ql,
                qh,
                scales,
                cols,
                ..
            } => {
                embedding::embedding_q6k_soa(dev, ql, qh, scales, token_ids, out, batch, *cols);
            }
            Self::RowChunked { chunks, cols, .. } => {
                let len = batch * *cols;
                let mut row_off = 0usize;
                let tmp = dev.empty_f32(len);
                for (ci, chunk) in chunks.iter().enumerate() {
                    let c_rows = chunk.rows();
                    let dst = if ci == 0 { out } else { &tmp };
                    chunk.embed_gather_sharded(dev, token_ids, dst, batch, row_off, c_rows);
                    if ci > 0 {
                        crate::arch::add_inplace(dev, out, &tmp, len);
                    }
                    row_off += c_rows;
                }
            }
            Self::Q4_0SoA { .. }
            | Self::Q4KDirect { .. }
            | Self::Uq4Bf { .. }
            | Self::UProg24 { .. }
            | Self::U3Tmac { .. }
            | Self::U3Tmac64 { .. }
            | Self::U2Tmac { .. }
            | Self::U2I8 { .. }
            | Self::U2I8_64 { .. }
            | Self::U3Sliced { .. }
            | Self::USpq3Ldlq { .. }
            | Self::URes24 { .. }
            | Self::UProg45 { .. }
            | Self::UProg46 { .. }
            | Self::U8H { .. }
            | Self::UXshTcq { .. } => {
                panic!("unsupported embedding dtype {:?}", self.dtype());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dubu_kernels::BackendPreference;

    #[test]
    fn row_chunked_q8_0_matches_unchunked_embed_and_linear() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let rows = 160usize;
        let cols = 64usize;
        let mut raw_q8_0 = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let d_bits = dubu_core::f32_to_f16_bits(0.0625 + ((r + b) % 5) as f32 * 0.015625);
                raw_q8_0.extend_from_slice(&d_bits.to_le_bytes());
                for j in 0..32usize {
                    let q = (((r * 7 + b * 11 + j * 3) % 25) as i8) - 12;
                    raw_q8_0.push(q as u8);
                }
            }
        }
        let rep = dubu_core::repack::repack_q8_0(&raw_q8_0, rows, cols).unwrap();
        let (qs_row_stride_u32, scales_per_row_u32) =
            dubu_core::repack::q8_0_row_strides(cols, false);
        let qs_bytes: Vec<u8> = bytemuck::cast_slice(&rep.qs).to_vec();
        let sc_bytes: Vec<u8> = bytemuck::cast_slice(&rep.scales).to_vec();

        let unchunked = WeightMatrix::Q8_0SoA {
            qs: dev.create_u32_from_bytes(&qs_bytes),
            scales: dev.create_u32_from_bytes(&sc_bytes),
            rows,
            cols,
            qs_row_stride_u32,
            scales_per_row_u32,
        };
        let r0 = 64usize;
        let r1 = rows - r0;
        let row_qs_bytes = qs_row_stride_u32 * 4;
        let row_sc_bytes = scales_per_row_u32 * 4;
        let chunked = WeightMatrix::RowChunked {
            chunks: vec![
                WeightMatrix::Q8_0SoA {
                    qs: dev.create_u32_from_bytes(&qs_bytes[..r0 * row_qs_bytes]),
                    scales: dev.create_u32_from_bytes(&sc_bytes[..r0 * row_sc_bytes]),
                    rows: r0,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
                WeightMatrix::Q8_0SoA {
                    qs: dev.create_u32_from_bytes(&qs_bytes[r0 * row_qs_bytes..]),
                    scales: dev.create_u32_from_bytes(&sc_bytes[r0 * row_sc_bytes..]),
                    rows: r1,
                    cols,
                    qs_row_stride_u32,
                    scales_per_row_u32,
                },
            ],
            rows,
            cols,
            dtype: DType::Q8_0,
        };

        for toks in [&[12u32][..], &[120u32][..], &[3, 64, 95, 159][..]] {
            let b = toks.len();
            let o_ref = dev.empty_f32(b * cols);
            let o_chk = dev.empty_f32(b * cols);
            unchunked.embed_gather_tokens(&dev, toks, &o_ref);
            chunked.embed_gather_tokens(&dev, toks, &o_chk);
            let a = dev.read_f32(&o_ref).unwrap();
            let c = dev.read_f32(&o_chk).unwrap();
            for (x, y) in a.iter().zip(c.iter()) {
                assert!((x - y).abs() < 1e-4, "embed mismatch {x} vs {y}");
            }
        }

        let partial = dev.empty_f32(4 * rows);
        for batch in [1usize, 4usize] {
            let x_data: Vec<f32> = (0..batch * cols)
                .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
                .collect();
            let x = dev.create_f32(&x_data);
            let o_ref = dev.empty_f32(batch * rows);
            let o_chk = dev.empty_f32(batch * rows);
            unchunked.linear(&dev, &x, &o_ref, &partial, batch);
            chunked.linear(&dev, &x, &o_chk, &partial, batch);
            let a = dev.read_f32(&o_ref).unwrap();
            let c = dev.read_f32(&o_chk).unwrap();
            for (x, y) in a.iter().zip(c.iter()) {
                assert!(
                    (x - y).abs() < 1e-3,
                    "linear batch={batch} mismatch {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn scratch_byte_len_includes_comm_and_hy4_buffers() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let mut frontier = crate::config::FrontierConfig::default();
        frontier.hy4.hc_mult = 4;
        frontier.hy4.kv_lora_rank = 64;
        frontier.hy4.q_lora_rank = 64;
        let cfg = ModelConfig {
            arch: crate::config::ModelArch::Hy4Flash,
            n_layers: 2,
            hidden_size: 128,
            intermediate_size: 256,
            expert_intermediate_size: 128,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 32,
            vocab_size: 256,
            max_context_len: 512,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_neox: true,
            tie_word_embeddings: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            n_experts: 8,
            n_experts_used: 2,
            frontier,
        };

        let scratch = ExecutionScratch::new(&dev, &cfg, 2);
        let min_expected = (scratch.mm_comm_bf16_rx.byte_len()
            + scratch.hy4_cur.byte_len()
            + scratch.hy4_block_out.byte_len()
            + scratch.hy4_engram_gate.byte_len()
            + scratch.hy4_mtp_h.byte_len()) as u64;
        assert!(scratch.byte_len() >= min_expected);
    }

    #[test]
    fn host_spilled_dense_matrices_match_gpu_across_slot_reuse() {
        let dev = UmaDevice::init(BackendPreference::Auto).unwrap();
        let rows = 64usize;
        let cols = 256usize;
        let batch = 2usize;

        let f32_w: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.015)
            .collect();
        let x_data: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x = dev.create_f32(&x_data);
        let partial = dev.empty_f32(batch * rows * 16);

        // 1. F32
        let f32_bytes: Vec<u8> = bytemuck::cast_slice(&f32_w).to_vec();
        let gpu_f32 = WeightMatrix::F32 {
            buf: dev.create_u32_from_bytes(&f32_bytes),
            rows,
            cols,
        };
        let host_f32 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::F32,
            rows,
            cols,
            padded_rows: rows,
            planes: vec![f32_bytes],
        }));

        // 2. Q8_0SoA
        let mut raw_q8 = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            let row_q8 = dubu_core::quantize_q8_0_row(&f32_w[r * cols..(r + 1) * cols]).unwrap();
            raw_q8.extend_from_slice(&row_q8);
        }
        let rep_q8 = dubu_core::repack_q8_0_multi_bytes(&[(&raw_q8, rows)], cols, false).unwrap();
        let gpu_q8 = WeightMatrix::Q8_0SoA {
            qs: dev.create_u32_from_bytes(&rep_q8.qs),
            scales: dev.create_u32_from_bytes(&rep_q8.scales),
            rows,
            cols,
            qs_row_stride_u32: rep_q8.qs_row_stride_u32,
            scales_per_row_u32: rep_q8.scales_per_row_u32,
        };
        let host_q8 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::Q8_0SoA {
                qs_row_stride_u32: rep_q8.qs_row_stride_u32,
                scales_per_row_u32: rep_q8.scales_per_row_u32,
            },
            rows,
            cols,
            padded_rows: rows,
            planes: vec![rep_q8.qs, rep_q8.scales],
        }));

        // 3. Q4KSoA (valid synthetic BlockQ4K bytes: 144 bytes per 256-weight super-block)
        let mut raw_q4k = vec![0u8; rows * (cols / 256) * 144];
        for (i, b) in raw_q4k.as_chunks_mut::<144>().0.iter_mut().enumerate() {
            let d = dubu_core::f32_to_f16_bits(0.05 + ((i % 7) as f32) * 0.01).to_le_bytes();
            let dmin = dubu_core::f32_to_f16_bits(0.02).to_le_bytes();
            b[0..2].copy_from_slice(&d);
            b[2..4].copy_from_slice(&dmin);
            for (j, slot) in b.iter_mut().enumerate().take(16).skip(4) {
                *slot = ((i * 5 + j) % 63) as u8;
            }
            for (j, slot) in b.iter_mut().enumerate().skip(16) {
                *slot = ((i * 11 + j * 3) & 0xff) as u8;
            }
        }
        let rep_q4k = dubu_core::repack_q4_k(&raw_q4k, rows, cols).unwrap();
        let q4k_qs: Vec<u8> = bytemuck::cast_slice(&rep_q4k.qs).to_vec();
        let q4k_sm: Vec<u8> = bytemuck::cast_slice(&rep_q4k.scales_mins).to_vec();
        let gpu_q4k = WeightMatrix::Q4KSoA {
            qs: dev.create_u32_from_bytes(&q4k_qs),
            scales_mins: dev.create_u32_from_bytes(&q4k_sm),
            rows,
            cols,
        };
        let host_q4k = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::Q4KSoA,
            rows,
            cols,
            padded_rows: rows,
            planes: vec![q4k_qs, q4k_sm],
        }));

        // 4. UProg24
        let rep_up = dubu_core::quantize_uprog24(&f32_w, rows, cols).unwrap();
        let up_hi: Vec<u8> = bytemuck::cast_slice(&rep_up.plane_hi).to_vec();
        let up_lo: Vec<u8> = bytemuck::cast_slice(&rep_up.plane_lo).to_vec();
        let up_sc: Vec<u8> = bytemuck::cast_slice(&rep_up.scales).to_vec();
        let gpu_up = WeightMatrix::UProg24 {
            plane_hi: dev.create_u32_from_bytes(&up_hi),
            plane_lo: dev.create_u32_from_bytes(&up_lo),
            scales: dev.create_u32_from_bytes(&up_sc),
            rows,
            cols,
            padded_rows: rep_up.padded_rows,
        };
        let host_up = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::UProg24,
            rows,
            cols,
            padded_rows: rep_up.padded_rows,
            planes: vec![up_hi, up_lo, up_sc],
        }));

        // 5. U3Sliced
        let rep_u3 = dubu_core::quantize_u3_sliced(&f32_w, rows, cols).unwrap();
        let u3_b2: Vec<u8> = bytemuck::cast_slice(&rep_u3.plane_b2).to_vec();
        let u3_b1: Vec<u8> = bytemuck::cast_slice(&rep_u3.plane_b1).to_vec();
        let u3_sc: Vec<u8> = bytemuck::cast_slice(&rep_u3.scales).to_vec();
        let gpu_u3 = WeightMatrix::U3Sliced {
            plane_b2: dev.create_u32_from_bytes(&u3_b2),
            plane_b1: dev.create_u32_from_bytes(&u3_b1),
            scales: dev.create_u32_from_bytes(&u3_sc),
            rows,
            cols,
            padded_rows: rep_u3.padded_rows,
        };
        let host_u3 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
            layout: HostMatrixLayout::U3Sliced,
            rows,
            cols,
            padded_rows: rep_u3.padded_rows,
            planes: vec![u3_b2, u3_b1, u3_sc],
        }));

        let cases = [
            ("F32", &gpu_f32, &host_f32),
            ("Q8_0SoA", &gpu_q8, &host_q8),
            ("Q4KSoA", &gpu_q4k, &host_q4k),
            ("UProg24", &gpu_up, &host_up),
            ("U3Sliced", &gpu_u3, &host_u3),
        ];

        // Cycle 8 consecutive linear dispatches across formats so staging slots are rewritten
        // repeatedly without corruption and match GPU-resident execution bit-for-bit/within 1e-4.
        let mut refs = Vec::with_capacity(cases.len());
        for (name, gpu, host) in &cases {
            assert_eq!(host.gpu_bytes(), 0, "{name} host_spilled gpu_bytes != 0");
            assert!(host.host_bytes() > 0, "{name} host_spilled host_bytes == 0");
            let out_gpu = dev.empty_f32(batch * rows);
            gpu.linear(&dev, &x, &out_gpu, &partial, batch);
            refs.push(dev.read_f32(&out_gpu).unwrap());
        }

        for iter in 0..8usize {
            let ci = iter % cases.len();
            let (name, _gpu, host) = &cases[ci];
            let out_host = dev.empty_f32(batch * rows);
            host.linear(&dev, &x, &out_host, &partial, batch);
            let got = dev.read_f32(&out_host).unwrap();
            let expected = &refs[ci];
            let max_err = got
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "{name} iter={iter} host-spilled linear drifted: max_err={max_err}"
            );
        }
    }
}
