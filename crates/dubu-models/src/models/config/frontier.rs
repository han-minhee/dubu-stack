use super::*;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum FfnActivation {
    #[default]
    SwiGlu,
    GeGlu,
    SwiGluOai,
    SiTu,
    SwiGluClamped,
    ReluSqrClamped,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Qwen4Config {
    pub hc_mult: usize,
    pub hc_low_rank: usize,
    pub full_attention_interval: usize,
    pub recurrent_layers: Vec<bool>,
    pub compress_ratios: Vec<usize>,
    pub ssm_d_conv: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_d_k: usize,
    pub ssm_d_v: usize,
    pub qsa_indexer_heads: usize,
    pub qsa_indexer_dim: usize,
    pub qsa_compress_ratio: usize,
    pub qsa_top_k: usize,
    pub ple_layers: Vec<usize>,
    pub ple_ngram_size: usize,
    pub ple_n_heads: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_multipliers: Vec<u64>,
    pub ple_vocab_sizes: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_eos_token: u32,
    pub ple_image_token: u32,
    pub ple_conv_kernel: usize,
    pub has_mtp: bool,
}

impl Qwen4Config {
    pub fn is_recurrent_layer(&self, il: usize) -> bool {
        if let Some(&r) = self.recurrent_layers.get(il) {
            r
        } else {
            let interval = self.full_attention_interval.max(1);
            !(il + 1).is_multiple_of(interval)
        }
    }

    pub fn compress_ratio_for_layer(&self, il: usize) -> usize {
        self.compress_ratios
            .get(il)
            .copied()
            .filter(|&r| r > 0)
            .unwrap_or(self.qsa_compress_ratio)
            .max(1)
    }

    pub fn ple_pad_token(&self) -> u32 {
        if self.ple_eos_token != 0 {
            self.ple_eos_token
        } else {
            self.ple_image_token
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Gemma4Config {
    pub head_dim_swa: usize,
    pub head_dim_global: usize,
    pub n_kv_heads_swa: usize,
    pub n_kv_heads_global: usize,
    pub rope_theta_swa: f32,
    pub rope_dim_swa: usize,
    pub rope_dim_global: usize,
    pub n_kv_shared_layers: usize,
    pub ple_dim: usize,
    pub embed_scale: f32,
    pub has_alternative_attn: bool,
    pub has_proportional_rope: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct DeepSeekV41Config {
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub o_groups: usize,
    pub o_group_rank: usize,
    pub n_nope: usize,
    pub scoring_func: String,
    pub compress_rope_theta: f32,
    pub csa2_compress_ratios: Vec<usize>,
    pub csa2_indexer_heads: usize,
    pub csa2_indexer_dim: usize,
    pub csa2_top_k: usize,
    pub csa2_cand_block_size: usize,
    pub csa2_cand_topk_blocks: usize,
    pub csa2_kv_src: Vec<i32>,
    pub csa2_comp_src: Vec<i32>,
    pub csa2_topk_src: Vec<i32>,
    pub csa2_cand_src: Vec<i32>,
    pub engram_layers: Vec<usize>,
    pub engram_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_heads_per_ngram: usize,
    pub engram_multipliers: Vec<u64>,
    pub engram_vocab_sizes: Vec<u64>,
    pub engram_offsets: Vec<u64>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_layer_multipliers: Vec<Vec<u64>>,
    pub engram_layer_vocab_sizes: Vec<Vec<u64>>,
    pub engram_layer_offsets: Vec<Vec<u64>>,
    pub engram_eos_token: u32,
    pub engram_conv_kernel: usize,
    pub engram_token_map: Vec<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Inkling2Config {
    pub attn_res_block_size: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub q_clip: f32,
    pub k_clip: f32,
    pub rel_clip: f32,
    pub tau_alpha: f32,
    pub tau_floor: f32,
    pub shortconv_kernel: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub vocab_unpadded: usize,
}

pub(super) fn default_one_usize() -> usize {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniMaxM3Config {
    #[serde(default = "default_one_usize")]
    pub msa_indexer_heads: usize,
    pub msa_indexer_dim: usize,
    pub msa_block_size: usize,
    pub msa_local_blocks: usize,
    pub msa_top_k: usize,
    pub msa_full_pattern: Vec<bool>,
}

impl Default for MiniMaxM3Config {
    fn default() -> Self {
        Self {
            msa_indexer_heads: 1,
            msa_indexer_dim: 0,
            msa_block_size: 0,
            msa_local_blocks: 0,
            msa_top_k: 0,
            msa_full_pattern: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Hy4FlashConfig {
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_magnitude: f32,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub key_length_mla: usize,
    pub value_length_mla: usize,
    pub rope_freq_base_swa: f32,
    pub head_counts: Vec<usize>,
    pub nextn_head_count: usize,
    pub nextn_is_swa: bool,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_kpool: usize,
    pub indexer_kpool_select_tail: bool,
    pub indexer_types: Vec<bool>,
    pub expert_latent_length: usize,
    pub swiglu_clamp_exp: Vec<f32>,
    pub has_mtp: bool,
    pub engram_layers: Vec<usize>,
    pub engram_ngram_size: usize,
    pub engram_heads_per_ngram: usize,
    pub engram_ple_dim: usize,
    pub engram_pad_token: u32,
    pub engram_multipliers: Vec<u64>,
    pub engram_offsets: Vec<u64>,
    pub engram_vocab_sizes: Vec<u64>,
    pub engram_token_map: Vec<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Ernie55Config {
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub mla_qk_head_dim: usize,
    pub mla_v_head_dim: usize,
    pub hca_head_dim: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub yarn_factor: f32,
    pub yarn_orig_ctx: usize,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub indexer_k_norm_eps: f32,
    pub expert_latent_size: usize,
    pub n_shared_experts: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub multimax: [f32; 8],
    pub has_mtp: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct NemoChonkConfig {
    pub hc_mult: usize,
    pub is_gdp: Vec<bool>,
    pub layer_ffn_len: Vec<usize>,
    pub layer_expert_ffn_len: Vec<usize>,
    pub ssm_conv_kernel: usize,
    pub ssm_d_k: usize,
    pub ssm_n_heads: usize,
    pub ssm_d_v: usize,
    pub ssm_r_steps: usize,
    pub ssm_decay_min: f32,
    pub moe_latent_size: usize,
    pub router_scale: f32,
    pub router_norm: bool,
    pub router_bias_on_logits: bool,
    pub relu_sqr_limit: f32,
    pub indexer_n_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_top_k: usize,
    pub layer_norm_eps: f32,
    pub mtp_layers: usize,
}

impl Default for NemoChonkConfig {
    fn default() -> Self {
        Self {
            hc_mult: 3,
            is_gdp: Vec::new(),
            layer_ffn_len: Vec::new(),
            layer_expert_ffn_len: Vec::new(),
            ssm_conv_kernel: 4,
            ssm_d_k: 128,
            ssm_n_heads: 24,
            ssm_d_v: 64,
            ssm_r_steps: 3,
            ssm_decay_min: 0.0,
            moe_latent_size: 768,
            router_scale: 3.16,
            router_norm: true,
            router_bias_on_logits: false,
            relu_sqr_limit: 16.0,
            indexer_n_heads: 4,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            layer_norm_eps: 1e-6,
            mtp_layers: 0,
        }
    }
}

impl Default for Ernie55Config {
    fn default() -> Self {
        Self {
            q_lora_rank: 1024,
            kv_lora_rank: 512,
            mla_qk_head_dim: 256,
            mla_v_head_dim: 256,
            hca_head_dim: 512,
            o_groups: 8,
            o_lora_rank: 1024,
            compress_ratios: Vec::new(),
            compress_rope_theta: 160_000.0,
            yarn_factor: 1.0,
            yarn_orig_ctx: 65536,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            indexer_n_heads: 64,
            indexer_head_dim: 128,
            indexer_top_k: 2048,
            indexer_k_norm_eps: 1e-6,
            expert_latent_size: 2048,
            n_shared_experts: 1,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            multimax: [0.0; 8],
            has_mtp: false,
        }
    }
}

pub(super) fn default_logit_scale() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct FrontierConfig {
    pub rope_dim: usize,
    pub rope_offset: usize,
    pub final_logit_softcap: f32,
    #[serde(default = "default_logit_scale")]
    pub logit_scale: f32,
    pub post_norm_eps: f32,
    pub embd_rms_norm: bool,
    pub attn_scale: Option<f32>,
    pub sliding_window: usize,
    pub sliding_window_pattern: Vec<bool>,
    pub n_layer_dense_lead: usize,
    pub shared_intermediate_size: usize,
    pub expert_gating_sigmoid: bool,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub has_shared_expert: bool,
    pub shared_expert_gated: bool,
    pub ffn_activation: FfnActivation,
    pub swiglu_oai_alpha: f32,
    pub swiglu_oai_limit: f32,
    pub swiglu_clamp_limit: f32,
    pub qwen4: Qwen4Config,
    pub gemma4: Gemma4Config,
    pub deepseek41: DeepSeekV41Config,
    pub inkling2: Inkling2Config,
    pub minimax_m3: MiniMaxM3Config,
    pub hy4: Hy4FlashConfig,
    pub ernie55: Ernie55Config,
    pub nemochonk: NemoChonkConfig,
    pub ling3: Ling3Config,
    pub llada3_live: Llada3LiveConfig,
    pub fish_omni: FishOmniConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Llada3LiveConfig {
    pub layer_group_size: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub kda_lower_bound: f32,
    pub no_kda_lora: bool,
    pub kda_safe_gate: bool,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub first_k_dense_replace: usize,
    pub mask_token_id: u32,
    pub self_spec_block_size: usize,
    pub bidirectional_preview: bool,
}

impl Default for Llada3LiveConfig {
    fn default() -> Self {
        Self {
            layer_group_size: 4,
            q_lora_rank: 256,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            short_conv_kernel_size: 4,
            kda_lower_bound: -5.0,
            no_kda_lora: true,
            kda_safe_gate: true,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            first_k_dense_replace: 1,
            mask_token_id: 156894,
            self_spec_block_size: 8,
            bidirectional_preview: true,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct FishOmniConfig {
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub layernorm_zero_centered_gamma: bool,
    pub attn_output_gate: bool,
    pub partial_rotary_factor: f32,
    pub shared_expert_gate: bool,
    pub fp8_block_size: [usize; 2],
    pub semantic_start_token_id: u32,
    pub semantic_end_token_id: u32,
    pub audio_pad_token_id: u32,
    pub num_codebooks: usize,
    pub shared_enrichment_layers: usize,
    pub codebook_vocab_size: usize,
}

impl Default for FishOmniConfig {
    fn default() -> Self {
        Self {
            linear_conv_kernel_dim: 4,
            linear_key_head_dim: 128,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_value_head_dim: 128,
            layernorm_zero_centered_gamma: true,
            attn_output_gate: true,
            partial_rotary_factor: 0.25,
            shared_expert_gate: true,
            fp8_block_size: [128, 128],
            semantic_start_token_id: 248099,
            semantic_end_token_id: 252194,
            audio_pad_token_id: 248076,
            num_codebooks: 10,
            shared_enrichment_layers: 4,
            codebook_vocab_size: 4096,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Ling3Config {
    pub layer_is_csa: Vec<bool>,
    pub kda_conv_kernel: usize,
    pub kda_head_dim: usize,
    pub kda_num_heads: usize,
    pub kda_safe_gate: bool,
    pub kda_lower_bound: f32,
    pub no_kda_lora: bool,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub gated_attn_head_wise: bool,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_compress_ratio: usize,
    pub index_weighted_pooling: bool,
    pub index_k_norm_eps: f32,
    pub indexer_rope_interleave: bool,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub expert_swiglu_limits: Vec<f32>,
    pub shared_swiglu_limits: Vec<f32>,
}

impl Default for Ling3Config {
    fn default() -> Self {
        Self {
            layer_is_csa: Vec::new(),
            kda_conv_kernel: 4,
            kda_head_dim: 128,
            kda_num_heads: 64,
            kda_safe_gate: true,
            kda_lower_bound: -5.0,
            no_kda_lora: true,
            q_lora_rank: 1536,
            kv_lora_rank: 512,
            qk_nope_head_dim: 128,
            qk_rope_head_dim: 64,
            v_head_dim: 128,
            gated_attn_head_wise: true,
            index_n_heads: 32,
            index_head_dim: 128,
            index_topk: 2048,
            index_compress_ratio: 4,
            index_weighted_pooling: true,
            index_k_norm_eps: 1e-6,
            indexer_rope_interleave: true,
            n_group: 8,
            topk_group: 4,
            routed_scaling_factor: 2.5,
            norm_topk_prob: true,
            expert_swiglu_limits: Vec::new(),
            shared_swiglu_limits: Vec::new(),
        }
    }
}

impl Ling3Config {
    pub fn is_csa_layer(&self, il: usize) -> bool {
        self.layer_is_csa.get(il).copied().unwrap_or(false)
    }

    pub fn expert_swiglu_limit(&self, il: usize) -> f32 {
        self.expert_swiglu_limits
            .get(il)
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
    }

    pub fn shared_swiglu_limit(&self, il: usize) -> f32 {
        self.shared_swiglu_limits
            .get(il)
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub arch: ModelArch,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub expert_intermediate_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_context_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_neox: bool,
    pub tie_word_embeddings: bool,
    pub has_qkv_bias: bool,
    pub has_qk_norm: bool,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub frontier: FrontierConfig,
}

impl Inkling2Config {
    pub fn total_visits(&self, n_layers: usize) -> usize {
        if self.n_passes <= 1 || self.core_end <= self.core_start || self.core_end > n_layers {
            return n_layers;
        }
        let core_len = self.core_end - self.core_start;
        self.core_start + core_len * self.n_passes + (n_layers - self.core_end)
    }

    pub fn physical_layer(&self, n_layers: usize, visit: usize) -> usize {
        if self.n_passes <= 1 || self.core_end <= self.core_start || self.core_end > n_layers {
            return visit;
        }
        let core_len = self.core_end - self.core_start;
        if visit < self.core_start {
            visit
        } else if visit < self.core_start + core_len * self.n_passes {
            self.core_start + (visit - self.core_start) % core_len
        } else {
            self.core_end + (visit - self.core_start - core_len * self.n_passes)
        }
    }

    pub fn pass_of_visit(&self, n_layers: usize, visit: usize) -> usize {
        if self.n_passes <= 1 || self.core_end <= self.core_start || self.core_end > n_layers {
            return 0;
        }
        let core_len = self.core_end - self.core_start;
        if visit >= self.core_start && visit < self.core_start + core_len * self.n_passes {
            (visit - self.core_start) / core_len
        } else {
            0
        }
    }
}
