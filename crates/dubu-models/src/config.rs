use dubu_core::DeviceProfile;
use dubu_gguf::GgufFile;
use dubu_kv::{KvCacheConfig, KvDType, LayerKvSpec};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] dubu_gguf::GgufError),
    #[error("core error: {0}")]
    Core(#[from] dubu_core::CoreError),
    #[error("kernel error: {0}")]
    Kernel(#[from] dubu_kernels::KernelError),
    #[error("KV error: {0}")]
    Kv(#[from] dubu_kv::KvError),
    #[error("unsupported or invalid model: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, ModelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArch {
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
    Mixtral,
    Qwen4,
    Gemma4,
    DeepSeekV41,
    Inkling2,
    Inkling2Loop,
    MiniMaxM3,
    Hy4Flash,
    Ernie55,
    NemoChonk,
    MuseGlimmer,
}

impl ModelArch {
    pub fn from_gguf_arch(arch: &str, has_experts: bool) -> Result<Self> {
        match arch.to_ascii_lowercase().as_str() {
            "llama" => Ok(if has_experts {
                Self::Mixtral
            } else {
                Self::Llama
            }),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(if has_experts {
                Self::Qwen3Moe
            } else {
                Self::Qwen3
            }),
            "qwen3moe" => Ok(Self::Qwen3Moe),
            "mixtral" => Ok(Self::Mixtral),
            "qwen4exp" | "qwen4" => Ok(Self::Qwen4),
            // Gemma 4 is Google's open-weight family corresponding to "gemini4".
            "gemma4" | "gemini4" => Ok(Self::Gemma4),
            "deepseek41" | "deepseek-v4.1" | "deepseek_v4.1" | "deepseek4" => Ok(Self::DeepSeekV41),
            "inkling2" => Ok(Self::Inkling2),
            "inkling2_loop" | "inkling2-loop" => Ok(Self::Inkling2Loop),
            "minimax-m3" | "minimax_m3" | "minimaxm3" => Ok(Self::MiniMaxM3),
            "hy_v4_flash" | "hy-v4-flash" | "hy4_flash" => Ok(Self::Hy4Flash),
            "ernie5_5" | "ernie55" | "ernie-5.5" | "ernie5_5_moe" => Ok(Self::Ernie55),
            "nemochonk" | "mistral5" | "mistral-5" => Ok(Self::NemoChonk),
            "muse-glimmer" | "muse_glimmer" | "museglimmer" => Ok(Self::MuseGlimmer),
            other => Err(ModelError::Unsupported(format!(
                "architecture {other} is not supported yet"
            ))),
        }
    }

    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Llama | Self::Mixtral => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Qwen3Moe => "qwen3moe",
            Self::Qwen4 => "qwen4exp",
            Self::Gemma4 => "gemma4",
            Self::DeepSeekV41 => "deepseek41",
            Self::Inkling2 => "inkling2",
            Self::Inkling2Loop => "inkling2_loop",
            Self::MiniMaxM3 => "minimax-m3",
            Self::Hy4Flash => "hy_v4_flash",
            Self::Ernie55 => "ernie5_5",
            Self::NemoChonk => "nemochonk",
            Self::MuseGlimmer => "muse-glimmer",
        }
    }

    /// Whether RoPE uses NeoX split-half (`[0..d/2, d/2..d]`) vs interleaved pairs.
    pub const fn uses_neox_rope(self) -> bool {
        matches!(
            self,
            Self::Qwen2
                | Self::Qwen3
                | Self::Qwen3Moe
                | Self::Qwen4
                | Self::Gemma4
                | Self::MiniMaxM3
        )
    }

    pub const fn is_frontier(self) -> bool {
        matches!(
            self,
            Self::Qwen4
                | Self::Gemma4
                | Self::DeepSeekV41
                | Self::Inkling2
                | Self::Inkling2Loop
                | Self::MiniMaxM3
                | Self::Hy4Flash
                | Self::Ernie55
                | Self::NemoChonk
                | Self::MuseGlimmer
        )
    }
}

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

fn default_one_usize() -> usize {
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

fn default_logit_scale() -> f32 {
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

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let meta = &gguf.metadata;
        let arch_str = meta.get_str("general.architecture").unwrap_or("llama");
        let n_experts = meta
            .get_u32(&format!("{arch_str}.expert_count"))
            .unwrap_or(0) as usize;
        let arch = ModelArch::from_gguf_arch(arch_str, n_experts > 0)?;
        let p = arch_str;

        let raw_block_count = meta
            .get_u32(&format!("{p}.block_count"))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.block_count")))?
            as usize;
        let qwen4_nextn_layers = meta
            .get_u32(&format!("{p}.nextn_predict_layers"))
            .unwrap_or(0) as usize;
        let qwen4_mtp_at_raw = matches!(arch, ModelArch::Qwen4)
            && gguf
                .tensors
                .contains_key(&format!("blk.{raw_block_count}.nextn.eh_proj.weight"));
        let qwen4_mtp_inside = matches!(arch, ModelArch::Qwen4)
            && !qwen4_mtp_at_raw
            && qwen4_nextn_layers > 0
            && raw_block_count > qwen4_nextn_layers
            && gguf.tensors.contains_key(&format!(
                "blk.{}.nextn.eh_proj.weight",
                raw_block_count - qwen4_nextn_layers
            ));
        let hy4_indexer_types_raw = if matches!(arch, ModelArch::Hy4Flash) {
            meta.get_bool_array(&format!("{p}.attention.indexer.types"))
                .or_else(|| meta.get_bool_array(&format!("{p}.indexer.types")))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let hy4_has_mtp = matches!(arch, ModelArch::Hy4Flash)
            && ((raw_block_count > 1 && hy4_indexer_types_raw.len() == raw_block_count - 1)
                || gguf
                    .tensors
                    .contains_key(&format!("blk.{}.nextn.eh_proj.weight", raw_block_count - 1))
                || gguf
                    .tensors
                    .contains_key(&format!("blk.{}.nextn_eh_proj.weight", raw_block_count - 1)));
        let nemochonk_nextn_layers = if matches!(arch, ModelArch::NemoChonk) {
            meta.get_u32(&format!("{p}.nextn_predict_layers"))
                .unwrap_or(0) as usize
        } else {
            0
        };
        let nemochonk_has_mtp = matches!(arch, ModelArch::NemoChonk)
            && nemochonk_nextn_layers > 0
            && raw_block_count > nemochonk_nextn_layers
            && gguf.tensors.contains_key(&format!(
                "blk.{}.nextn.eh_proj.weight",
                raw_block_count - nemochonk_nextn_layers
            ));
        let n_layers = if qwen4_mtp_inside {
            raw_block_count - qwen4_nextn_layers
        } else if hy4_has_mtp {
            raw_block_count - 1
        } else if nemochonk_has_mtp {
            raw_block_count - nemochonk_nextn_layers
        } else {
            raw_block_count
        };
        let hidden_size = meta
            .get_u32(&format!("{p}.embedding_length"))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.embedding_length")))?
            as usize;
        let max_array_u32 = |key: &str| -> Option<u32> {
            meta.get_u32_array(key)
                .and_then(|v| v.into_iter().max())
                .or_else(|| {
                    meta.get_i32_array(key)
                        .and_then(|v| v.into_iter().filter(|&x| x >= 0).map(|x| x as u32).max())
                })
        };
        let intermediate_size = meta
            .get_u32(&format!("{p}.feed_forward_length"))
            .or_else(|| max_array_u32(&format!("{p}.feed_forward_length")))
            .unwrap_or((hidden_size * 4) as u32) as usize;
        let expert_intermediate_size = meta
            .get_u32(&format!("{p}.expert_feed_forward_length"))
            .or_else(|| max_array_u32(&format!("{p}.expert_feed_forward_length")))
            .unwrap_or(intermediate_size as u32) as usize;
        let n_heads = meta
            .get_u32(&format!("{p}.attention.head_count"))
            .or_else(|| max_array_u32(&format!("{p}.attention.head_count")))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.attention.head_count")))?
            as usize;
        let n_kv_heads = meta
            .get_u32(&format!("{p}.attention.head_count_kv"))
            .or_else(|| max_array_u32(&format!("{p}.attention.head_count_kv")))
            .unwrap_or(n_heads as u32) as usize;
        let head_dim = meta
            .get_u32(&format!("{p}.attention.key_length"))
            .map(|v| v as usize)
            .unwrap_or(hidden_size / n_heads);
        let max_context_len = meta.get_u32(&format!("{p}.context_length")).unwrap_or(8192) as usize;
        let rms_norm_eps = meta
            .get_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let rope_theta = meta
            .get_f32(&format!("{p}.rope.freq_base"))
            .unwrap_or(10000.0);

        let emb_info = gguf.tensor_info("token_embd.weight")?;
        let (vocab_size, _) = emb_info.matrix_shape()?;
        let tie_word_embeddings = !gguf.tensors.contains_key("output.weight");
        let has_qkv_bias = gguf.tensors.contains_key("blk.0.attn_q.bias");
        let has_qk_norm = gguf.tensors.contains_key("blk.0.attn_q_norm.weight")
            || gguf.tensors.contains_key("blk.1.attn_q_norm.weight");
        let n_experts_used = meta
            .get_u32(&format!("{p}.expert_used_count"))
            .unwrap_or(if n_experts > 0 { 2 } else { 0 }) as usize;

        let rope_dim = meta
            .get_u32(&format!("{p}.rope.dimension_count"))
            .map(|v| v as usize)
            .unwrap_or(head_dim);
        let rope_neox = arch.uses_neox_rope();

        let sw_pattern = meta
            .get_bool_array(&format!("{p}.attention.sliding_window_pattern"))
            .or_else(|| meta.get_bool_array(&format!("{p}.sliding_window_pattern")))
            .unwrap_or_default();
        let sliding_window = meta
            .get_u32(&format!("{p}.attention.sliding_window"))
            .or_else(|| meta.get_u32(&format!("{p}.sliding_window")))
            .unwrap_or(0) as usize;
        let final_logit_softcap = meta
            .get_f32(&format!("{p}.final_logit_softcapping"))
            .unwrap_or(0.0);
        let shared_intermediate_size = meta
            .get_u32(&format!("{p}.expert_shared_feed_forward_length"))
            .map(|v| v as usize)
            .unwrap_or(expert_intermediate_size);

        let mut frontier = FrontierConfig {
            rope_dim,
            rope_offset: 0,
            final_logit_softcap,
            logit_scale: meta.get_f32(&format!("{p}.logit_scale")).unwrap_or(1.0),
            post_norm_eps: 0.0,
            embd_rms_norm: false,
            attn_scale: meta.get_f32(&format!("{p}.attention.scale")),
            sliding_window,
            sliding_window_pattern: sw_pattern,
            n_layer_dense_lead: meta
                .get_u32(&format!("{p}.leading_dense_block_count"))
                .unwrap_or(0) as usize,
            shared_intermediate_size,
            expert_gating_sigmoid: matches!(
                arch,
                ModelArch::DeepSeekV41
                    | ModelArch::Inkling2
                    | ModelArch::Inkling2Loop
                    | ModelArch::MiniMaxM3
                    | ModelArch::Ernie55
            ) || meta
                .get_u32(&format!("{p}.expert_gating_func"))
                .unwrap_or(0)
                == 2,
            expert_weights_scale: meta
                .get_f32(&format!("{p}.expert_weights_scale"))
                .or_else(|| meta.get_f32(&format!("{p}.expert_gating_scale")))
                .unwrap_or(1.0),
            expert_weights_norm: meta
                .get_bool(&format!("{p}.expert_weights_norm"))
                .unwrap_or(true),
            has_shared_expert: gguf.tensors.contains_key("blk.0.ffn_up_shexp.weight")
                || gguf.tensors.contains_key(&format!(
                    "blk.{}.ffn_up_shexp.weight",
                    n_layers.saturating_sub(1)
                )),
            shared_expert_gated: gguf.tensors.contains_key("blk.0.ffn_gate_inp_shexp.weight")
                || gguf.tensors.contains_key(&format!(
                    "blk.{}.ffn_gate_inp_shexp.weight",
                    n_layers.saturating_sub(1)
                )),
            ffn_activation: match arch {
                ModelArch::Gemma4 => FfnActivation::GeGlu,
                ModelArch::MiniMaxM3 => FfnActivation::SwiGluOai,
                ModelArch::Inkling2 | ModelArch::Inkling2Loop | ModelArch::Ernie55 => {
                    FfnActivation::SiTu
                }
                ModelArch::NemoChonk => FfnActivation::ReluSqrClamped,
                _ => FfnActivation::SwiGlu,
            },
            swiglu_oai_alpha: 1.702,
            swiglu_oai_limit: 7.0,
            ..Default::default()
        };

        match arch {
            ModelArch::Qwen4 => {
                let hc_mult = meta
                    .get_u32(&format!("{p}.hyper_connection.count"))
                    .or_else(|| meta.get_u32(&format!("{p}.dsv4.hc_mult")))
                    .unwrap_or(4) as usize;
                let hc_low_rank = meta
                    .get_u32(&format!("{p}.hyper_connection.low_rank"))
                    .unwrap_or(256) as usize;
                let ssm_k_heads =
                    meta.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(2) as usize;
                let ssm_v_heads = meta
                    .get_u32(&format!("{p}.ssm.time_step_rank"))
                    .unwrap_or(4) as usize;
                let ssm_d_state = meta
                    .get_u32(&format!("{p}.ssm.state_size"))
                    .unwrap_or(head_dim as u32) as usize;
                let ple_layers = meta
                    .get_u32_array(&format!("{p}.ple.layers"))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                let recurrent_layers: Vec<bool> = meta
                    .get_bool_array(&format!("{p}.attention.recurrent_layers"))
                    .or_else(|| {
                        meta.get_u32_array(&format!("{p}.attention.recurrent_layers"))
                            .map(|arr| arr.into_iter().map(|v| v != 0).collect())
                    })
                    .unwrap_or_default();
                let compress_ratios: Vec<usize> = meta
                    .get_u32_array(&format!("{p}.attention.compress_ratios"))
                    .map(|arr| arr.into_iter().map(|v| v as usize).collect())
                    .unwrap_or_default();
                let qsa_ratio = compress_ratios
                    .iter()
                    .copied()
                    .find(|&v| v > 0)
                    .or_else(|| {
                        meta.get_u32(&format!("{p}.attention.indexer.kpool"))
                            .map(|v| v as usize)
                    })
                    .or_else(|| {
                        meta.get_u32(&format!("{p}.qsa.compress_ratio"))
                            .map(|v| v as usize)
                    })
                    .unwrap_or(4);
                let ple_ngram_size =
                    meta.get_u32(&format!("{p}.ple.ngram_size")).unwrap_or(2) as usize;
                let ple_heads_per_ngram = meta
                    .get_u32(&format!("{p}.ple.heads_per_ngram"))
                    .unwrap_or(2) as usize;
                let ple_n_heads = meta
                    .get_u32(&format!("{p}.ple.n_heads"))
                    .map(|v| v as usize)
                    .unwrap_or_else(|| ple_ngram_size.saturating_sub(1) * ple_heads_per_ngram);
                frontier.qwen4 = Qwen4Config {
                    hc_mult,
                    hc_low_rank,
                    full_attention_interval: meta
                        .get_u32(&format!("{p}.full_attention_interval"))
                        .unwrap_or(4) as usize,
                    recurrent_layers,
                    compress_ratios,
                    ssm_d_conv: meta.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize,
                    ssm_k_heads,
                    ssm_v_heads,
                    ssm_d_k: ssm_d_state,
                    ssm_d_v: ssm_d_state,
                    qsa_indexer_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(2) as usize,
                    qsa_indexer_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(32) as usize,
                    qsa_compress_ratio: qsa_ratio,
                    qsa_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(16) as usize,
                    ple_layers,
                    ple_ngram_size,
                    ple_n_heads,
                    ple_heads_per_ngram,
                    ple_multipliers: meta
                        .get_u64_array(&format!("{p}.ple.layer_multipliers"))
                        .unwrap_or_else(|| vec![13, 97, 193, 389]),
                    ple_vocab_sizes: meta
                        .get_u64_array(&format!("{p}.ple.head_vocab_sizes"))
                        .unwrap_or_default(),
                    ple_offsets: meta
                        .get_u64_array(&format!("{p}.ple.head_offsets"))
                        .unwrap_or_default(),
                    ple_eos_token: meta.get_u32(&format!("{p}.ple.eos_token_id")).unwrap_or(0),
                    ple_image_token: meta
                        .get_u32(&format!("{p}.ple.image_token_id"))
                        .unwrap_or(0),
                    ple_conv_kernel: meta.get_u32(&format!("{p}.ple.conv_kernel")).unwrap_or(2)
                        as usize,
                    has_mtp: qwen4_mtp_at_raw || qwen4_mtp_inside || qwen4_nextn_layers > 0,
                };
            }
            ModelArch::Gemma4 => {
                let kv_heads_arr = meta.get_u32_array(&format!("{p}.attention.head_count_kv"));
                let nkv_swa = kv_heads_arr
                    .as_ref()
                    .and_then(|arr| {
                        frontier
                            .sliding_window_pattern
                            .iter()
                            .zip(arr.iter())
                            .find_map(|(&is_swa, &v)| is_swa.then_some(v as usize))
                    })
                    .unwrap_or(n_kv_heads);
                let hd_swa = meta
                    .get_u32(&format!("{p}.attention.key_length_swa"))
                    .unwrap_or(head_dim as u32) as usize;
                let nkv_global = meta
                    .get_u32(&format!("{p}.attention.head_count_kv_global"))
                    .map(|v| v as usize)
                    .or_else(|| {
                        kv_heads_arr.as_ref().and_then(|arr| {
                            frontier
                                .sliding_window_pattern
                                .iter()
                                .zip(arr.iter())
                                .find_map(|(&is_swa, &v)| (!is_swa).then_some(v as usize))
                        })
                    })
                    .unwrap_or(nkv_swa);
                let rope_dim_swa = meta
                    .get_u32(&format!("{p}.rope.dimension_count_swa"))
                    .map(|v| v as usize)
                    .unwrap_or(hd_swa);
                let ple_dim = if let Some(v) = meta
                    .get_u32(&format!("{p}.embedding_length_per_layer_input"))
                    .or_else(|| meta.get_u32(&format!("{p}.embedding_length_per_layer")))
                {
                    v as usize
                } else if let Ok(info) = gguf
                    .tensor_info("per_layer_token_embd.weight")
                    .or_else(|_| gguf.tensor_info("per_layer_tok_embd.weight"))
                {
                    let (_, cols) = info.matrix_shape()?;
                    cols / n_layers
                } else {
                    0
                };
                frontier.attn_scale =
                    Some(meta.get_f32(&format!("{p}.attention.scale")).unwrap_or(1.0));
                let has_alternative_attn = meta
                    .get_bool(&format!("{p}.attention.alternative"))
                    .unwrap_or_else(|| !gguf.tensors.contains_key("blk.0.attn_v.weight"));
                frontier.gemma4 = Gemma4Config {
                    head_dim_swa: hd_swa,
                    head_dim_global: head_dim,
                    n_kv_heads_swa: nkv_swa,
                    n_kv_heads_global: nkv_global,
                    rope_theta_swa: meta
                        .get_f32(&format!("{p}.rope.freq_base_swa"))
                        .unwrap_or(10_000.0),
                    rope_dim_swa,
                    rope_dim_global: rope_dim,
                    n_kv_shared_layers: meta
                        .get_u32(&format!("{p}.attention.shared_kv_layers"))
                        .unwrap_or(0) as usize,
                    ple_dim,
                    embed_scale: (hidden_size as f32).sqrt(),
                    has_alternative_attn,
                    has_proportional_rope: gguf.tensors.contains_key("rope_freqs.weight"),
                };
            }
            ModelArch::DeepSeekV41 => {
                let hc_mult = meta.get_u32(&format!("{p}.dsv4.hc_mult")).unwrap_or(4) as usize;
                let kv_lora_rank = meta
                    .get_u32(&format!("{p}.attention.kv_lora_rank"))
                    .unwrap_or(head_dim as u32) as usize;
                let q_lora_rank = meta
                    .get_u32(&format!("{p}.attention.q_lora_rank"))
                    .unwrap_or(kv_lora_rank as u32) as usize;
                let o_groups = meta
                    .get_u32(&format!("{p}.attention.o_groups"))
                    .unwrap_or(2) as usize;
                let o_group_rank = meta
                    .get_u32(&format!("{p}.attention.o_group_rank"))
                    .unwrap_or((kv_lora_rank / o_groups.max(1)) as u32)
                    as usize;
                let n_nope = head_dim.saturating_sub(rope_dim);
                frontier.rope_offset = n_nope;
                let engram_layers = meta
                    .get_u32_array(&format!("{p}.ple.layers"))
                    .unwrap_or_default()
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                let token_map = meta
                    .get_i32_array(&format!("{p}.engram.token_map"))
                    .unwrap_or_default();
                frontier.deepseek41 = DeepSeekV41Config {
                    hc_mult,
                    hc_eps: meta.get_f32(&format!("{p}.dsv4.hc_eps")).unwrap_or(1e-6),
                    hc_sinkhorn_iters: meta
                        .get_u32(&format!("{p}.dsv4.hc_sinkhorn_iters"))
                        .unwrap_or(8) as usize,
                    q_lora_rank,
                    kv_lora_rank,
                    o_groups,
                    o_group_rank,
                    n_nope,
                    csa2_compress_ratios: meta
                        .get_u32_array(&format!("{p}.attention.indexer.kpool"))
                        .or_else(|| meta.get_u32_array(&format!("{p}.dsv4.compress_ratios")))
                        .unwrap_or_else(|| vec![2; n_layers])
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    csa2_indexer_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(2) as usize,
                    csa2_indexer_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(32) as usize,
                    csa2_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(4) as usize,
                    csa2_cand_block_size: meta
                        .get_u32(&format!("{p}.attention.indexer.candidate_block_size"))
                        .unwrap_or(0) as usize,
                    csa2_cand_topk_blocks: meta
                        .get_u32(&format!("{p}.attention.indexer.candidate_top_k_blocks"))
                        .unwrap_or(0) as usize,
                    csa2_kv_src: meta
                        .get_i32_array(&format!("{p}.attention.kv_source_layers"))
                        .unwrap_or_else(|| vec![-1; n_layers]),
                    csa2_comp_src: Vec::new(),
                    csa2_topk_src: meta
                        .get_i32_array(&format!("{p}.attention.indexer.source_layers"))
                        .unwrap_or_else(|| vec![-1; n_layers]),
                    csa2_cand_src: meta
                        .get_i32_array(&format!("{p}.attention.indexer.candidate_source_layer"))
                        .unwrap_or_else(|| vec![-1; n_layers]),
                    engram_layers,
                    engram_ngram_size: meta.get_u32(&format!("{p}.ple.ngram_size")).unwrap_or(2)
                        as usize,
                    engram_n_heads: meta.get_u32(&format!("{p}.ple.n_heads")).unwrap_or(2) as usize,
                    engram_heads_per_ngram: meta
                        .get_u32(&format!("{p}.ple.heads_per_ngram"))
                        .unwrap_or(2) as usize,
                    engram_multipliers: meta
                        .get_u64_array(&format!("{p}.ple.layer_multipliers"))
                        .unwrap_or_else(|| vec![13, 97, 193, 389]),
                    engram_vocab_sizes: meta
                        .get_u64_array(&format!("{p}.ple.head_vocab_sizes"))
                        .unwrap_or_default(),
                    engram_offsets: meta
                        .get_u64_array(&format!("{p}.ple.head_offsets"))
                        .unwrap_or_default(),
                    engram_eos_token: meta.get_u32(&format!("{p}.ple.eos_token_id")).unwrap_or(0),
                    engram_conv_kernel: meta.get_u32(&format!("{p}.ple.conv_kernel")).unwrap_or(2)
                        as usize,
                    engram_token_map: token_map,
                    scoring_func: "sigmoid".to_owned(),
                    compress_rope_theta: rope_theta,
                    ..Default::default()
                };
            }
            ModelArch::Inkling2 | ModelArch::Inkling2Loop => {
                let n_rel = meta
                    .get_u32(&format!("{p}.attention.relative_length"))
                    .or_else(|| meta.get_u32(&format!("{p}.d_rel")))
                    .map(|v| v as usize)
                    .or_else(|| {
                        gguf.tensor_info("blk.0.attn_rel.weight")
                            .ok()
                            .and_then(|i| i.matrix_shape().ok())
                            .map(|(r, _)| r / n_heads)
                    })
                    .unwrap_or(4);
                let rel_extent = meta
                    .get_u32(&format!("{p}.attention.relative_extent"))
                    .or_else(|| meta.get_u32(&format!("{p}.rel_extent")))
                    .unwrap_or(16) as usize;
                let loop_start = meta.get_u32(&format!("{p}.loop.start")).unwrap_or(0) as usize;
                let loop_end = meta.get_u32(&format!("{p}.loop.end")).unwrap_or(0) as usize;
                let loop_count = if matches!(arch, ModelArch::Inkling2Loop) {
                    meta.get_u32(&format!("{p}.loop.count"))
                        .or_else(|| meta.get_u32(&format!("{p}.num_loops")))
                        .unwrap_or(2) as usize
                } else {
                    1
                };
                frontier.inkling2 = Inkling2Config {
                    attn_res_block_size: meta
                        .get_u32(&format!("{p}.attn_res.block_size"))
                        .or_else(|| meta.get_u32(&format!("{p}.attention_residual.block_size")))
                        .unwrap_or(1) as usize,
                    n_rel,
                    rel_extent,
                    q_clip: meta
                        .get_f32(&format!("{p}.attention.qk_clip"))
                        .or_else(|| meta.get_f32(&format!("{p}.qk_clip_threshold")))
                        .unwrap_or(8.0),
                    k_clip: meta
                        .get_f32(&format!("{p}.attention.qk_clip"))
                        .or_else(|| meta.get_f32(&format!("{p}.qk_clip_threshold")))
                        .unwrap_or(8.0),
                    rel_clip: meta
                        .get_f32(&format!("{p}.attention.relative_clip"))
                        .or_else(|| meta.get_f32(&format!("{p}.rel_clip_threshold")))
                        .unwrap_or(4.0),
                    tau_alpha: meta
                        .get_f32(&format!("{p}.attention.log_scale_alpha"))
                        .or_else(|| meta.get_f32(&format!("{p}.log_scaling_alpha")))
                        .unwrap_or(0.1),
                    tau_floor: meta
                        .get_f32(&format!("{p}.attention.log_scale_floor"))
                        .or_else(|| meta.get_f32(&format!("{p}.log_scaling_n_floor")))
                        .unwrap_or(8.0),
                    shortconv_kernel: meta
                        .get_u32(&format!("{p}.shortconv.l_cache"))
                        .or_else(|| meta.get_u32(&format!("{p}.shortconv_kernel")))
                        .unwrap_or(3) as usize,
                    core_start: loop_start,
                    core_end: loop_end,
                    n_passes: loop_count.max(1),
                    situ_beta: meta
                        .get_f32(&format!("{p}.activation.situ_beta"))
                        .or_else(|| meta.get_f32(&format!("{p}.mlp_gate_softcap")))
                        .unwrap_or(2.0),
                    situ_linear_beta: meta
                        .get_f32(&format!("{p}.activation.situ_linear_beta"))
                        .or_else(|| meta.get_f32(&format!("{p}.mlp_up_softcap")))
                        .unwrap_or(2.0),
                    vocab_unpadded: meta
                        .get_u32(&format!("{p}.vocab_size_unpadded"))
                        .or_else(|| meta.get_u32(&format!("{p}.unpadded_vocab_size")))
                        .or_else(|| meta.get_u32(&format!("{p}.vocab_size")))
                        .map(|v| v as usize)
                        .unwrap_or(vocab_size),
                };
            }
            ModelArch::MiniMaxM3 => {
                let full_pat = meta
                    .get_bool_array(&format!("{p}.attention.indexer.types"))
                    .unwrap_or_else(|| vec![true; n_layers]);
                frontier.minimax_m3 = MiniMaxM3Config {
                    msa_indexer_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(1) as usize,
                    msa_indexer_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(16) as usize,
                    msa_block_size: meta
                        .get_u32(&format!("{p}.attention.indexer.block_size"))
                        .unwrap_or(4) as usize,
                    msa_local_blocks: meta
                        .get_u32(&format!("{p}.attention.indexer.local_blocks"))
                        .unwrap_or(1) as usize,
                    msa_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(2) as usize,
                    msa_full_pattern: full_pat,
                };
            }
            ModelArch::Hy4Flash => {
                let hc_mult = meta
                    .get_u32(&format!("{p}.hyper_connection.count"))
                    .unwrap_or(4) as usize;
                let hc_eps = meta
                    .get_f32(&format!("{p}.hyper_connection.epsilon"))
                    .unwrap_or(1e-6);
                let hc_magnitude = meta
                    .get_f32(&format!("{p}.hyper_connection.magnitude"))
                    .unwrap_or(2.0);
                let q_lora_rank = meta
                    .get_u32(&format!("{p}.attention.q_lora_rank"))
                    .unwrap_or(1024) as usize;
                let kv_lora_rank = meta
                    .get_u32(&format!("{p}.attention.kv_lora_rank"))
                    .unwrap_or(512) as usize;
                let key_length_mla = meta
                    .get_u32(&format!("{p}.attention.key_length_mla"))
                    .unwrap_or(256) as usize;
                let value_length_mla =
                    meta.get_u32(&format!("{p}.attention.value_length_mla"))
                        .unwrap_or(key_length_mla as u32) as usize;
                let rope_freq_base_swa = meta
                    .get_f32(&format!("{p}.rope.freq_base_swa"))
                    .unwrap_or(10000.0);
                frontier.rope_offset = kv_lora_rank;
                let raw_head_counts: Vec<usize> = meta
                    .get_u32_array(&format!("{p}.attention.head_count"))
                    .map(|v| v.into_iter().map(|x| x as usize).collect())
                    .unwrap_or_else(|| vec![n_heads; raw_block_count]);
                let nextn_head_count = if hy4_has_mtp {
                    raw_head_counts.get(n_layers).copied().unwrap_or(32)
                } else {
                    0
                };
                let nextn_is_swa = if hy4_has_mtp {
                    frontier
                        .sliding_window_pattern
                        .get(n_layers)
                        .copied()
                        .unwrap_or(false)
                } else {
                    false
                };
                frontier.sliding_window_pattern.truncate(n_layers);
                let mut head_counts = raw_head_counts;
                head_counts.truncate(n_layers);
                if head_counts.len() < n_layers {
                    head_counts.resize(n_layers, n_heads);
                }
                let mut indexer_types = if hy4_indexer_types_raw.is_empty() {
                    vec![false; n_layers]
                } else {
                    hy4_indexer_types_raw
                };
                indexer_types.truncate(n_layers);
                if indexer_types.len() < n_layers {
                    indexer_types.resize(n_layers, false);
                }
                let swiglu_clamp_exp = meta
                    .get_f32_array(&format!("{p}.swiglu_clamp_exp"))
                    .or_else(|| {
                        meta.get_f32(&format!("{p}.swiglu_clamp_exp"))
                            .map(|v| vec![v; raw_block_count])
                    })
                    .unwrap_or_else(|| vec![10.0; n_layers]);
                frontier.hy4 = Hy4FlashConfig {
                    hc_mult,
                    hc_eps,
                    hc_magnitude,
                    q_lora_rank,
                    kv_lora_rank,
                    key_length_mla,
                    value_length_mla,
                    rope_freq_base_swa,
                    head_counts,
                    nextn_head_count,
                    nextn_is_swa,
                    indexer_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .or_else(|| meta.get_u32(&format!("{p}.indexer.head_count")))
                        .unwrap_or(16) as usize,
                    indexer_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .or_else(|| meta.get_u32(&format!("{p}.indexer.key_length")))
                        .unwrap_or(128) as usize,
                    indexer_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .or_else(|| meta.get_u32(&format!("{p}.indexer.top_k")))
                        .unwrap_or(2048) as usize,
                    indexer_kpool: meta
                        .get_u32(&format!("{p}.attention.indexer.kpool"))
                        .or_else(|| meta.get_u32(&format!("{p}.indexer.kpool")))
                        .unwrap_or(4) as usize,
                    indexer_kpool_select_tail: meta
                        .get_bool(&format!("{p}.attention.indexer.kpool_select_tail"))
                        .or_else(|| meta.get_bool(&format!("{p}.indexer.kpool_select_tail")))
                        .or_else(|| {
                            meta.get_u32(&format!("{p}.attention.indexer.kpool_select_tail"))
                                .or_else(|| meta.get_u32(&format!("{p}.indexer.kpool_select_tail")))
                                .map(|v| v != 0)
                        })
                        .unwrap_or(true),
                    indexer_types,
                    expert_latent_length: meta
                        .get_u32(&format!("{p}.expert_latent_length"))
                        .unwrap_or(expert_intermediate_size as u32)
                        as usize,
                    swiglu_clamp_exp,
                    has_mtp: hy4_has_mtp,
                    engram_layers: meta
                        .get_u32_array(&format!("{p}.ple.layers"))
                        .unwrap_or_default()
                        .into_iter()
                        .map(|v| v as usize)
                        .collect(),
                    engram_ngram_size: meta.get_u32(&format!("{p}.ple.ngram_size")).unwrap_or(3)
                        as usize,
                    engram_heads_per_ngram: meta
                        .get_u32(&format!("{p}.ple.heads_per_ngram"))
                        .unwrap_or(8) as usize,
                    engram_ple_dim: meta
                        .get_u32(&format!("{p}.embedding_length_per_layer_input"))
                        .unwrap_or(96) as usize,
                    engram_pad_token: meta
                        .get_u32(&format!("{p}.engram.pad_token_id"))
                        .unwrap_or(0),
                    engram_multipliers: meta
                        .get_u64_array(&format!("{p}.ple.layer_multipliers"))
                        .unwrap_or_default(),
                    engram_offsets: meta
                        .get_u64_array(&format!("{p}.ple.head_offsets"))
                        .unwrap_or_default(),
                    engram_vocab_sizes: meta
                        .get_u64_array(&format!("{p}.ple.head_vocab_sizes"))
                        .unwrap_or_default(),
                    engram_token_map: meta
                        .get_i32_array(&format!("{p}.engram.token_map"))
                        .unwrap_or_default(),
                };
            }
            ModelArch::Ernie55 => {
                let mut compress_ratios: Vec<usize> = meta
                    .get_i32_array(&format!("{p}.attention.compress_ratios"))
                    .map(|v| v.into_iter().map(|x| x.max(0) as usize).collect())
                    .or_else(|| {
                        meta.get_u32_array(&format!("{p}.attention.compress_ratios"))
                            .map(|v| v.into_iter().map(|x| x as usize).collect())
                    })
                    .unwrap_or_else(|| vec![128; n_layers]);
                let raw_has_mtp = compress_ratios.len() > n_layers
                    || meta
                        .get_u32(&format!("{p}.nextn_predict_layers"))
                        .unwrap_or(0)
                        > 0;
                compress_ratios.truncate(n_layers);
                if compress_ratios.len() < n_layers {
                    compress_ratios.resize(n_layers, 128);
                }
                frontier.sliding_window_pattern = compress_ratios.iter().map(|&r| r != 0).collect();

                let hca_head_dim = meta
                    .get_u32(&format!("{p}.attention.key_length_swa"))
                    .map(|v| v as usize)
                    .unwrap_or(head_dim);
                let rope_scale = meta
                    .get_f32(&format!("{p}.rope.scaling.factor"))
                    .unwrap_or(16.0);
                let orig_ctx = meta
                    .get_u32(&format!("{p}.rope.scaling.original_context_length"))
                    .unwrap_or(65536) as usize;
                let mut multimax = [0.0f32; 8];
                if let Some(arr) = meta.get_f32_array(&format!("{p}.logit_multimax")) {
                    for (i, &val) in arr.iter().take(8).enumerate() {
                        multimax[i] = val;
                    }
                }
                frontier.ernie55 = Ernie55Config {
                    q_lora_rank: meta
                        .get_u32(&format!("{p}.attention.q_lora_rank"))
                        .unwrap_or(1024) as usize,
                    kv_lora_rank: meta
                        .get_u32(&format!("{p}.attention.kv_lora_rank"))
                        .unwrap_or(512) as usize,
                    mla_qk_head_dim: meta
                        .get_u32(&format!("{p}.attention.key_length_mla"))
                        .unwrap_or(256) as usize,
                    mla_v_head_dim: meta
                        .get_u32(&format!("{p}.attention.value_length_mla"))
                        .unwrap_or(256) as usize,
                    hca_head_dim,
                    o_groups: meta
                        .get_u32(&format!("{p}.attention.output_group_count"))
                        .unwrap_or(8) as usize,
                    o_lora_rank: meta
                        .get_u32(&format!("{p}.attention.output_lora_rank"))
                        .unwrap_or(1024) as usize,
                    compress_ratios,
                    compress_rope_theta: meta
                        .get_f32(&format!("{p}.attention.compress_rope_freq_base"))
                        .unwrap_or(160_000.0),
                    yarn_factor: rope_scale,
                    yarn_orig_ctx: orig_ctx,
                    yarn_beta_fast: meta
                        .get_f32(&format!("{p}.rope.scaling.yarn_beta_fast"))
                        .unwrap_or(32.0),
                    yarn_beta_slow: meta
                        .get_f32(&format!("{p}.rope.scaling.yarn_beta_slow"))
                        .unwrap_or(1.0),
                    hc_mult: meta
                        .get_u32(&format!("{p}.hyper_connection.count"))
                        .unwrap_or(4) as usize,
                    hc_sinkhorn_iters: meta
                        .get_u32(&format!("{p}.hyper_connection.sinkhorn_iterations"))
                        .unwrap_or(20) as usize,
                    hc_eps: meta
                        .get_f32(&format!("{p}.hyper_connection.epsilon"))
                        .unwrap_or(1e-6),
                    indexer_n_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(64) as usize,
                    indexer_head_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(128) as usize,
                    indexer_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(2048) as usize,
                    indexer_k_norm_eps: 1e-6,
                    expert_latent_size: meta
                        .get_u32(&format!("{p}.expert_latent_length"))
                        .unwrap_or(2048) as usize,
                    n_shared_experts: meta
                        .get_u32(&format!("{p}.expert_shared_count"))
                        .unwrap_or(1) as usize,
                    situ_beta: meta
                        .get_f32(&format!("{p}.activation.situ_beta"))
                        .unwrap_or(4.0),
                    situ_linear_beta: meta
                        .get_f32(&format!("{p}.activation.situ_linear_beta"))
                        .unwrap_or(25.0),
                    multimax,
                    has_mtp: raw_has_mtp
                        && gguf
                            .tensors
                            .contains_key(&format!("blk.{n_layers}.attn_norm.weight")),
                };
            }
            ModelArch::NemoChonk => {
                let mut is_gdp: Vec<bool> = meta
                    .get_u32_array(&format!("{p}.attention.head_count_kv"))
                    .map(|arr| arr.into_iter().map(|v| v == 0).collect())
                    .or_else(|| {
                        meta.get_i32_array(&format!("{p}.attention.head_count_kv"))
                            .map(|arr| arr.into_iter().map(|v| v == 0).collect())
                    })
                    .unwrap_or_else(|| vec![false; n_layers]);
                is_gdp.truncate(n_layers);
                if is_gdp.len() < n_layers {
                    is_gdp.resize(n_layers, false);
                }
                let mut layer_ffn_len: Vec<usize> = meta
                    .get_u32_array(&format!("{p}.feed_forward_length"))
                    .map(|arr| arr.into_iter().map(|v| v as usize).collect())
                    .or_else(|| {
                        meta.get_i32_array(&format!("{p}.feed_forward_length"))
                            .map(|arr| arr.into_iter().map(|v| v.max(0) as usize).collect())
                    })
                    .unwrap_or_else(|| vec![intermediate_size; n_layers]);
                layer_ffn_len.truncate(n_layers);
                if layer_ffn_len.len() < n_layers {
                    layer_ffn_len.resize(n_layers, 0);
                }
                let total_exp_slots = n_layers + usize::from(nemochonk_has_mtp);
                let mut layer_expert_ffn_len: Vec<usize> = meta
                    .get_u32_array(&format!("{p}.expert_feed_forward_length"))
                    .map(|arr| arr.into_iter().map(|v| v as usize).collect())
                    .or_else(|| {
                        meta.get_i32_array(&format!("{p}.expert_feed_forward_length"))
                            .map(|arr| arr.into_iter().map(|v| v.max(0) as usize).collect())
                    })
                    .unwrap_or_else(|| vec![expert_intermediate_size; total_exp_slots]);
                layer_expert_ffn_len.truncate(total_exp_slots);
                if layer_expert_ffn_len.len() < total_exp_slots {
                    layer_expert_ffn_len.resize(total_exp_slots, 0);
                }

                let ssm_conv_kernel =
                    meta.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
                let ssm_d_k = meta.get_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
                let ssm_n_heads =
                    meta.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(24) as usize;
                let ssm_inner_size =
                    meta.get_u32(&format!("{p}.ssm.inner_size"))
                        .unwrap_or((ssm_n_heads * 64) as u32) as usize;
                let ssm_time_step_rank =
                    meta.get_u32(&format!("{p}.ssm.time_step_rank"))
                        .unwrap_or(ssm_n_heads as u32) as usize;
                let ssm_d_v = (ssm_inner_size / ssm_time_step_rank.max(1)).max(1);

                let ssm_r_steps = is_gdp
                    .iter()
                    .enumerate()
                    .find_map(|(il, &g)| {
                        if !g {
                            return None;
                        }
                        gguf.tensors
                            .get(&format!("blk.{il}.ssm_conv1d.weight"))
                            .and_then(|ti| ti.matrix_shape().ok())
                            .map(|(conv_ch, _k)| {
                                let per_head = conv_ch / ssm_n_heads.max(1);
                                per_head.saturating_sub(ssm_d_k) / (ssm_d_k + ssm_d_v).max(1)
                            })
                            .filter(|&r| r > 0)
                    })
                    .unwrap_or(3);

                let router_bias_on_logits = meta
                    .get_str(&format!("{p}.router_bias_space"))
                    .is_some_and(|s| s.eq_ignore_ascii_case("logit"));

                frontier.nemochonk = NemoChonkConfig {
                    hc_mult: meta
                        .get_u32(&format!("{p}.hyper_connection.count"))
                        .unwrap_or(3) as usize,
                    is_gdp,
                    layer_ffn_len,
                    layer_expert_ffn_len,
                    ssm_conv_kernel,
                    ssm_d_k,
                    ssm_n_heads,
                    ssm_d_v,
                    ssm_r_steps,
                    ssm_decay_min: meta.get_f32(&format!("{p}.ssm.decay_min")).unwrap_or(0.0),
                    moe_latent_size: meta.get_u32(&format!("{p}.moe_latent_size")).unwrap_or(768)
                        as usize,
                    router_scale: frontier.expert_weights_scale,
                    router_norm: frontier.expert_weights_norm,
                    router_bias_on_logits,
                    relu_sqr_limit: 16.0,
                    indexer_n_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(4) as usize,
                    indexer_head_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(128) as usize,
                    indexer_top_k: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(2048) as usize,
                    layer_norm_eps: meta
                        .get_f32(&format!("{p}.attention.layer_norm_epsilon"))
                        .unwrap_or(1e-6),
                    mtp_layers: if nemochonk_has_mtp {
                        nemochonk_nextn_layers
                    } else {
                        0
                    },
                };
            }
            ModelArch::MuseGlimmer => {
                frontier.embd_rms_norm = true;
                frontier.post_norm_eps = 1e-8;
                if frontier.sliding_window == 0 {
                    frontier.sliding_window = 2048;
                }
                if frontier.sliding_window_pattern.is_empty() {
                    frontier.sliding_window_pattern = (0..n_layers).map(|l| l % 4 != 3).collect();
                }
            }
            _ => {}
        }

        Ok(Self {
            arch,
            n_layers,
            hidden_size,
            intermediate_size,
            expert_intermediate_size,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            max_context_len,
            rms_norm_eps,
            rope_theta,
            rope_neox,
            tie_word_embeddings,
            has_qkv_bias,
            has_qk_norm,
            n_experts,
            n_experts_used,
            frontier,
        })
    }

    pub fn from_hf_dir(dir: &std::path::Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let raw = std::fs::read(&cfg_path).map_err(|e| {
            ModelError::Unsupported(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let root: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|e| ModelError::Unsupported(format!("invalid {}: {e}", cfg_path.display())))?;
        let tc = root.get("text_config").unwrap_or(&root);
        let arch_name = tc
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .or_else(|| {
                root.get("architectures")
                    .and_then(|a| a.as_array())
                    .and_then(|a| a.first())
                    .and_then(|v| v.as_str())
            })
            .unwrap_or("");
        let model_type = tc
            .get("model_type")
            .and_then(|v| v.as_str())
            .or_else(|| root.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        let is_qwen4 = arch_name.to_ascii_lowercase().contains("qwen4")
            || model_type.to_ascii_lowercase().contains("qwen4");
        let is_inkling2 = arch_name.to_ascii_lowercase().contains("inkling2")
            || model_type.to_ascii_lowercase().contains("inkling2");
        let is_ernie55 = arch_name.to_ascii_lowercase().contains("ernie5_5")
            || model_type.to_ascii_lowercase().contains("ernie5_5");
        let is_deepseek41 = arch_name.to_ascii_lowercase().contains("deepseekv41")
            || model_type.to_ascii_lowercase().contains("deepseek_v41");
        let is_minimax = arch_name.to_ascii_lowercase().contains("minimaxm3")
            || tc.get("sparse_attention_config").is_some();
        if !is_minimax && !is_qwen4 && !is_inkling2 && !is_ernie55 && !is_deepseek41 {
            return Err(ModelError::Unsupported(format!(
                "HF config.json architecture '{arch_name}' (model_type '{model_type}') is not supported by from_hf_dir"
            )));
        }

        let u = |key: &str, default: usize| -> usize {
            tc.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let f = |key: &str, default: f32| -> f32 {
            tc.get(key)
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
                .unwrap_or(default)
        };
        let b = |key: &str, default: bool| -> bool {
            tc.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
        };

        if is_deepseek41 {
            let n_layers = u("num_hidden_layers", 40);
            let hd = u("head_dim", 512);
            let rope_dim = u("qk_rope_head_dim", 64);
            let kv_lora_rank = u("kv_lora_rank", hd);
            let q_lora_rank = u("q_lora_rank", 1280);
            let o_groups = u("o_groups", 8);
            let o_group_rank = u("o_lora_rank", 1024);
            let compress_ratios: Vec<usize> = tc
                .get("compress_ratios")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_u64().unwrap_or(0) as usize)
                        .collect()
                })
                .unwrap_or_else(|| vec![0; n_layers]);
            let kv_src_ids: Vec<usize> = tc
                .get("kv_source_layer_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as usize))
                        .collect()
                })
                .unwrap_or_default();
            let idx_src_ids: Vec<usize> = tc
                .get("index_source_layer_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as usize))
                        .collect()
                })
                .unwrap_or_default();
            let mut csa2_comp_src = vec![-1i32; n_layers];
            let mut cur_kv_src = -1i32;
            for (l, slot) in csa2_comp_src.iter_mut().enumerate() {
                if compress_ratios.get(l).copied().unwrap_or(0) > 0 {
                    if kv_src_ids.contains(&l) {
                        cur_kv_src = l as i32;
                    }
                    *slot = cur_kv_src;
                }
            }
            let mut csa2_topk_src = vec![-1i32; n_layers];
            let mut cur_idx_src = -1i32;
            for (l, slot) in csa2_topk_src.iter_mut().enumerate() {
                if compress_ratios.get(l).copied().unwrap_or(0) > 0 {
                    if idx_src_ids.contains(&l) {
                        cur_idx_src = l as i32;
                    }
                    *slot = cur_idx_src;
                }
            }
            let cand_src_id = tc
                .get("candidate_source_layer_id")
                .and_then(|v| v.as_i64())
                .unwrap_or(-1) as i32;
            let mut csa2_cand_src = vec![-1i32; n_layers];
            if cand_src_id >= 0 {
                for (l, slot) in csa2_cand_src
                    .iter_mut()
                    .enumerate()
                    .skip((cand_src_id as usize) + 1)
                {
                    if compress_ratios.get(l).copied().unwrap_or(0) > 0 {
                        *slot = cand_src_id;
                    }
                }
            }
            let engram_layers: Vec<usize> = tc
                .get("engram_layer_ids")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as usize))
                        .collect()
                })
                .unwrap_or_default();
            let engram_num_embeddings: Vec<usize> = tc
                .get("engram_num_embeddings")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|v| v as usize))
                        .collect()
                })
                .unwrap_or_default();
            let engram_ngram_size = u("engram_max_ngram_size", 4);
            let engram_heads_per_ngram = u("engram_n_heads", 8);
            let engram_n_heads =
                engram_ngram_size.saturating_sub(1).max(1) * engram_heads_per_ngram;
            let engram_vocab_base = u("engram_vocab_size", 0) as u64;
            let engram_pad = u("engram_pad_token_id", 2) as u32;
            let mut engram_token_map = Vec::new();
            let mut engram_layer_multipliers = Vec::new();
            let mut engram_layer_vocab_sizes = Vec::new();
            let mut engram_layer_offsets = Vec::new();
            let meta_path = dir.join("engram_meta.json");
            if meta_path.is_file()
                && let Ok(meta_raw) = std::fs::read(&meta_path)
                && let Ok(meta_val) = serde_json::from_slice::<serde_json::Value>(&meta_raw)
            {
                if let Some(arr) = meta_val.get("token_map").and_then(|v| v.as_array()) {
                    engram_token_map = arr
                        .iter()
                        .filter_map(|x| x.as_i64().map(|n| n as i32))
                        .collect();
                }
                let parse_u64_2d = |key: &str| -> Vec<Vec<u64>> {
                    meta_val
                        .get(key)
                        .and_then(|v| v.as_array())
                        .map(|rows| {
                            rows.iter()
                                .map(|r| {
                                    r.as_array()
                                        .map(|a| a.iter().filter_map(|x| x.as_u64()).collect())
                                        .unwrap_or_default()
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                };
                engram_layer_multipliers = parse_u64_2d("multipliers");
                engram_layer_vocab_sizes = parse_u64_2d("vocab_sizes");
                engram_layer_offsets = parse_u64_2d("offsets");
            }
            if !engram_layers.is_empty() && engram_layer_vocab_sizes.is_empty() {
                let n_ng = engram_ngram_size.saturating_sub(1).max(1);
                for (li, _) in engram_layers.iter().enumerate() {
                    let row_cap =
                        engram_num_embeddings.get(li).copied().unwrap_or(16).max(1) as u64;
                    let mults: Vec<u64> = (0..engram_ngram_size)
                        .map(|k| (((li + 1) * 10007 + k * 97 + 13) as u64) | 1)
                        .collect();
                    let per_v = (engram_vocab_base.max(1))
                        .min(row_cap / (n_ng * engram_heads_per_ngram).max(1) as u64)
                        .max(1);
                    let vsizes = vec![per_v; n_ng * engram_heads_per_ngram];
                    let mut offs = Vec::with_capacity(vsizes.len());
                    let mut acc = 0u64;
                    for &v in &vsizes {
                        offs.push(acc);
                        acc += v;
                    }
                    engram_layer_multipliers.push(mults);
                    engram_layer_vocab_sizes.push(vsizes);
                    engram_layer_offsets.push(offs);
                }
            }
            let swiglu_limit = f("swiglu_limit", 10.0);
            let scoring_func = tc
                .get("scoring_func")
                .and_then(|v| v.as_str())
                .unwrap_or("sqrtsoftplus")
                .to_owned();
            let moe_inter = u("moe_intermediate_size", 2304);
            let n_shared = u("n_shared_experts", 1);
            let rope_theta = f("rope_theta", 10_000.0);
            return Ok(Self {
                arch: ModelArch::DeepSeekV41,
                n_layers,
                hidden_size: u("hidden_size", 5120),
                intermediate_size: moe_inter,
                expert_intermediate_size: moe_inter,
                n_heads: u("num_attention_heads", 64),
                n_kv_heads: u("num_key_value_heads", 1),
                head_dim: hd,
                vocab_size: u("vocab_size", 129280),
                max_context_len: u("max_position_embeddings", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-20),
                rope_theta,
                rope_neox: false,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: false,
                has_qk_norm: false,
                n_experts: u("n_routed_experts", 384),
                n_experts_used: u("num_experts_per_tok", 6),
                frontier: FrontierConfig {
                    rope_dim,
                    rope_offset: hd.saturating_sub(rope_dim),
                    sliding_window: u("sliding_window", 128),
                    sliding_window_pattern: vec![true; n_layers],
                    n_layer_dense_lead: 0,
                    shared_intermediate_size: moe_inter * n_shared.max(1),
                    expert_gating_sigmoid: scoring_func == "sigmoid",
                    expert_weights_scale: f("routed_scaling_factor", 1.5),
                    expert_weights_norm: b("norm_topk_prob", true),
                    has_shared_expert: n_shared > 0,
                    shared_expert_gated: false,
                    ffn_activation: if swiglu_limit > 0.0 {
                        FfnActivation::SwiGluClamped
                    } else {
                        FfnActivation::SwiGlu
                    },
                    swiglu_clamp_limit: swiglu_limit,
                    deepseek41: DeepSeekV41Config {
                        hc_mult: u("hc_mult", 4),
                        hc_eps: f("hc_eps", 1e-6),
                        hc_sinkhorn_iters: u("hc_sinkhorn_iters", 20),
                        q_lora_rank,
                        kv_lora_rank,
                        o_groups,
                        o_group_rank,
                        n_nope: hd.saturating_sub(rope_dim),
                        scoring_func,
                        compress_rope_theta: f("compress_rope_theta", 160_000.0),
                        csa2_compress_ratios: compress_ratios,
                        csa2_indexer_heads: u("index_n_heads", 32),
                        csa2_indexer_dim: u("index_head_dim", 128),
                        csa2_top_k: u("index_topk", 512),
                        csa2_cand_block_size: u("candidate_block_size", 8),
                        csa2_cand_topk_blocks: u("candidate_topk_blocks", 2048),
                        csa2_kv_src: vec![-1; n_layers],
                        csa2_comp_src,
                        csa2_topk_src,
                        csa2_cand_src,
                        engram_multipliers: engram_layer_multipliers
                            .first()
                            .cloned()
                            .unwrap_or_default(),
                        engram_vocab_sizes: engram_layer_vocab_sizes
                            .first()
                            .cloned()
                            .unwrap_or_default(),
                        engram_offsets: engram_layer_offsets.first().cloned().unwrap_or_default(),
                        engram_layers,
                        engram_ngram_size,
                        engram_n_heads,
                        engram_heads_per_ngram,
                        engram_num_embeddings,
                        engram_layer_multipliers,
                        engram_layer_vocab_sizes,
                        engram_layer_offsets,
                        engram_eos_token: engram_pad,
                        engram_conv_kernel: 0,
                        engram_token_map,
                    },
                    ..Default::default()
                },
            });
        }

        if is_ernie55 {
            let n_layers = u("num_hidden_layers", 43);
            let hca_head_dim = u("head_dim", 512);
            let rope_dim = u("hybrid_mla_qk_rope_head_dim", u("qk_rope_head_dim", 64));
            let kv_lora_rank = u("kv_lora_rank", 512);
            let mla_qk_nope = u("hybrid_mla_qk_nope_head_dim", u("qk_nope_head_dim", 192));
            let mla_v = u("hybrid_mla_v_head_dim", u("v_head_dim", 256));
            let compress_ratios: Vec<usize> = tc
                .get("compress_ratios")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_i64().unwrap_or(128).max(0) as usize)
                        .collect()
                })
                .unwrap_or_else(|| vec![128; n_layers]);
            let sw_pattern = compress_ratios.iter().map(|&r| r != 0).collect();
            let rs = tc.get("rope_scaling");
            let rs_f = |k: &str, d: f32| -> f32 {
                rs.and_then(|o| o.get(k))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
                    .unwrap_or(d)
            };
            let rs_u = |k: &str, d: usize| -> usize {
                rs.and_then(|o| o.get(k))
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(d)
            };
            let moe_inter = u("moe_intermediate_size", 2048);
            let n_shared = u("n_shared_experts", 1);
            return Ok(Self {
                arch: ModelArch::Ernie55,
                n_layers,
                hidden_size: u("hidden_size", 4096),
                intermediate_size: u("intermediate_size", 14336),
                expert_intermediate_size: moe_inter,
                n_heads: u("num_attention_heads", 64),
                n_kv_heads: u("num_key_value_heads", 1),
                head_dim: kv_lora_rank + rope_dim,
                vocab_size: u("vocab_size", 201216),
                max_context_len: u("max_position_embeddings", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-6),
                rope_theta: f("rope_theta", 8_000_000.0),
                rope_neox: false,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: false,
                has_qk_norm: false,
                n_experts: u("n_routed_experts", 512),
                n_experts_used: u("num_experts_per_tok", 10),
                frontier: FrontierConfig {
                    rope_dim,
                    sliding_window: u("sliding_window", 128),
                    sliding_window_pattern: sw_pattern,
                    n_layer_dense_lead: u("first_k_dense_replace", 1),
                    shared_intermediate_size: moe_inter * n_shared.max(1),
                    expert_gating_sigmoid: true,
                    has_shared_expert: n_shared > 0,
                    ffn_activation: FfnActivation::SiTu,
                    ernie55: Ernie55Config {
                        q_lora_rank: u("q_lora_rank", 1024),
                        kv_lora_rank,
                        mla_qk_head_dim: mla_qk_nope + rope_dim,
                        mla_v_head_dim: mla_v,
                        hca_head_dim,
                        o_groups: u("o_groups", 8),
                        o_lora_rank: u("o_lora_rank", 1024),
                        compress_ratios,
                        compress_rope_theta: f("compress_rope_theta", 160_000.0),
                        yarn_factor: rs_f("factor", 16.0),
                        yarn_orig_ctx: rs_u("original_max_position_embeddings", 65536),
                        yarn_beta_fast: rs_f("beta_fast", 32.0),
                        yarn_beta_slow: rs_f("beta_slow", 1.0),
                        hc_mult: u("hc_mult", 4),
                        hc_sinkhorn_iters: u("hc_sinkhorn_iters", 20),
                        hc_eps: f("hc_eps", 1e-6),
                        indexer_n_heads: u("index_n_heads", 64),
                        indexer_head_dim: u("index_head_dim", 128),
                        indexer_top_k: u("index_topk", 2048),
                        indexer_k_norm_eps: 1e-6,
                        expert_latent_size: u("moe_latent_size", 2048),
                        n_shared_experts: n_shared,
                        situ_beta: 4.0,
                        situ_linear_beta: 25.0,
                        multimax: [0.0; 8],
                        has_mtp: false,
                    },
                    ..Default::default()
                },
            });
        }

        if is_inkling2 {
            let n_layers = u("num_hidden_layers", 48);
            let hd = u("head_dim", 128);
            let vocab_size = u("vocab_size", 201024);
            let mut sw_pattern = vec![false; n_layers];
            if let Some(local_ids) = tc.get("local_layer_ids").and_then(|v| v.as_array()) {
                for id in local_ids {
                    if let Some(idx) = id.as_u64().map(|x| x as usize)
                        && idx < n_layers
                    {
                        sw_pattern[idx] = true;
                    }
                }
            }
            let loop_cfg = tc.get("loop_config");
            let core_start = loop_cfg
                .and_then(|o| o.get("core_start"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let core_end = loop_cfg
                .and_then(|o| o.get("core_end"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize;
            let num_passes = loop_cfg
                .and_then(|o| o.get("num_passes"))
                .and_then(|v| v.as_u64())
                .unwrap_or(1) as usize;
            let is_loop = model_type.eq_ignore_ascii_case("inkling2_loop")
                || arch_name.to_ascii_lowercase().contains("inkling2loop")
                || (num_passes > 1 && core_end > core_start);
            let expert_inter = u("intermediate_size", 2304);
            let n_shared = u("n_shared_experts", 0);
            return Ok(Self {
                arch: if is_loop {
                    ModelArch::Inkling2Loop
                } else {
                    ModelArch::Inkling2
                },
                n_layers,
                hidden_size: u("hidden_size", 4608),
                intermediate_size: expert_inter,
                expert_intermediate_size: expert_inter,
                n_heads: u("num_attention_heads", 48),
                n_kv_heads: u("num_key_value_heads", 8),
                head_dim: hd,
                vocab_size,
                max_context_len: u("model_max_length", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-6),
                rope_theta: f("rope_theta", 10_000.0),
                rope_neox: false,
                tie_word_embeddings: false,
                has_qkv_bias: false,
                has_qk_norm: false,
                n_experts: u("n_routed_experts", 384),
                n_experts_used: u("num_experts_per_tok", 8),
                frontier: FrontierConfig {
                    rope_dim: hd,
                    final_logit_softcap: f("final_logit_softcapping", 30.0),
                    sliding_window: u("sliding_window_size", 1024),
                    sliding_window_pattern: sw_pattern,
                    shared_intermediate_size: if n_shared > 0 { expert_inter } else { 0 },
                    expert_gating_sigmoid: true,
                    expert_weights_scale: f("route_scale", 8.0),
                    expert_weights_norm: true,
                    has_shared_expert: n_shared > 0,
                    ffn_activation: FfnActivation::SiTu,
                    inkling2: Inkling2Config {
                        attn_res_block_size: u("n_layers_per_attn_res_block", 6),
                        n_rel: u("d_rel", 16),
                        rel_extent: u("rel_extent", 1024),
                        q_clip: f("qk_l2_clip_threshold", 22.627_417),
                        k_clip: f("qk_l2_clip_threshold", 22.627_417),
                        rel_clip: f("rel_l2_clip_threshold", 8.0),
                        tau_alpha: f("log_scaling_alpha", 0.1),
                        tau_floor: f("log_scaling_n_floor", 8192.0),
                        shortconv_kernel: u("sconv_kernel_size", 4),
                        core_start,
                        core_end,
                        n_passes: num_passes.max(1),
                        situ_beta: f("mlp_gate_softcap", 4.0),
                        situ_linear_beta: f("mlp_up_softcap", 25.0),
                        vocab_unpadded: u("unpadded_vocab_size", vocab_size),
                    },
                    ..Default::default()
                },
            });
        }

        if is_qwen4 {
            let n_layers = u("num_hidden_layers", 40);
            let hd = u("head_dim", 256);
            let rope_dim = tc
                .get("rotary_dim")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or_else(|| {
                    ((hd as f32) * f("partial_rotary_factor", 0.25)).round() as usize
                });
            let recurrent_layers: Vec<bool> = tc
                .get("layer_types")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .map(|x| x.as_str().unwrap_or("full_attention") != "full_attention")
                        .collect()
                })
                .unwrap_or_default();
            let ple_layers: Vec<usize> = tc
                .get("ple_layer_ids")
                .or_else(|| tc.get("ple_layers"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            let shared_inter = u(
                "shared_expert_intermediate_size",
                u("moe_intermediate_size", 512),
            );
            let ple_ngram_size = u("ple_ngram_size", 3);
            let ple_heads_per_ngram = u("ple_heads_per_ngram", 8);
            let ple_n_heads = u(
                "ple_n_heads",
                ple_ngram_size.saturating_sub(1) * ple_heads_per_ngram,
            );
            let has_mtp = b("mtp", false)
                || root.get("mtp").and_then(|v| v.as_bool()).unwrap_or(false)
                || u("num_nextn_predict_layers", 0) > 0;
            return Ok(Self {
                arch: ModelArch::Qwen4,
                n_layers,
                hidden_size: u("hidden_size", 2048),
                intermediate_size: u("intermediate_size", shared_inter),
                expert_intermediate_size: u("moe_intermediate_size", 512),
                n_heads: u("num_attention_heads", 16),
                n_kv_heads: u("num_key_value_heads", 2),
                head_dim: hd,
                vocab_size: u("vocab_size", 248320),
                max_context_len: u("max_position_embeddings", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-6),
                rope_theta: f("rope_theta", 10_000_000.0),
                rope_neox: true,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: b("attention_bias", false),
                has_qk_norm: true,
                n_experts: u("num_experts", 256),
                n_experts_used: u("num_experts_per_tok", 8),
                frontier: FrontierConfig {
                    rope_dim,
                    shared_intermediate_size: shared_inter,
                    has_shared_expert: shared_inter > 0,
                    shared_expert_gated: true,
                    ffn_activation: FfnActivation::SwiGlu,
                    qwen4: Qwen4Config {
                        hc_mult: u("hc_count", 4),
                        hc_low_rank: u("hc_lowrank", 256),
                        full_attention_interval: u("full_attention_interval", 4),
                        recurrent_layers,
                        ssm_d_conv: u("linear_conv_kernel_dim", 4),
                        ssm_k_heads: u("linear_num_key_heads", 16),
                        ssm_v_heads: u("linear_num_value_heads", 32),
                        ssm_d_k: u("linear_key_head_dim", 128),
                        ssm_d_v: u("linear_value_head_dim", 128),
                        qsa_indexer_heads: u("indexer_n_heads", 4),
                        qsa_indexer_dim: u("indexer_head_dim", 128),
                        qsa_compress_ratio: u("indexer_compress_ratio", 4),
                        qsa_top_k: u("indexer_topk", 16),
                        ple_layers,
                        ple_ngram_size,
                        ple_n_heads,
                        ple_heads_per_ngram,
                        ple_conv_kernel: u("ple_conv_kernel_size", 4),
                        has_mtp,
                        ..Default::default()
                    },
                    ..Default::default()
                },
            });
        }

        let n_layers = u("num_hidden_layers", 60);
        let moe_freq: Vec<usize> = tc
            .get("moe_layer_freq")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|x| x.as_u64().unwrap_or(1) as usize)
                    .collect()
            })
            .unwrap_or_default();
        let n_dense_lead = moe_freq.iter().take_while(|&&v| v == 0).count();
        let shared_inter = u("shared_intermediate_size", u("intermediate_size", 3072));
        let sac = tc.get("sparse_attention_config");
        let sac_u = |key: &str, default: usize| -> usize {
            sac.and_then(|o| o.get(key))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize)
                .unwrap_or(default)
        };
        let msa_full_pattern = sac
            .and_then(|o| o.get("sparse_attention_freq"))
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(|x| x.as_u64().unwrap_or(1) != 0).collect())
            .unwrap_or_else(|| vec![true; n_layers]);

        let rope_dim = tc
            .get("rotary_dim")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or_else(|| {
                let hd = u("head_dim", 128);
                let factor = f("partial_rotary_factor", 0.5);
                ((hd as f32) * factor).round() as usize
            });

        Ok(Self {
            arch: ModelArch::MiniMaxM3,
            n_layers,
            hidden_size: u("hidden_size", 6144),
            intermediate_size: u("dense_intermediate_size", 12288),
            expert_intermediate_size: u("intermediate_size", 3072),
            n_heads: u("num_attention_heads", 64),
            n_kv_heads: u("num_key_value_heads", 4),
            head_dim: u("head_dim", 128),
            vocab_size: u("vocab_size", 200064),
            max_context_len: u("max_position_embeddings", 1_048_576),
            rms_norm_eps: f("rms_norm_eps", 1e-6),
            rope_theta: f("rope_theta", 10_000_000.0),
            rope_neox: true,
            tie_word_embeddings: b("tie_word_embeddings", false),
            has_qkv_bias: false,
            has_qk_norm: b("use_qk_norm", true),
            n_experts: u("num_local_experts", 128),
            n_experts_used: u("num_experts_per_tok", 4),
            frontier: FrontierConfig {
                rope_dim,
                n_layer_dense_lead: n_dense_lead,
                shared_intermediate_size: shared_inter,
                expert_gating_sigmoid: tc
                    .get("scoring_func")
                    .and_then(|v| v.as_str())
                    .unwrap_or("sigmoid")
                    == "sigmoid",
                expert_weights_scale: f("routed_scaling_factor", 2.0),
                expert_weights_norm: true,
                has_shared_expert: u("n_shared_experts", 1) > 0,
                shared_expert_gated: false,
                ffn_activation: FfnActivation::SwiGluOai,
                swiglu_oai_alpha: f("swiglu_alpha", 1.702),
                swiglu_oai_limit: f("swiglu_limit", 7.0),
                minimax_m3: MiniMaxM3Config {
                    msa_indexer_heads: sac_u("sparse_num_index_heads", 4),
                    msa_indexer_dim: sac_u("sparse_index_dim", 128),
                    msa_block_size: sac_u("sparse_block_size", 128),
                    msa_local_blocks: sac_u("sparse_local_block", 1),
                    msa_top_k: sac_u("sparse_topk_blocks", 16),
                    msa_full_pattern,
                },
                ..Default::default()
            },
        })
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Build heterogeneous, shared, tied, recurrent, or looped KV cache configuration for `self`.
    pub fn kv_cache_config(
        &self,
        profile: &DeviceProfile,
        max_seq_len: usize,
        dtype: KvDType,
    ) -> dubu_kv::Result<KvCacheConfig> {
        self.kv_cache_config_dist(profile, max_seq_len, dtype, None)
    }

    /// Build distributed-aware KV cache configuration (per-rank `n_kv_heads` for TP, per-rank layers for PP).
    pub fn kv_cache_config_dist(
        &self,
        profile: &DeviceProfile,
        max_seq_len: usize,
        dtype: KvDType,
        dist: Option<&crate::dist::DistContext>,
    ) -> dubu_kv::Result<KvCacheConfig> {
        let mut specs = Vec::new();
        let tp_ws = dist.filter(|d| d.is_tp()).map_or(1, |d| d.world_size());
        let local_n_kv = (self.n_kv_heads / tp_ws).max(1);
        match self.arch {
            ModelArch::Qwen4 => {
                let q4 = &self.frontier.qwen4;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_recr = q4.is_recurrent_layer(il) || !owned_layer;
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
                if q4.has_mtp {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owns_last,
                        window_size: 0,
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Gemma4 => {
                let g4 = &self.frontier.gemma4;
                let swa_start_shared = self.n_layers.saturating_sub(g4.n_kv_shared_layers);
                let mut last_swa_src = None;
                let mut last_global_src = None;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let n_kv = if is_swa {
                        g4.n_kv_heads_swa
                    } else {
                        g4.n_kv_heads_global
                    };
                    let n_kv = if tp_ws > 1 { n_kv / tp_ws } else { n_kv };
                    let hd = if is_swa {
                        g4.head_dim_swa
                    } else {
                        g4.head_dim_global
                    };
                    let shared_source = if il >= swa_start_shared {
                        if is_swa {
                            last_swa_src
                        } else {
                            last_global_src
                        }
                    } else {
                        if is_swa {
                            last_swa_src = Some(il);
                        } else {
                            last_global_src = Some(il);
                        }
                        None
                    };
                    specs.push(LayerKvSpec {
                        n_kv_heads: n_kv,
                        head_dim: hd,
                        shared_source,
                        kv_tied_k_v: g4.has_alternative_attn,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::DeepSeekV41 => {
                let ds = &self.frontier.deepseek41;
                for il in 0..self.n_layers {
                    let src = ds.csa2_kv_src.get(il).copied().unwrap_or(-1);
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: if src >= 0 { Some(src as usize) } else { None },
                        kv_tied_k_v: true, // MLA latent K == V
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Hy4Flash => {
                let hy = &self.frontier.hy4;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let _has_indexer = hy.indexer_types.get(il).copied().unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
                if hy.has_mtp {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owns_last,
                        window_size: if hy.nextn_is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Inkling2Loop => {
                let ink = &self.frontier.inkling2;
                let total_visits = ink.total_visits(self.n_layers);
                for visit in 0..total_visits {
                    let phys = ink.physical_layer(self.n_layers, visit);
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(phys)
                        .copied()
                        .unwrap_or(false);
                    specs.push(LayerKvSpec {
                        n_kv_heads: local_n_kv,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::Ernie55 => {
                let e55 = &self.frontier.ernie55;
                let abs_dim = (e55.kv_lora_rank + self.frontier.rope_dim).max(e55.hca_head_dim);
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_hca = e55.compress_ratios.get(il).copied().unwrap_or(128) != 0;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: abs_dim,
                        shared_source: None,
                        kv_tied_k_v: true,
                        is_recurrent: !owned_layer,
                        window_size: if is_hca {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: 0,
                    });
                }
            }
            ModelArch::NemoChonk => {
                let nc = &self.frontier.nemochonk;
                for il in 0..self.n_layers {
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let is_gdp = nc.is_gdp.get(il).copied().unwrap_or(false);
                    let is_recr = is_gdp || !owned_layer;
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: is_recr,
                        window_size: 0,
                        indexer_k_dim: if is_recr { 0 } else { nc.indexer_head_dim },
                    });
                }
                for _ in 0..nc.mtp_layers {
                    let owns_last = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.rank() + 1 == d.world_size());
                    specs.push(LayerKvSpec {
                        n_kv_heads: 1,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owns_last,
                        window_size: 0,
                        indexer_k_dim: if owns_last { nc.indexer_head_dim } else { 0 },
                    });
                }
            }
            _ => {
                for il in 0..self.n_layers {
                    let is_swa = self
                        .frontier
                        .sliding_window_pattern
                        .get(il)
                        .copied()
                        .unwrap_or(false);
                    let owned_layer = dist
                        .filter(|d| d.is_pp())
                        .is_none_or(|d| d.layer_range.contains(&il));
                    let ik_dim = if owned_layer && self.arch == ModelArch::MiniMaxM3 {
                        self.frontier.minimax_m3.msa_indexer_dim
                    } else {
                        0
                    };
                    specs.push(LayerKvSpec {
                        n_kv_heads: local_n_kv,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: !owned_layer,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                        indexer_k_dim: ik_dim,
                    });
                }
            }
        }
        KvCacheConfig::heterogeneous(profile, specs, max_seq_len, dtype)
    }

    /// Truncate `n_layers` (for fast partial-model loading) while clamping per-architecture layer
    /// metadata so partial loaders and KV geometry stay valid. Returns the original layer count.
    pub fn truncate_layers(&mut self, max_layers: usize) -> usize {
        let original = self.n_layers;
        if max_layers == 0 || max_layers >= self.n_layers {
            return original;
        }
        self.n_layers = max_layers;
        self.frontier.n_layer_dense_lead = self.frontier.n_layer_dense_lead.min(max_layers);
        self.frontier.gemma4.n_kv_shared_layers = 0;
        self.frontier.qwen4.recurrent_layers.truncate(max_layers);
        self.frontier.qwen4.compress_ratios.truncate(max_layers);
        self.frontier.qwen4.ple_layers.retain(|&l| l < max_layers);
        self.frontier.qwen4.has_mtp = false;
        self.frontier.hy4.head_counts.truncate(max_layers);
        self.frontier.hy4.indexer_types.truncate(max_layers);
        self.frontier.hy4.engram_layers.retain(|&l| l < max_layers);
        self.frontier.hy4.has_mtp = false;
        self.frontier.ernie55.compress_ratios.truncate(max_layers);
        self.frontier.ernie55.has_mtp = false;
        self.frontier.nemochonk.is_gdp.truncate(max_layers);
        self.frontier.nemochonk.layer_ffn_len.truncate(max_layers);
        self.frontier
            .nemochonk
            .layer_expert_ffn_len
            .truncate(max_layers);
        self.frontier.nemochonk.mtp_layers = 0;
        self.frontier.sliding_window_pattern.truncate(max_layers);
        original
    }

    /// Estimate per-component memory footprint for automatic heterogeneous pipeline stage sizing.
    pub fn estimate_memory_for_pp(&self, kv_context_len: usize) -> dubu_dist::ModelMemoryEstimate {
        let h = self.hidden_size.max(1) as u64;
        let vocab = self.vocab_size.max(1) as u64;
        // Assume ~0.75 B/param avg across quantized GPU weights (Q4_K / Q8_0 mixed).
        let embed_bytes = (vocab.saturating_mul(h) * 3) / 4;
        // With PP, both rank 0 (embedding) and last rank (lm_head, even when tied) hold vocab weights.
        let lm_head_bytes = embed_bytes;
        let attn_params = h.saturating_mul(self.q_dim().max(self.hidden_size) as u64)
            + 2 * h.saturating_mul(self.kv_dim().max(1) as u64)
            + (self.q_dim().max(self.hidden_size) as u64).saturating_mul(h);
        let ffn_params = if self.n_experts > 0 {
            let exp_inter = if self.expert_intermediate_size > 0 {
                self.expert_intermediate_size
            } else {
                self.intermediate_size
            }
            .max(1) as u64;
            let n_exp = self.n_experts as u64;
            let dense_inter = if self.frontier.has_shared_expert {
                self.frontier.shared_intermediate_size as u64
            } else {
                0
            };
            n_exp.saturating_mul(3 * h * exp_inter) + 3 * h * dense_inter
        } else {
            let inter = self.intermediate_size.max(1) as u64;
            3 * h * inter
        };
        let per_layer_weight_bytes = (((attn_params + ffn_params) * 3) / 4).max(1024 * 1024);
        let kv_per_tok = 2u64
            .saturating_mul(self.n_kv_heads.max(1) as u64)
            .saturating_mul(self.head_dim.max(1) as u64);
        let avg_kv_len = if !self.frontier.sliding_window_pattern.is_empty()
            && self.frontier.sliding_window > 0
        {
            let win = kv_context_len.min(self.frontier.sliding_window) as u64;
            let n_pat = self.frontier.sliding_window_pattern.len().max(1) as u64;
            let sum_len: u64 = self
                .frontier
                .sliding_window_pattern
                .iter()
                .map(|&is_swa| if is_swa { win } else { kv_context_len as u64 })
                .sum();
            sum_len.div_ceil(n_pat)
        } else {
            kv_context_len as u64
        };
        let kv_bytes_per_layer = kv_per_tok.saturating_mul(avg_kv_len);
        let locked_tail_layers = if self.arch == ModelArch::Gemma4 {
            self.frontier.gemma4.n_kv_shared_layers
        } else {
            0
        };
        dubu_dist::ModelMemoryEstimate {
            n_layers: self.n_layers,
            embed_bytes,
            lm_head_bytes,
            per_layer_weight_bytes,
            kv_bytes_per_layer,
            locked_tail_layers,
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_memory_for_pp_uses_expert_intermediate_for_moe() {
        let mut cfg = ModelConfig {
            arch: ModelArch::Qwen4,
            n_layers: 40,
            hidden_size: 2048,
            intermediate_size: 6144,
            expert_intermediate_size: 512,
            n_heads: 16,
            n_kv_heads: 2,
            head_dim: 256,
            vocab_size: 248_320,
            max_context_len: 16384,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_neox: true,
            n_experts: 256,
            n_experts_used: 8,
            tie_word_embeddings: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            frontier: FrontierConfig::default(),
        };
        cfg.frontier.shared_intermediate_size = 512;
        let est = cfg.estimate_memory_for_pp(16384);
        let total_gib = (est.embed_bytes as f64
            + est.lm_head_bytes as f64
            + (est.n_layers as f64)
                * ((est.per_layer_weight_bytes + est.kv_bytes_per_layer) as f64))
            / (1024.0 * 1024.0 * 1024.0);
        assert!(
            total_gib < 60.0,
            "Qwen4-35B PP estimate should be <60 GiB, got {total_gib:.2} GiB"
        );
    }

    #[test]
    fn nemochonk_i32_per_layer_metadata_arrays_parse_cleanly() {
        use dubu_gguf::{GgmlType, GgufFile, GgufWriter};

        let mut gw = GgufWriter::new();
        gw.add_str("general.architecture", "nemochonk");
        gw.add_u32("nemochonk.block_count", 4);
        gw.add_u32("nemochonk.embedding_length", 3072);
        gw.add_i32_array("nemochonk.feed_forward_length", &[12288, 12288, 0, 0]);
        gw.add_i32_array("nemochonk.expert_feed_forward_length", &[0, 0, 0, 4096]);
        gw.add_i32_array("nemochonk.attention.head_count", &[16, 16, 16, 16]);
        gw.add_i32_array("nemochonk.attention.head_count_kv", &[0, 0, 0, 1]);
        gw.add_u32("nemochonk.attention.key_length", 256);
        gw.add_u32("nemochonk.expert_count", 512);
        gw.add_u32("nemochonk.expert_used_count", 16);
        gw.add_u32("nemochonk.moe_latent_size", 768);

        let emb_bytes = vec![0u8; 32 * 4 * 4];
        gw.add_tensor("token_embd.weight", vec![4, 32], GgmlType::F32, &emb_bytes);
        let path =
            std::env::temp_dir().join(format!("nemochonk_i32_meta_{}.gguf", std::process::id()));
        gw.write_to(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = ModelConfig::from_gguf(&gguf).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(cfg.intermediate_size, 12288);
        assert_eq!(cfg.expert_intermediate_size, 4096);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 1);
    }
}
