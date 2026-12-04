use serde::{Deserialize, Serialize};
use thiserror::Error;
use uma_core::DeviceProfile;
use uma_gguf::GgufFile;
use uma_kv::{KvCacheConfig, KvDType, LayerKvSpec};

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] uma_gguf::GgufError),
    #[error("core error: {0}")]
    Core(#[from] uma_core::CoreError),
    #[error("kernel error: {0}")]
    Kernel(#[from] uma_kernels::KernelError),
    #[error("KV error: {0}")]
    Kv(#[from] uma_kv::KvError),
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
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Qwen4Config {
    pub hc_mult: usize,
    pub full_attention_interval: usize,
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
    pub ple_conv_kernel: usize,
    pub has_mtp: bool,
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
pub struct DeepSeekV41Config {
    pub hc_mult: usize,
    pub hc_eps: f32,
    pub hc_sinkhorn_iters: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub o_groups: usize,
    pub o_group_rank: usize,
    pub n_nope: usize,
    pub csa2_compress_ratios: Vec<usize>,
    pub csa2_indexer_heads: usize,
    pub csa2_indexer_dim: usize,
    pub csa2_top_k: usize,
    pub csa2_cand_block_size: usize,
    pub csa2_cand_topk_blocks: usize,
    pub csa2_kv_src: Vec<i32>,
    pub csa2_topk_src: Vec<i32>,
    pub csa2_cand_src: Vec<i32>,
    pub engram_layers: Vec<usize>,
    pub engram_ngram_size: usize,
    pub engram_n_heads: usize,
    pub engram_heads_per_ngram: usize,
    pub engram_multipliers: Vec<u64>,
    pub engram_vocab_sizes: Vec<u64>,
    pub engram_offsets: Vec<u64>,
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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MiniMaxM3Config {
    pub msa_indexer_dim: usize,
    pub msa_block_size: usize,
    pub msa_local_blocks: usize,
    pub msa_top_k: usize,
    pub msa_full_pattern: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FrontierConfig {
    pub rope_dim: usize,
    pub rope_offset: usize,
    pub final_logit_softcap: f32,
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
    pub qwen4: Qwen4Config,
    pub gemma4: Gemma4Config,
    pub deepseek41: DeepSeekV41Config,
    pub inkling2: Inkling2Config,
    pub minimax_m3: MiniMaxM3Config,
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

        let n_layers = meta
            .get_u32(&format!("{p}.block_count"))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.block_count")))?
            as usize;
        let hidden_size = meta
            .get_u32(&format!("{p}.embedding_length"))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.embedding_length")))?
            as usize;
        let intermediate_size = meta
            .get_u32(&format!("{p}.feed_forward_length"))
            .or_else(|| {
                meta.get_u32_array(&format!("{p}.feed_forward_length"))
                    .and_then(|v| v.into_iter().max())
            })
            .unwrap_or((hidden_size * 4) as u32) as usize;
        let expert_intermediate_size = meta
            .get_u32(&format!("{p}.expert_feed_forward_length"))
            .or_else(|| {
                meta.get_u32_array(&format!("{p}.expert_feed_forward_length"))
                    .and_then(|v| v.into_iter().max())
            })
            .unwrap_or(intermediate_size as u32) as usize;
        let n_heads = meta
            .get_u32(&format!("{p}.attention.head_count"))
            .ok_or_else(|| ModelError::Unsupported(format!("missing {p}.attention.head_count")))?
            as usize;
        let n_kv_heads = meta
            .get_u32(&format!("{p}.attention.head_count_kv"))
            .or_else(|| {
                meta.get_u32_array(&format!("{p}.attention.head_count_kv"))
                    .and_then(|v| v.into_iter().max())
            })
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
            ) || meta
                .get_u32(&format!("{p}.expert_gating_func"))
                .unwrap_or(0)
                == 2,
            expert_weights_scale: meta
                .get_f32(&format!("{p}.expert_weights_scale"))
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
                ModelArch::Inkling2 | ModelArch::Inkling2Loop => FfnActivation::SiTu,
                _ => FfnActivation::SwiGlu,
            },
            swiglu_oai_alpha: 1.702,
            swiglu_oai_limit: 7.0,
            ..Default::default()
        };

        match arch {
            ModelArch::Qwen4 => {
                let hc_mult = meta.get_u32(&format!("{p}.dsv4.hc_mult")).unwrap_or(4) as usize;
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
                let qsa_ratio = meta
                    .get_u32(&format!("{p}.attention.indexer.kpool"))
                    .or_else(|| meta.get_u32(&format!("{p}.qsa.compress_ratio")))
                    .unwrap_or(4) as usize;
                frontier.qwen4 = Qwen4Config {
                    hc_mult,
                    full_attention_interval: meta
                        .get_u32(&format!("{p}.full_attention_interval"))
                        .unwrap_or(4) as usize,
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
                    ple_ngram_size: meta.get_u32(&format!("{p}.ple.ngram_size")).unwrap_or(2)
                        as usize,
                    ple_n_heads: meta.get_u32(&format!("{p}.ple.n_heads")).unwrap_or(2) as usize,
                    ple_heads_per_ngram: meta
                        .get_u32(&format!("{p}.ple.heads_per_ngram"))
                        .unwrap_or(2) as usize,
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
                    ple_conv_kernel: meta.get_u32(&format!("{p}.ple.conv_kernel")).unwrap_or(2)
                        as usize,
                    has_mtp: meta
                        .get_u32(&format!("{p}.nextn_predict_layers"))
                        .unwrap_or(0)
                        > 0
                        || gguf
                            .tensors
                            .contains_key(&format!("blk.{n_layers}.nextn.eh_proj.weight")),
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
                };
            }
            ModelArch::Inkling2 | ModelArch::Inkling2Loop => {
                let n_rel = gguf
                    .tensor_info("blk.0.attn_rel.weight")
                    .ok()
                    .and_then(|i| i.matrix_shape().ok())
                    .map(|(r, _)| r / n_heads)
                    .unwrap_or(4);
                let rel_extent = meta
                    .get_u32(&format!("{p}.attention.relative_extent"))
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
                        .get_u32(&format!("{p}.attention_residual.block_size"))
                        .unwrap_or(1) as usize,
                    n_rel,
                    rel_extent,
                    q_clip: meta
                        .get_f32(&format!("{p}.attention.qk_clip"))
                        .unwrap_or(8.0),
                    k_clip: meta
                        .get_f32(&format!("{p}.attention.qk_clip"))
                        .unwrap_or(8.0),
                    rel_clip: meta
                        .get_f32(&format!("{p}.attention.relative_clip"))
                        .unwrap_or(4.0),
                    tau_alpha: meta
                        .get_f32(&format!("{p}.attention.log_scale_alpha"))
                        .unwrap_or(0.1),
                    tau_floor: meta
                        .get_f32(&format!("{p}.attention.log_scale_floor"))
                        .unwrap_or(8.0),
                    shortconv_kernel: meta.get_u32(&format!("{p}.shortconv.l_cache")).unwrap_or(3)
                        as usize,
                    core_start: loop_start,
                    core_end: loop_end,
                    n_passes: loop_count.max(1),
                    situ_beta: meta
                        .get_f32(&format!("{p}.activation.situ_beta"))
                        .unwrap_or(2.0),
                    situ_linear_beta: meta
                        .get_f32(&format!("{p}.activation.situ_linear_beta"))
                        .unwrap_or(2.0),
                    vocab_unpadded: meta
                        .get_u32(&format!("{p}.vocab_size"))
                        .map(|v| v as usize)
                        .unwrap_or(vocab_size),
                };
            }
            ModelArch::MiniMaxM3 => {
                let full_pat = meta
                    .get_bool_array(&format!("{p}.attention.indexer.types"))
                    .unwrap_or_else(|| vec![true; n_layers]);
                frontier.minimax_m3 = MiniMaxM3Config {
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
    ) -> uma_kv::Result<KvCacheConfig> {
        let mut specs = Vec::new();
        match self.arch {
            ModelArch::Qwen4 => {
                let interval = self.frontier.qwen4.full_attention_interval.max(1);
                for il in 0..self.n_layers {
                    let is_recr = (il + 1) % interval != 0;
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: is_recr,
                        window_size: 0,
                    });
                }
                if self.frontier.qwen4.has_mtp {
                    specs.push(LayerKvSpec::standard(self.n_kv_heads, self.head_dim));
                }
            }
            ModelArch::Gemma4 => {
                let g4 = &self.frontier.gemma4;
                let swa_start_shared = self.n_layers.saturating_sub(g4.n_kv_shared_layers);
                let mut last_swa_src = None;
                let mut last_global_src = None;
                for il in 0..self.n_layers {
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
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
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
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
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
                    specs.push(LayerKvSpec {
                        n_kv_heads: self.n_kv_heads,
                        head_dim: self.head_dim,
                        shared_source: None,
                        kv_tied_k_v: false,
                        is_recurrent: false,
                        window_size: if is_swa {
                            self.frontier.sliding_window
                        } else {
                            0
                        },
                    });
                }
            }
        }
        KvCacheConfig::heterogeneous(profile, specs, max_seq_len, dtype)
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
