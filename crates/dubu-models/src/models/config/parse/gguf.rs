use super::super::*;

use dubu_core::gguf::GgufFile;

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
            ModelArch::Ling3 => {
                let mut layer_is_csa: Vec<bool> = meta
                    .get_bool_array(&format!("{p}.attention.is_csa"))
                    .unwrap_or_else(|| (0..n_layers).map(|l| (l + 1) % 8 == 0).collect());
                layer_is_csa.truncate(n_layers);
                if layer_is_csa.len() < n_layers {
                    layer_is_csa.resize(n_layers, false);
                }
                let expert_swiglu_limits: Vec<f32> = meta
                    .get_f32_array(&format!("{p}.expert_swiglu_limits"))
                    .unwrap_or_else(|| vec![0.0; n_layers]);
                let shared_swiglu_limits: Vec<f32> = meta
                    .get_f32_array(&format!("{p}.shared_swiglu_limits"))
                    .unwrap_or_else(|| vec![0.0; n_layers]);
                frontier.expert_gating_sigmoid = true;
                frontier.ling3 = Ling3Config {
                    layer_is_csa,
                    kda_conv_kernel: meta.get_u32(&format!("{p}.kda.conv_kernel")).unwrap_or(4)
                        as usize,
                    kda_head_dim: meta
                        .get_u32(&format!("{p}.kda.head_dim"))
                        .unwrap_or(head_dim as u32) as usize,
                    kda_num_heads: meta
                        .get_u32(&format!("{p}.kda.num_heads"))
                        .unwrap_or(n_heads as u32) as usize,
                    kda_safe_gate: meta.get_bool(&format!("{p}.kda.safe_gate")).unwrap_or(true),
                    kda_lower_bound: meta
                        .get_f32(&format!("{p}.kda.lower_bound"))
                        .unwrap_or(-5.0),
                    no_kda_lora: meta.get_bool(&format!("{p}.kda.no_lora")).unwrap_or(true),
                    q_lora_rank: meta
                        .get_u32(&format!("{p}.attention.q_lora_rank"))
                        .unwrap_or(1536) as usize,
                    kv_lora_rank: meta
                        .get_u32(&format!("{p}.attention.kv_lora_rank"))
                        .unwrap_or(512) as usize,
                    qk_nope_head_dim: meta
                        .get_u32(&format!("{p}.attention.qk_nope_head_dim"))
                        .unwrap_or(128) as usize,
                    qk_rope_head_dim: meta
                        .get_u32(&format!("{p}.attention.qk_rope_head_dim"))
                        .unwrap_or(rope_dim as u32) as usize,
                    v_head_dim: meta
                        .get_u32(&format!("{p}.attention.v_head_dim"))
                        .unwrap_or(128) as usize,
                    gated_attn_head_wise: meta
                        .get_bool(&format!("{p}.attention.gated_head_wise"))
                        .unwrap_or(true),
                    index_n_heads: meta
                        .get_u32(&format!("{p}.attention.indexer.head_count"))
                        .unwrap_or(32) as usize,
                    index_head_dim: meta
                        .get_u32(&format!("{p}.attention.indexer.key_length"))
                        .unwrap_or(128) as usize,
                    index_topk: meta
                        .get_u32(&format!("{p}.attention.indexer.top_k"))
                        .unwrap_or(2048) as usize,
                    index_compress_ratio: meta
                        .get_u32(&format!("{p}.attention.indexer.kpool"))
                        .unwrap_or(4) as usize,
                    index_weighted_pooling: meta
                        .get_bool(&format!("{p}.attention.indexer.weighted_pooling"))
                        .unwrap_or(true),
                    index_k_norm_eps: meta
                        .get_f32(&format!("{p}.attention.indexer.k_norm_eps"))
                        .unwrap_or(1e-6),
                    indexer_rope_interleave: meta
                        .get_bool(&format!("{p}.attention.indexer.rope_interleave"))
                        .unwrap_or(true),
                    n_group: meta.get_u32(&format!("{p}.moe.n_group")).unwrap_or(8) as usize,
                    topk_group: meta.get_u32(&format!("{p}.moe.topk_group")).unwrap_or(4) as usize,
                    routed_scaling_factor: frontier.expert_weights_scale,
                    norm_topk_prob: frontier.expert_weights_norm,
                    expert_swiglu_limits,
                    shared_swiglu_limits,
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
}
