use super::super::*;
use std::io::{Read, Seek, SeekFrom};

/// Pure-Rust NumPy `SeedSequence` + `PCG64` (XSL-RR) + Lemire bounded draw matching
/// `HYV4FlashEngramLayer.draw_hash_multipliers`.
pub fn numpy_pcg64_engram_multipliers(
    seed: u64,
    one_based_layer_id: usize,
    compressed_vocab_size: u64,
    ngram_size: usize,
) -> Vec<u64> {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    const XSHIFT: u32 = 16;
    const PCG64_MULT: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;

    let entropy = seed.wrapping_add(10_007u64.wrapping_mul(one_based_layer_id as u64));
    let mut words = Vec::with_capacity(2);
    if entropy == 0 {
        words.push(0u32);
    } else {
        let mut x = entropy;
        while x > 0 {
            words.push(x as u32);
            x >>= 32;
        }
    }

    let mut hash_const = INIT_A;
    let mut hashmix = |mut v: u32| -> u32 {
        v ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash_const);
        v ^= v >> XSHIFT;
        v
    };
    let mix = |x: u32, y: u32| -> u32 {
        let mut res = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        res ^= res >> XSHIFT;
        res
    };

    let mut pool = [0u32; 4];
    for (i, slot) in pool.iter_mut().enumerate() {
        let w = words.get(i).copied().unwrap_or(0);
        *slot = hashmix(w);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                let h = hashmix(pool[i_src]);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }
    for &w in words.iter().skip(4) {
        for slot in &mut pool {
            let h = hashmix(w);
            *slot = mix(*slot, h);
        }
    }

    let mut hash_b = INIT_B;
    let mut out32 = [0u32; 8];
    for (i, slot) in out32.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hash_b;
        hash_b = hash_b.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash_b);
        v ^= v >> XSHIFT;
        *slot = v;
    }
    let w64 = [
        (out32[0] as u64) | ((out32[1] as u64) << 32),
        (out32[2] as u64) | ((out32[3] as u64) << 32),
        (out32[4] as u64) | ((out32[5] as u64) << 32),
        (out32[6] as u64) | ((out32[7] as u64) << 32),
    ];

    let init_state = ((w64[0] as u128) << 64) | (w64[1] as u128);
    let init_inc = ((w64[2] as u128) << 64) | (w64[3] as u128);
    let inc = (init_inc << 1) | 1;
    let mut state: u128 = 0;
    let step = |st: &mut u128| {
        *st = st.wrapping_mul(PCG64_MULT).wrapping_add(inc);
    };
    step(&mut state);
    state = state.wrapping_add(init_state);
    step(&mut state);

    let mut next_u64 = || -> u64 {
        step(&mut state);
        let x = ((state >> 64) ^ state) as u64;
        let rot = ((state >> 122) as u32) & 63;
        x.rotate_right(rot)
    };

    let half_bound = ((i64::MAX as u64) / compressed_vocab_size.max(1) / 2).max(1);
    let rng = half_bound - 1;
    let rng_p1 = rng.wrapping_add(1);
    let mut mults = Vec::with_capacity(ngram_size);
    for _ in 0..ngram_size {
        let drawn = if rng_p1 == 0 {
            next_u64()
        } else {
            let mut m = (next_u64() as u128) * (rng_p1 as u128);
            let mut leftover = m as u64;
            if leftover < rng_p1 {
                let threshold = rng_p1.wrapping_neg() % rng_p1;
                while leftover < threshold {
                    m = (next_u64() as u128) * (rng_p1 as u128);
                    leftover = m as u64;
                }
            }
            (m >> 64) as u64
        };
        mults.push(drawn.wrapping_mul(2).wrapping_add(1));
    }
    mults
}

fn read_hy4_engram_lookup_table(
    dir: &std::path::Path,
    engram_layers: &[usize],
) -> Option<Vec<i32>> {
    let idx_raw = std::fs::read(dir.join("model.safetensors.index.json")).ok()?;
    let idx: serde_json::Value = serde_json::from_slice(&idx_raw).ok()?;
    let wm = idx.get("weight_map")?.as_object()?;
    for &l0 in engram_layers {
        for key in [
            format!("model.layers.{l0}.engram_layer.lookup_table"),
            format!("language_model.model.layers.{l0}.engram_layer.lookup_table"),
        ] {
            let Some(shard_name) = wm.get(&key).and_then(|v| v.as_str()) else {
                continue;
            };
            let shard_path = dir.join(shard_name);
            let aria_path = dir.join(format!("{shard_name}.aria2"));
            if !shard_path.is_file() || aria_path.exists() {
                continue;
            }
            let Ok(mut file) = std::fs::File::open(&shard_path) else {
                continue;
            };
            let Ok(file_len) = file.metadata().map(|m| m.len()) else {
                continue;
            };
            let mut hlen_buf = [0u8; 8];
            if file.read_exact(&mut hlen_buf).is_err() {
                continue;
            }
            let hlen = u64::from_le_bytes(hlen_buf);
            if 8u64.saturating_add(hlen) > file_len {
                continue;
            }
            let mut hdr_bytes = vec![0u8; hlen as usize];
            if file.read_exact(&mut hdr_bytes).is_err() {
                continue;
            }
            let Ok(hdr) = serde_json::from_slice::<serde_json::Value>(&hdr_bytes) else {
                continue;
            };
            let Some(entry) = hdr.get(&key) else {
                continue;
            };
            if entry.get("dtype").and_then(|v| v.as_str()) != Some("I32") {
                continue;
            }
            let Some(offs) = entry.get("data_offsets").and_then(|v| v.as_array()) else {
                continue;
            };
            if offs.len() != 2 {
                continue;
            }
            let start = offs[0].as_u64()?;
            let end = offs[1].as_u64()?;
            if end < start || !(end - start).is_multiple_of(4) {
                continue;
            }
            let abs_start = 8u64.saturating_add(hlen).saturating_add(start);
            let abs_end = 8u64.saturating_add(hlen).saturating_add(end);
            if abs_end > file_len {
                continue;
            }
            let mut raw = vec![0u8; (end - start) as usize];
            if file.seek(SeekFrom::Start(abs_start)).is_err() || file.read_exact(&mut raw).is_err()
            {
                continue;
            }
            let table: Vec<i32> = raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| i32::from_le_bytes(c))
                .collect();
            return Some(table);
        }
    }
    None
}

impl ModelConfig {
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
        let is_hy4_flash = arch_name.to_ascii_lowercase().contains("hyv4flash")
            || matches!(
                model_type.to_ascii_lowercase().as_str(),
                "hy_v4_flash" | "hy_v4_flash_text"
            );
        let is_ling3 = arch_name.to_ascii_lowercase().contains("bailingmoev3")
            || matches!(
                model_type.to_ascii_lowercase().as_str(),
                "bailing_moe_v3_vl" | "bailing_moe_v3" | "bailing_hybrid" | "ling3"
            );
        let is_llada3_live = arch_name.to_ascii_lowercase().contains("llada3live")
            || matches!(
                model_type.to_ascii_lowercase().as_str(),
                "llada3_live" | "llada3_live_thinker" | "llada3_live_text" | "llada_live"
            );
        let is_fish_omni = arch_name.to_ascii_lowercase().contains("fishomni")
            || matches!(
                model_type.to_ascii_lowercase().as_str(),
                "fish_omni" | "fish_omni_text" | "drama3" | "drama-3"
            );
        let is_minimax = arch_name.to_ascii_lowercase().contains("minimaxm3")
            || tc.get("sparse_attention_config").is_some();
        if !is_minimax
            && !is_qwen4
            && !is_inkling2
            && !is_ernie55
            && !is_deepseek41
            && !is_hy4_flash
            && !is_ling3
            && !is_llada3_live
            && !is_fish_omni
        {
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

        if is_llada3_live {
            let tc_eff = root
                .get("thinker_config")
                .and_then(|t| t.get("text_config"))
                .unwrap_or(tc);
            let lu = |key: &str, default: usize| -> usize {
                tc_eff
                    .get(key)
                    .and_then(|v| v.as_u64())
                    .map(|v| v as usize)
                    .unwrap_or(default)
            };
            let lf = |key: &str, default: f32| -> f32 {
                tc_eff
                    .get(key)
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
                    .unwrap_or(default)
            };
            let lb = |key: &str, default: bool| -> bool {
                tc_eff.get(key).and_then(|v| v.as_bool()).unwrap_or(default)
            };
            let self_spec = tc_eff.get("self_spec_config");
            let qk_rope = lu("qk_rope_head_dim", 64);
            let moe_inter = lu("moe_intermediate_size", 512);
            return Ok(Self {
                arch: ModelArch::Llada3Live,
                n_layers: lu("num_hidden_layers", 24),
                hidden_size: lu("hidden_size", 1536),
                intermediate_size: lu("intermediate_size", 4608),
                expert_intermediate_size: moe_inter,
                n_heads: lu("num_attention_heads", 16),
                n_kv_heads: lu("num_key_value_heads", 16),
                head_dim: lu("head_dim", 128),
                vocab_size: lu("vocab_size", 157248),
                max_context_len: lu("max_position_embeddings", 262144),
                rms_norm_eps: lf("rms_norm_eps", 1e-6),
                rope_theta: lf("rope_theta", 6_000_000.0),
                rope_neox: false,
                tie_word_embeddings: lb("tie_word_embeddings", false),
                has_qkv_bias: lb("use_qkv_bias", false),
                has_qk_norm: lb("use_qk_norm", true),
                n_experts: lu("num_experts", 128),
                n_experts_used: lu("num_experts_per_tok", 8),
                frontier: FrontierConfig {
                    rope_dim: qk_rope,
                    n_layer_dense_lead: lu("first_k_dense_replace", 1),
                    shared_intermediate_size: lu("moe_shared_expert_intermediate_size", moe_inter),
                    expert_gating_sigmoid: true,
                    expert_weights_scale: lf("routed_scaling_factor", 2.5),
                    expert_weights_norm: lb("norm_topk_prob", true),
                    has_shared_expert: true,
                    shared_expert_gated: false,
                    ffn_activation: FfnActivation::SwiGlu,
                    llada3_live: Llada3LiveConfig {
                        layer_group_size: lu("layer_group_size", 4),
                        q_lora_rank: lu("q_lora_rank", 256),
                        kv_lora_rank: lu("kv_lora_rank", 512),
                        qk_nope_head_dim: lu("qk_nope_head_dim", 128),
                        qk_rope_head_dim: qk_rope,
                        v_head_dim: lu("v_head_dim", 128),
                        short_conv_kernel_size: lu("short_conv_kernel_size", 4),
                        kda_lower_bound: lf("kda_lower_bound", -5.0),
                        no_kda_lora: lb("no_kda_lora", true),
                        kda_safe_gate: lb("kda_safe_gate", true),
                        n_group: lu("n_group", 8),
                        topk_group: lu("topk_group", 4),
                        routed_scaling_factor: lf("routed_scaling_factor", 2.5),
                        first_k_dense_replace: lu("first_k_dense_replace", 1),
                        mask_token_id: lu("mask_token_id", 156894) as u32,
                        self_spec_block_size: self_spec
                            .and_then(|s| s.get("block_size"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(8) as usize,
                        bidirectional_preview: self_spec
                            .and_then(|s| s.get("bidirectional_preview"))
                            .and_then(|v| v.as_bool())
                            .unwrap_or(true),
                    },
                    ..Default::default()
                },
            });
        }

        if is_fish_omni {
            let ad = root.get("audio_decoder_config");
            let qcfg = root.get("quantization_config");
            let head_dim = u("head_dim", 256);
            let partial_rotary = tc
                .get("rope_parameters")
                .and_then(|r| r.get("partial_rotary_factor"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25) as f32;
            let rope_theta = tc
                .get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(|v| v.as_f64())
                .unwrap_or(10_000_000.0) as f32;
            let fp8_bs = qcfg
                .and_then(|q| q.get("weight_block_size"))
                .and_then(|v| v.as_array())
                .map(|a| {
                    [
                        a.first().and_then(|x| x.as_u64()).unwrap_or(128) as usize,
                        a.get(1).and_then(|x| x.as_u64()).unwrap_or(128) as usize,
                    ]
                })
                .unwrap_or([128, 128]);
            return Ok(Self {
                arch: ModelArch::FishOmni,
                n_layers: u("num_hidden_layers", 40),
                hidden_size: u("hidden_size", 2048),
                intermediate_size: u("intermediate_size", 512),
                expert_intermediate_size: u("moe_intermediate_size", 512),
                n_heads: u("num_attention_heads", 16),
                n_kv_heads: u("num_key_value_heads", 2),
                head_dim,
                vocab_size: u("vocab_size", 252288),
                max_context_len: u("max_position_embeddings", 262144),
                rms_norm_eps: f("rms_norm_eps", 1e-6),
                rope_theta,
                rope_neox: false,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: b("attention_bias", false),
                has_qk_norm: b("use_qk_norm", true),
                n_experts: u("num_experts", 256),
                n_experts_used: u("num_experts_per_tok", 8),
                frontier: FrontierConfig {
                    rope_dim: ((head_dim as f32) * partial_rotary).round() as usize,
                    shared_intermediate_size: u("shared_expert_intermediate_size", 512),
                    has_shared_expert: true,
                    shared_expert_gated: b("shared_expert_gate", true),
                    ffn_activation: FfnActivation::SwiGlu,
                    fish_omni: FishOmniConfig {
                        linear_conv_kernel_dim: u("linear_conv_kernel_dim", 4),
                        linear_key_head_dim: u("linear_key_head_dim", 128),
                        linear_num_key_heads: u("linear_num_key_heads", 16),
                        linear_num_value_heads: u("linear_num_value_heads", 32),
                        linear_value_head_dim: u("linear_value_head_dim", 128),
                        layernorm_zero_centered_gamma: b("layernorm_zero_centered_gamma", true),
                        attn_output_gate: b("attn_output_gate", true),
                        partial_rotary_factor: partial_rotary,
                        shared_expert_gate: b("shared_expert_gate", true),
                        fp8_block_size: fp8_bs,
                        semantic_start_token_id: root
                            .get("semantic_start_token_id")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(248099)
                            as u32,
                        semantic_end_token_id: root
                            .get("semantic_end_token_id")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(252194)
                            as u32,
                        audio_pad_token_id: root
                            .get("audio_pad_token_id")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(248076) as u32,
                        num_codebooks: ad
                            .and_then(|a| a.get("num_codebooks"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(10) as usize,
                        shared_enrichment_layers: ad
                            .and_then(|a| a.get("shared_enrichment_layers"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(4)
                            as usize,
                        codebook_vocab_size: ad
                            .and_then(|a| a.get("vocab_size"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(4096) as usize,
                    },
                    ..Default::default()
                },
            });
        }

        if is_ling3 {
            let n_layers = u("num_hidden_layers", 72);
            let layer_is_csa: Vec<bool> = tc
                .get("layer_group_size")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_u64().unwrap_or(1) == 0)
                        .collect()
                })
                .unwrap_or_else(|| (0..n_layers).map(|l| (l + 1) % 8 == 0).collect());
            let expert_swiglu_limits: Vec<f32> = tc
                .get("expert_swiglu_limit_list")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                        .collect()
                })
                .unwrap_or_else(|| vec![0.0; n_layers]);
            let shared_swiglu_limits: Vec<f32> = tc
                .get("share_expert_swiglu_limit_list")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                        .collect()
                })
                .unwrap_or_else(|| vec![0.0; n_layers]);
            let qk_rope_head_dim = u("qk_rope_head_dim", u("rotary_dim", 64));
            let n_heads = u("num_attention_heads", 64);
            let head_dim = u("head_dim", 128);
            let moe_inter = u("moe_intermediate_size", 1280);
            let n_shared = u("num_shared_experts", 1);
            let shared_inter = u("moe_shared_expert_intermediate_size", moe_inter) * n_shared;
            let has_shared = n_shared > 0 && shared_inter > 0;
            let routed_scale = f("routed_scaling_factor", 2.5);
            let norm_topk = b("norm_topk_prob", true);
            return Ok(Self {
                arch: ModelArch::Ling3,
                n_layers,
                hidden_size: u("hidden_size", 4096),
                intermediate_size: u("intermediate_size", 10240),
                expert_intermediate_size: moe_inter,
                n_heads,
                n_kv_heads: u("num_key_value_heads", n_heads),
                head_dim,
                vocab_size: u("vocab_size", 157184),
                max_context_len: u("max_position_embeddings", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-6),
                rope_theta: f("rope_theta", 20_000_000.0),
                rope_neox: false,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: b("use_qkv_bias", false),
                has_qk_norm: b("use_qk_norm", true),
                n_experts: u("num_experts", 512),
                n_experts_used: u("num_experts_per_tok", 8),
                frontier: FrontierConfig {
                    rope_dim: qk_rope_head_dim,
                    n_layer_dense_lead: u("first_k_dense_replace", 4),
                    shared_intermediate_size: shared_inter,
                    expert_gating_sigmoid: true,
                    expert_weights_scale: routed_scale,
                    expert_weights_norm: norm_topk,
                    has_shared_expert: has_shared,
                    shared_expert_gated: false,
                    ffn_activation: FfnActivation::SwiGlu,
                    ling3: Ling3Config {
                        layer_is_csa,
                        kda_conv_kernel: u("short_conv_kernel_size", 4),
                        kda_head_dim: head_dim,
                        kda_num_heads: n_heads,
                        kda_safe_gate: b("kda_safe_gate", true),
                        kda_lower_bound: f("kda_lower_bound", -5.0),
                        no_kda_lora: b("no_kda_lora", true),
                        q_lora_rank: u("q_lora_rank", 1536),
                        kv_lora_rank: u("kv_lora_rank", 512),
                        qk_nope_head_dim: u("qk_nope_head_dim", 128),
                        qk_rope_head_dim,
                        v_head_dim: u("v_head_dim", 128),
                        gated_attn_head_wise: tc
                            .get("gated_attention_proj_granularity_type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("head_wise")
                            == "head_wise",
                        index_n_heads: u("index_n_heads", 32),
                        index_head_dim: u("index_head_dim", 128),
                        index_topk: u("index_topk", 2048),
                        index_compress_ratio: u("index_compress_ratio", 4),
                        index_weighted_pooling: b("index_weighted_pooling", true),
                        index_k_norm_eps: f("index_k_norm_eps", 1e-6),
                        indexer_rope_interleave: b("indexer_rope_interleave", true),
                        n_group: u("n_group", 8),
                        topk_group: u("topk_group", 4),
                        routed_scaling_factor: routed_scale,
                        norm_topk_prob: norm_topk,
                        expert_swiglu_limits,
                        shared_swiglu_limits,
                    },
                    ..Default::default()
                },
            });
        }

        if is_hy4_flash {
            let n_layers = u("num_hidden_layers", 42);
            let hidden_size = u("hidden_size", 3072);
            let intermediate_size = u("intermediate_size", 13824);
            let moe_inter = u("moe_intermediate_size", 1536);
            let expert_latent_length =
                u("routed_expert_hidden_size", u("moe_hidden_size", moe_inter));
            let sliding_window_pattern: Vec<bool> = tc
                .get("swa_pattern")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take(n_layers)
                        .map(|x| x.as_u64().unwrap_or(0) != 0)
                        .collect()
                })
                .or_else(|| {
                    tc.get("layer_types").and_then(|v| v.as_array()).map(|arr| {
                        arr.iter()
                            .take(n_layers)
                            .map(|x| x.as_str() == Some("sliding_attention"))
                            .collect()
                    })
                })
                .unwrap_or_else(|| {
                    (0..n_layers)
                        .map(|l| !(l < 2 || (l - 1).is_multiple_of(4)))
                        .collect()
                });
            let sparse_nh = u("num_attention_heads", 32);
            let swa_nh = u("swa_num_attention_heads", 64);
            let head_counts: Vec<usize> = sliding_window_pattern
                .iter()
                .map(|&is_swa| if is_swa { swa_nh } else { sparse_nh })
                .collect();
            let n_heads = head_counts.iter().copied().max().unwrap_or(sparse_nh);
            let indexer_types: Vec<bool> = sliding_window_pattern
                .iter()
                .map(|&is_swa| !is_swa)
                .collect();

            let q_lora_rank = u("q_lora_rank", 1024);
            let kv_lora_rank = u("kv_lora_rank", 512);
            let qk_nope = u("qk_nope_head_dim", 192);
            let rope_dim = u("qk_rope_head_dim", 64);
            let key_length_mla = u("qk_head_dim", qk_nope + rope_dim);
            let value_length_mla = u("v_head_dim", 256);
            let head_dim = kv_lora_rank + rope_dim;

            let rope_params = tc.get("rope_parameters");
            let rp_theta = |key: &str| -> Option<f32> {
                rope_params
                    .and_then(|rp| rp.get(key))
                    .and_then(|o| o.get("rope_theta"))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32)
            };
            let rope_theta = rp_theta("deepseek_sparse_attention")
                .or_else(|| rp_theta("indexed_attention"))
                .unwrap_or_else(|| f("rope_theta", 10_000_000.0));
            let rope_freq_base_swa = rp_theta("sliding_attention").unwrap_or(10_000.0);

            let n_layer_dense_lead = tc
                .get("mlp_layer_types")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .take_while(|x| x.as_str() == Some("dense"))
                        .count()
                })
                .unwrap_or_else(|| u("first_k_dense_replace", 1));
            let n_experts = u("n_routed_experts", u("num_local_experts", 512));
            let n_experts_used = u("num_experts_per_tok", 16);
            let n_shared = u("n_shared_experts", 1);
            let shared_intermediate_size = moe_inter * n_shared;
            let swiglu_limit = f("swiglu_limit", 10.0);
            let vocab_size = u("vocab_size", 120_832);

            let mut one_based_engram_layers: Vec<usize> = tc
                .get("engram_layer_ids")
                .or_else(|| tc.get("ple_layer_ids"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_u64().map(|n| n as usize))
                        .collect()
                })
                .unwrap_or_default();
            one_based_engram_layers.sort_unstable();
            one_based_engram_layers.dedup();
            let engram_layers: Vec<usize> = one_based_engram_layers
                .iter()
                .map(|&id| id.saturating_sub(1))
                .collect();
            let engram_ngram_size = u("engram_max_ngram_size", u("ngram_size", 3));
            let engram_heads_per_ngram = u("engram_n_head_per_ngram", u("heads_per_ngram", 8));
            let engram_embed_per_ngram = u(
                "engram_n_embed_per_ngram",
                u("ple_embed_dim_per_ngram", 768),
            );
            let engram_ple_dim = engram_embed_per_ngram / engram_heads_per_ngram.max(1);
            let engram_pad_token = u("engram_pad_id", u("ple_pad_id", 120_002)) as u32;
            let engram_seed = tc
                .get("engram_seed")
                .or_else(|| tc.get("seed"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);

            let head_vocab_map = tc
                .get("engram_layer_head_vocab_sizes")
                .or_else(|| tc.get("ple_layer_head_vocab_sizes"))
                .and_then(|v| v.as_object());
            let mut engram_vocab_sizes = Vec::new();
            let mut engram_offsets = Vec::new();
            let mut off_acc = 0u64;
            if let Some(map) = head_vocab_map {
                for &lid in &one_based_engram_layers {
                    if let Some(orders) = map.get(&lid.to_string()).and_then(|v| v.as_array()) {
                        for order in orders {
                            if let Some(sizes) = order.as_array() {
                                for s in sizes {
                                    if let Some(vs) = s.as_u64() {
                                        engram_vocab_sizes.push(vs);
                                        engram_offsets.push(off_acc);
                                        off_acc = off_acc.saturating_add(vs);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let engram_token_map = if !engram_layers.is_empty() {
                if let Some(tbl) = read_hy4_engram_lookup_table(dir, &engram_layers) {
                    tbl
                } else {
                    let meta_path = dir.join("engram_meta.json");
                    let from_meta = if meta_path.is_file() {
                        std::fs::read(&meta_path)
                            .ok()
                            .and_then(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
                            .and_then(|val| {
                                val.get("token_map").and_then(|v| v.as_array()).map(|arr| {
                                    arr.iter()
                                        .filter_map(|x| x.as_i64().map(|n| n as i32))
                                        .collect::<Vec<_>>()
                                })
                            })
                    } else {
                        None
                    };
                    from_meta.unwrap_or_else(|| {
                        let table_len = u(
                            "ple_lookup_table_size",
                            u("engram_lookup_table_size", vocab_size),
                        );
                        (0..table_len as i32).collect()
                    })
                }
            } else {
                Vec::new()
            };

            let compressed_vocab_size =
                engram_token_map.iter().copied().max().unwrap_or(0).max(0) as u64 + 1;
            let mut engram_multipliers =
                Vec::with_capacity(one_based_engram_layers.len() * engram_ngram_size);
            for &lid in &one_based_engram_layers {
                engram_multipliers.extend(numpy_pcg64_engram_multipliers(
                    engram_seed,
                    lid,
                    compressed_vocab_size,
                    engram_ngram_size,
                ));
            }

            return Ok(Self {
                arch: ModelArch::Hy4Flash,
                n_layers,
                hidden_size,
                intermediate_size,
                expert_intermediate_size: moe_inter,
                n_heads,
                n_kv_heads: 1,
                head_dim,
                vocab_size,
                max_context_len: u("max_position_embeddings", 1_048_576),
                rms_norm_eps: f("rms_norm_eps", 1e-5),
                rope_theta,
                rope_neox: false,
                tie_word_embeddings: b("tie_word_embeddings", false),
                has_qkv_bias: b("attention_bias", false),
                has_qk_norm: false,
                n_experts,
                n_experts_used,
                frontier: FrontierConfig {
                    rope_dim,
                    rope_offset: kv_lora_rank,
                    sliding_window: u("sliding_window", 512),
                    sliding_window_pattern,
                    n_layer_dense_lead,
                    shared_intermediate_size,
                    expert_gating_sigmoid: b("moe_router_use_sigmoid", true),
                    expert_weights_scale: f("routed_scaling_factor", 3.998),
                    expert_weights_norm: b("norm_topk_prob", true),
                    has_shared_expert: n_shared > 0,
                    shared_expert_gated: false,
                    ffn_activation: FfnActivation::SwiGlu,
                    swiglu_clamp_limit: swiglu_limit,
                    hy4: Hy4FlashConfig {
                        hc_mult: u("hc_mult", 4),
                        hc_eps: f("hc_eps", 1e-6),
                        hc_magnitude: f("hc_magnitude", 2.0),
                        q_lora_rank,
                        kv_lora_rank,
                        key_length_mla,
                        value_length_mla,
                        rope_freq_base_swa,
                        head_counts,
                        nextn_head_count: 0,
                        nextn_is_swa: false,
                        indexer_heads: u(
                            "index_n_heads",
                            u("compressed_indexer_num_attention_heads", 16),
                        ),
                        indexer_dim: u("index_head_dim", u("compressed_indexer_head_dim", 128)),
                        indexer_top_k: u(
                            "index_topk",
                            u("compressed_indexer_candidate_topk", 2048),
                        ),
                        indexer_kpool: u("compressed_indexer_compress_ratio", u("index_kpool", 4)),
                        indexer_kpool_select_tail: true,
                        indexer_types,
                        expert_latent_length,
                        swiglu_clamp_exp: vec![swiglu_limit; n_layers],
                        has_mtp: false,
                        engram_layers,
                        engram_ngram_size,
                        engram_heads_per_ngram,
                        engram_ple_dim,
                        engram_pad_token,
                        engram_multipliers,
                        engram_offsets,
                        engram_vocab_sizes,
                        engram_token_map,
                    },
                    ..Default::default()
                },
            });
        }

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
}
