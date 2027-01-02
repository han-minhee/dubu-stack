use super::{
    HostTableEntry, ModelTensorInventory, TensorInventoryEntry, categorize_tensor, parse_layer_idx,
};
use dubu_core::core::{DType, TensorRole};
use dubu_models::models::{ModelArch, ModelConfig};

struct InventoryBuilder {
    tensors: Vec<TensorInventoryEntry>,
    pinned: Vec<TensorInventoryEntry>,
    host_tables: Vec<HostTableEntry>,
}

impl InventoryBuilder {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
            pinned: Vec::new(),
            host_tables: Vec::new(),
        }
    }

    fn push(&mut self, name: String, rows: usize, cols: usize, count: usize) {
        let layer_idx = parse_layer_idx(&name);
        let category = categorize_tensor(&name);
        self.tensors.push(TensorInventoryEntry {
            name,
            rows,
            cols,
            count,
            layer_idx,
            category,
            role_override: None,
        });
    }

    fn push_pinned(
        &mut self,
        name: String,
        rows: usize,
        cols: usize,
        count: usize,
        role: TensorRole,
    ) {
        let layer_idx = parse_layer_idx(&name);
        let category = categorize_tensor(&name);
        self.pinned.push(TensorInventoryEntry {
            name,
            rows,
            cols,
            count,
            layer_idx,
            category,
            role_override: Some(role),
        });
    }

    fn push_layer_norms(&mut self, layer: usize, h: usize) {
        self.push(format!("blk.{layer}.attn_norm.weight"), 1, h, 1);
        self.push(format!("blk.{layer}.ffn_norm.weight"), 1, h, 1);
    }

    fn push_dense_ffn(&mut self, layer: usize, h: usize, inter: usize) {
        self.push(format!("blk.{layer}.ffn_gate.weight"), inter, h, 1);
        self.push(format!("blk.{layer}.ffn_up.weight"), inter, h, 1);
        self.push(format!("blk.{layer}.ffn_down.weight"), h, inter, 1);
    }

    fn push_moe_experts(&mut self, layer: usize, in_dim: usize, ex_inter: usize, n_experts: usize) {
        self.push(
            format!("blk.{layer}.ffn_gate_exps.weight"),
            ex_inter,
            in_dim,
            n_experts,
        );
        self.push(
            format!("blk.{layer}.ffn_up_exps.weight"),
            ex_inter,
            in_dim,
            n_experts,
        );
        self.push(
            format!("blk.{layer}.ffn_down_exps.weight"),
            in_dim,
            ex_inter,
            n_experts,
        );
    }

    fn push_shared_expert(&mut self, layer: usize, h: usize, sh: usize) {
        self.push(format!("blk.{layer}.ffn_gate_shexp.weight"), sh, h, 1);
        self.push(format!("blk.{layer}.ffn_up_shexp.weight"), sh, h, 1);
        self.push(format!("blk.{layer}.ffn_down_shexp.weight"), h, sh, 1);
    }

    fn finish(mut self) -> ModelTensorInventory {
        self.tensors.extend(self.pinned);
        ModelTensorInventory {
            tensors: self.tensors,
            host_tables: self.host_tables,
            extra_f32_overhead_bytes: 0,
        }
    }
}

/// Canonical per-node tensor inventory shared by both the budget planner (`budget/plan.rs`)
/// and the human-readable analysis report (`budget_report.rs`).
pub(in crate::quant) fn collect_model_tensor_inventory(
    config: &ModelConfig,
    tp: usize,
) -> ModelTensorInventory {
    let tp = tp.max(1);
    let h = config.hidden_size;
    let vocab_tp = (config.vocab_size / tp).max(1);
    let mut b = InventoryBuilder::new();

    // DeepSeek-V4.1 replicates token_embd and lm_head across TP ranks (`hf/deepseek41.rs`).
    let emb_rows = if config.arch == ModelArch::DeepSeekV41 {
        config.vocab_size
    } else {
        vocab_tp
    };
    b.push("token_embd.weight".to_owned(), emb_rows, h, 1);
    if !config.tie_word_embeddings {
        b.push("output.weight".to_owned(), emb_rows, h, 1);
    }
    b.push("output_norm.weight".to_owned(), 1, h, 1);

    match config.arch {
        ModelArch::Qwen4 => collect_qwen4(&mut b, config, tp),
        ModelArch::Ernie55 => collect_ernie55(&mut b, config, tp),
        ModelArch::NemoChonk => collect_nemochonk(&mut b, config, tp),
        ModelArch::Ling3 => collect_ling3(&mut b, config, tp),
        ModelArch::Hy4Flash => collect_hy4_flash(&mut b, config, tp),
        ModelArch::Gemma4 => collect_gemma4(&mut b, config, tp),
        ModelArch::DeepSeekV41 => collect_deepseek41(&mut b, config, tp),
        _ => collect_default(&mut b, config, tp),
    }

    b.finish()
}

fn collect_qwen4(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let n_layers = config.n_layers;
    let q4 = &config.frontier.qwen4;
    let ple_rows: usize = q4.ple_vocab_sizes.iter().map(|&v| v as usize).sum();
    let eff_ple_rows = if ple_rows > 0 {
        ple_rows
    } else {
        // Standard Qwen4-35B-A3B PLE (~20.5B parameters)
        20_500_000_000 / 128
    };
    b.host_tables.push(HostTableEntry {
        name: "per_layer_token_embd.weight",
        rows: eff_ple_rows,
        cols: 128,
        dtype: DType::Q8_0,
        fixed_bytes: None,
    });
    let hc = q4.hc_mult.max(1);
    let hc_lr = q4.hc_low_rank.max(256);
    let ssm_k_dim = q4.ssm_k_heads * q4.ssm_d_k;
    let ssm_v_dim = q4.ssm_v_heads * q4.ssm_d_v;
    b.push("output_hc_down.weight".to_owned(), hc_lr, hc * h, 1);
    b.push("output_hc_up.weight".to_owned(), h, hc_lr, 1);
    for l in 0..n_layers {
        b.push_layer_norms(l, h);
        b.push(
            format!("blk.{l}.hc_attn_down_inject.weight"),
            hc_lr + hc,
            hc * h,
            1,
        );
        b.push(format!("blk.{l}.hc_attn_up.weight"), hc * h, hc_lr, 1);
        b.push(
            format!("blk.{l}.hc_ffn_down_inject.weight"),
            hc_lr + hc,
            hc * h,
            1,
        );
        b.push(format!("blk.{l}.hc_ffn_up.weight"), hc * h, hc_lr, 1);
        if q4.is_recurrent_layer(l) {
            b.push(
                format!("blk.{l}.attn_qkv.weight"),
                (ssm_k_dim * 2 + ssm_v_dim) / tp,
                h,
                1,
            );
            b.push(format!("blk.{l}.attn_gate.weight"), ssm_v_dim / tp, h, 1);
            b.push(
                format!("blk.{l}.ssm_beta_alpha.weight"),
                (2 * q4.ssm_v_heads / tp).max(1),
                h,
                1,
            );
            b.push(format!("blk.{l}.ssm_out.weight"), h, ssm_v_dim / tp, 1);
        } else {
            b.push(format!("blk.{l}.attn_q.weight"), q_dim * 2 / tp, h, 1);
            b.push(format!("blk.{l}.attn_k.weight"), kv_dim / tp, h, 1);
            b.push(format!("blk.{l}.attn_v.weight"), kv_dim / tp, h, 1);
            b.push(format!("blk.{l}.attn_output.weight"), h, q_dim / tp, 1);
            if q4.qsa_indexer_dim > 0 && q4.qsa_indexer_heads > 0 {
                b.push(
                    format!("blk.{l}.indexer.q_proj.weight"),
                    q4.qsa_indexer_heads * q4.qsa_indexer_dim,
                    h,
                    1,
                );
                b.push(
                    format!("blk.{l}.indexer.k_proj.weight"),
                    q4.qsa_indexer_dim,
                    h,
                    1,
                );
            }
        }
        if q4.ple_layers.contains(&l) {
            let ple_d = (q4.ple_n_heads * config.head_dim).max(h);
            b.push(format!("blk.{l}.ple_key.weight"), hc * h, ple_d, 1);
            b.push(format!("blk.{l}.ple_value.weight"), h, ple_d, 1);
        }
        if config.n_experts > 0 {
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            b.push_moe_experts(l, h, ex_inter, config.n_experts);
        }
        let sh = (config.frontier.shared_intermediate_size / tp).max(1);
        if config.frontier.shared_intermediate_size > 0 {
            b.push_shared_expert(l, h, sh);
        }
    }
}

fn collect_ernie55(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let e55 = &config.frontier.ernie55;
    let hc = e55.hc_mult.max(1);
    let hc_mix = (2 + hc) * hc;
    let rot_dim = config.frontier.rope_dim.max(1);
    let qk_nope = e55.mla_qk_head_dim.saturating_sub(rot_dim);
    let nh_tp = (config.n_heads / tp).max(1);
    let o_grp_tp = (e55.o_groups / tp).max(1);
    let hpg = (config.n_heads / e55.o_groups.max(1)).max(1);
    b.push("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
    for l in 0..n_layers {
        b.push_layer_norms(l, h);
        b.push(format!("blk.{l}.hc_attn_fn.weight"), hc_mix, hc * h, 1);
        b.push(format!("blk.{l}.hc_ffn_fn.weight"), hc_mix, hc * h, 1);
        b.push(format!("blk.{l}.attn_q_a.weight"), e55.q_lora_rank, h, 1);
        b.push(format!("blk.{l}.attn_sinks.weight"), 1, nh_tp, 1);
        b.push(
            format!("blk.{l}.attn_vha.weight"),
            1,
            config.n_heads * nh_tp,
            1,
        );
        let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
        if ratio != 0 {
            b.push(
                format!("blk.{l}.attn_q_b.weight"),
                nh_tp * e55.hca_head_dim,
                e55.q_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.attn_gate.weight"),
                o_grp_tp * e55.o_lora_rank,
                e55.q_lora_rank,
                1,
            );
            b.push(format!("blk.{l}.attn_kv.weight"), e55.hca_head_dim, h, 1);
            b.push(
                format!("blk.{l}.attn_output_a.weight"),
                e55.o_lora_rank,
                hpg * e55.hca_head_dim,
                o_grp_tp,
            );
            b.push(
                format!("blk.{l}.attn_output_b.weight"),
                h,
                o_grp_tp * e55.o_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.attn_compressor_kv.weight"),
                e55.hca_head_dim,
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_compressor_gate.weight"),
                e55.hca_head_dim,
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_compressor_ape.weight"),
                1,
                ratio * e55.hca_head_dim,
                1,
            );
        } else {
            b.push(
                format!("blk.{l}.attn_q_b.weight"),
                nh_tp * e55.mla_qk_head_dim,
                e55.q_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.attn_gate.weight"),
                nh_tp * e55.mla_v_head_dim,
                e55.q_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.attn_kv_a_mqa.weight"),
                e55.kv_lora_rank + rot_dim,
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_k_b.weight"),
                e55.kv_lora_rank,
                qk_nope,
                nh_tp,
            );
            b.push(
                format!("blk.{l}.attn_v_b.weight"),
                e55.mla_v_head_dim,
                e55.kv_lora_rank,
                nh_tp,
            );
            b.push(
                format!("blk.{l}.attn_output.weight"),
                h,
                nh_tp * e55.mla_v_head_dim,
                1,
            );
            b.push(
                format!("blk.{l}.indexer.attn_k.weight"),
                e55.indexer_head_dim,
                h,
                1,
            );
            b.push(
                format!("blk.{l}.indexer.attn_q_b.weight"),
                e55.indexer_n_heads * e55.indexer_head_dim,
                e55.q_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.indexer.proj.weight"),
                e55.indexer_n_heads,
                h,
                1,
            );
        }
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                2 * config.n_experts,
                h,
                1,
            );
            let lat = e55.expert_latent_size.max(1);
            b.push(format!("blk.{l}.ffn_routed_down.weight"), lat, h, 1);
            b.push(format!("blk.{l}.ffn_routed_up.weight"), h, lat, 1);
            let sh = config.frontier.shared_intermediate_size;
            if sh > 0 {
                b.push_shared_expert(l, h, sh);
            }
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push_moe_experts(l, lat, ex_inter, config.n_experts);
        }
    }
}

fn collect_nemochonk(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let nc = &config.frontier.nemochonk;
    let hc = nc.hc_mult.max(1);
    let nh_tp = (config.n_heads / tp).max(1);
    let nh_ssm_tp = (nc.ssm_n_heads / tp).max(1);
    b.push("hc_head_read.weight".to_owned(), 1, hc, 1);
    for l in 0..n_layers {
        let pfx = format!("blk.{l}");
        b.push(format!("{pfx}.attn_norm.weight"), 1, h, 1);
        b.push(format!("{pfx}.hc_attn_read.weight"), 1, hc, 1);
        b.push(format!("{pfx}.hc_attn_write.weight"), 1, hc, 1);
        b.push(format!("{pfx}.hc_attn_mix.weight"), 1, hc * hc, 1);
        let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
        if is_gdp {
            let d_l = nh_ssm_tp * nc.ssm_d_k;
            let v_l = nh_ssm_tp * nc.ssm_d_v;
            let r = nc.ssm_r_steps;
            let ch_l = d_l + r * (d_l + v_l);
            b.push(format!("{pfx}.attn_q.weight"), d_l, h, 1);
            b.push(format!("{pfx}.attn_k.weight"), r * d_l, h, 1);
            b.push(format!("{pfx}.attn_v.weight"), r * v_l, h, 1);
            b.push(format!("{pfx}.attn_gate.weight"), v_l, h, 1);
            b.push(format!("{pfx}.attn_output.weight"), h, v_l, 1);
            b.push(
                format!("{pfx}.ssm_conv1d.weight"),
                1,
                ch_l * nc.ssm_conv_kernel,
                1,
            );
            b.push(format!("{pfx}.ssm_alpha.weight"), nh_ssm_tp, h, 1);
            b.push(format!("{pfx}.ssm_beta.weight"), r * nh_ssm_tp, h, 1);
            b.push(format!("{pfx}.ssm_a.weight"), 1, nh_ssm_tp, 1);
            b.push(format!("{pfx}.ssm_dt.bias"), 1, nh_ssm_tp, 1);
            b.push(format!("{pfx}.ssm_norm.weight"), 1, v_l, 1);
        } else {
            b.push(
                format!("{pfx}.attn_q.weight"),
                nh_tp * config.head_dim,
                h,
                1,
            );
            b.push(format!("{pfx}.attn_k.weight"), config.head_dim, h, 1);
            b.push(format!("{pfx}.attn_v.weight"), config.head_dim, h, 1);
            b.push(
                format!("{pfx}.attn_output.weight"),
                h,
                nh_tp * config.head_dim,
                1,
            );
            b.push(format!("{pfx}.indexer.q_norm.weight"), 1, h, 1);
            b.push(format!("{pfx}.indexer.q_norm.bias"), 1, h, 1);
            b.push(
                format!("{pfx}.indexer.k_norm.weight"),
                1,
                nc.indexer_head_dim,
                1,
            );
            b.push(
                format!("{pfx}.indexer.k_norm.bias"),
                1,
                nc.indexer_head_dim,
                1,
            );
            b.push(
                format!("{pfx}.indexer.attn_q_b.weight"),
                nc.indexer_n_heads * nc.indexer_head_dim,
                h,
                1,
            );
            b.push(
                format!("{pfx}.indexer.attn_k.weight"),
                nc.indexer_head_dim,
                h,
                1,
            );
            b.push(
                format!("{pfx}.indexer.proj.weight"),
                nc.indexer_n_heads,
                h,
                1,
            );
        }
        let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
        let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
        if n_ff > 0 || n_ff_exp > 0 {
            b.push(format!("{pfx}.ffn_norm.weight"), 1, h, 1);
            b.push(format!("{pfx}.hc_ffn_read.weight"), 1, hc, 1);
            b.push(format!("{pfx}.hc_ffn_write.weight"), 1, hc, 1);
            b.push(format!("{pfx}.hc_ffn_mix.weight"), 1, hc * hc, 1);
            if n_ff_exp == 0 {
                let inter = (n_ff / tp).max(1);
                b.push(format!("{pfx}.ffn_up.weight"), inter, h, 1);
                b.push(format!("{pfx}.ffn_down.weight"), h, inter, 1);
            } else {
                let lat = nc.moe_latent_size;
                let ex_inter = (n_ff_exp / tp).max(1);
                b.push(format!("{pfx}.hc_moe_read.weight"), 1, hc, 1);
                b.push(format!("{pfx}.ffn_pre_exp_norm.weight"), 1, h, 1);
                b.push(format!("{pfx}.ffn_gate_inp.weight"), config.n_experts, h, 1);
                b.push(format!("{pfx}.exp_probs_b.bias"), 1, config.n_experts, 1);
                b.push(format!("{pfx}.ffn_latent_down.weight"), lat, h, 1);
                b.push(format!("{pfx}.ffn_latent_up.weight"), h, lat, 1);
                b.push(format!("{pfx}.ffn_routed_norm.weight"), 1, lat, 1);
                b.push(
                    format!("{pfx}.ffn_up_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                b.push(
                    format!("{pfx}.ffn_down_exps.weight"),
                    lat,
                    ex_inter,
                    config.n_experts,
                );
                b.push(format!("{pfx}.ffn_up_shexp.weight"), ex_inter, h, 1);
                b.push(format!("{pfx}.ffn_down_shexp.weight"), h, ex_inter, 1);
            }
        }
    }
}

fn collect_ling3(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let l3 = &config.frontier.ling3;
    let nh_tp = (config.n_heads / tp).max(1);
    let kda_nh_tp = (l3.kda_num_heads / tp).max(1);
    let kda_d = l3.kda_head_dim;
    let kda_ch_tp = kda_nh_tp * kda_d;
    let qk_nope = l3.qk_nope_head_dim;
    let key_mla = qk_nope + l3.qk_rope_head_dim;
    let abs_dim = l3.kv_lora_rank + l3.qk_rope_head_dim;
    let v_dim = l3.v_head_dim;
    let idx_h = l3.index_n_heads;
    let idx_d = l3.index_head_dim;
    for l in 0..n_layers {
        b.push_layer_norms(l, h);
        if l3.is_csa_layer(l) {
            b.push(format!("blk.{l}.attn_q_a.weight"), l3.q_lora_rank, h, 1);
            b.push(
                format!("blk.{l}.attn_q_b.weight"),
                nh_tp * key_mla,
                l3.q_lora_rank,
                1,
            );
            b.push(format!("blk.{l}.attn_kv_a_mqa.weight"), abs_dim, h, 1);
            // Pin attn_k_b / attn_v_b to Q8_0 via TokenEmbedding role (linear_row_slice).
            b.push_pinned(
                format!("blk.{l}.attn_k_b.weight"),
                l3.kv_lora_rank,
                qk_nope,
                nh_tp,
                TensorRole::TokenEmbedding,
            );
            b.push_pinned(
                format!("blk.{l}.attn_v_b.weight"),
                v_dim,
                l3.kv_lora_rank,
                nh_tp,
                TensorRole::TokenEmbedding,
            );
            b.push(format!("blk.{l}.attn_gate.weight"), nh_tp, h, 1);
            b.push(format!("blk.{l}.attn_output.weight"), h, nh_tp * v_dim, 1);
            b.push(
                format!("blk.{l}.indexer.attn_q_b.weight"),
                idx_h * idx_d,
                l3.q_lora_rank,
                1,
            );
            b.push(format!("blk.{l}.indexer.attn_k.weight"), idx_d, h, 1);
            b.push(format!("blk.{l}.indexer.attn_k_gate.weight"), idx_d, h, 1);
            b.push(format!("blk.{l}.indexer.proj.weight"), idx_h, h, 1);
        } else {
            b.push(format!("blk.{l}.attn_q.weight"), kda_ch_tp, h, 1);
            b.push(format!("blk.{l}.attn_k.weight"), kda_ch_tp, h, 1);
            b.push(format!("blk.{l}.attn_v.weight"), kda_ch_tp, h, 1);
            b.push(format!("blk.{l}.attn_f.weight"), kda_ch_tp, h, 1);
            b.push(format!("blk.{l}.attn_g.weight"), kda_ch_tp, h, 1);
            b.push(format!("blk.{l}.attn_b.weight"), kda_nh_tp, h, 1);
            b.push(format!("blk.{l}.attn_output.weight"), h, kda_ch_tp, 1);
            b.push(
                format!("blk.{l}.attn_q_conv1d.weight"),
                kda_ch_tp,
                l3.kda_conv_kernel,
                1,
            );
            b.push(
                format!("blk.{l}.attn_k_conv1d.weight"),
                kda_ch_tp,
                l3.kda_conv_kernel,
                1,
            );
            b.push(
                format!("blk.{l}.attn_v_conv1d.weight"),
                kda_ch_tp,
                l3.kda_conv_kernel,
                1,
            );
            b.push(format!("blk.{l}.attn_a_log.weight"), 1, kda_nh_tp, 1);
            b.push(format!("blk.{l}.attn_dt_bias.weight"), 1, kda_ch_tp, 1);
            b.push(format!("blk.{l}.attn_o_norm.weight"), 1, kda_d, 1);
        }
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push_moe_experts(l, h, ex_inter, config.n_experts);
            if config.frontier.has_shared_expert && config.frontier.shared_intermediate_size > 0 {
                let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                b.push_shared_expert(l, h, sh);
            }
        }
    }
}

fn collect_hy4_flash(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let hy = &config.frontier.hy4;
    let hc = hy.hc_mult.max(1);
    let rot_dim = config.frontier.rope_dim.max(1);
    let qk_nope = hy.key_length_mla.saturating_sub(rot_dim);
    let v_mla = hy.value_length_mla.max(1);
    let abs_dim = hy.kv_lora_rank + rot_dim;
    let idx_h = hy.indexer_heads.max(1);
    let idx_d = hy.indexer_dim.max(1);
    let p_cols =
        (hy.engram_ngram_size.saturating_sub(1).max(1) * hy.engram_heads_per_ngram.max(1)).max(1);
    let ple_dim = hy.engram_ple_dim.max(1);
    let engram_rows: u64 = hy.engram_vocab_sizes.iter().sum();
    let engram_dt = if ple_dim.is_multiple_of(32) {
        DType::Q8_0
    } else {
        DType::BF16
    };
    let ssd_engram_b = if engram_dt == DType::Q8_0 {
        engram_rows * (ple_dim as u64 / 32) * 34
    } else {
        engram_rows * ple_dim as u64 * 2
    };
    b.host_tables.push(HostTableEntry {
        name: "engram.dubu",
        rows: engram_rows as usize,
        cols: ple_dim,
        dtype: engram_dt,
        fixed_bytes: Some(ssd_engram_b as usize),
    });
    b.push("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
    for l in 0..n_layers {
        let total_nh = hy.head_counts.get(l).copied().unwrap_or(config.n_heads);
        let local_nh = (total_nh / tp).max(1);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
        b.push_layer_norms(l, h);
        b.push(format!("blk.{l}.hc_attn_fn.weight"), 2 * hc, hc * h, 1);
        b.push(format!("blk.{l}.hc_ffn_fn.weight"), 2 * hc, hc * h, 1);
        if hy.engram_layers.contains(&l) {
            b.push(
                format!("blk.{l}.engram_kv.weight"),
                (hc + 1) * h,
                p_cols * ple_dim,
                1,
            );
        }
        b.push(format!("blk.{l}.attn_q_a.weight"), hy.q_lora_rank, h, 1);
        b.push(
            format!("blk.{l}.attn_q_b.weight"),
            local_nh * hy.key_length_mla,
            hy.q_lora_rank,
            1,
        );
        b.push(format!("blk.{l}.attn_kv_a_mqa.weight"), abs_dim, h, 1);
        // hy4_batched_head_proj requires Q8_0SoA (or F32); pin attn_k_b / attn_v_b via TokenEmbedding role.
        b.push_pinned(
            format!("blk.{l}.attn_k_b.weight"),
            hy.kv_lora_rank,
            qk_nope,
            local_nh,
            TensorRole::TokenEmbedding,
        );
        b.push_pinned(
            format!("blk.{l}.attn_v_b.weight"),
            v_mla,
            hy.kv_lora_rank,
            local_nh,
            TensorRole::TokenEmbedding,
        );
        b.push(
            format!("blk.{l}.attn_output.weight"),
            h,
            local_nh * v_mla,
            1,
        );
        b.push(format!("blk.{l}.attn_gate.weight"), local_nh * v_mla, h, 1);
        if has_idx {
            b.push(format!("blk.{l}.indexer.attn_k.weight"), idx_d, h, 1);
            b.push(
                format!("blk.{l}.indexer_compressor_value.weight"),
                idx_d,
                idx_d,
                1,
            );
            b.push(
                format!("blk.{l}.indexer_compressor_gate.weight"),
                idx_d,
                idx_d,
                1,
            );
            b.push(
                format!("blk.{l}.indexer.attn_q_b.weight"),
                idx_h * idx_d,
                hy.q_lora_rank,
                1,
            );
            b.push(format!("blk.{l}.indexer.proj.weight"), idx_h, h, 1);
        }
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            let lat = if hy.expert_latent_length > 0 {
                b.push(
                    format!("blk.{l}.ffn_routed_down.weight"),
                    hy.expert_latent_length,
                    h,
                    1,
                );
                b.push(
                    format!("blk.{l}.ffn_routed_up.weight"),
                    h,
                    hy.expert_latent_length,
                    1,
                );
                hy.expert_latent_length
            } else {
                h
            };
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push_moe_experts(l, lat, ex_inter, config.n_experts);
            let sh = (config.frontier.shared_intermediate_size / tp).max(1);
            if config.frontier.shared_intermediate_size > 0 {
                b.push_shared_expert(l, h, sh);
            }
        }
    }
}

fn collect_gemma4(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let g4 = &config.frontier.gemma4;
    for l in 0..n_layers {
        let is_swa = config
            .frontier
            .sliding_window_pattern
            .get(l)
            .copied()
            .unwrap_or(false);
        let hd_l = if is_swa {
            g4.head_dim_swa.max(1)
        } else {
            g4.head_dim_global.max(1)
        };
        let nkv_l = if is_swa {
            g4.n_kv_heads_swa.max(1)
        } else {
            g4.n_kv_heads_global.max(1)
        };
        let q_dim_l = config.n_heads * hd_l;
        let kv_dim_l = nkv_l * hd_l;
        let has_kv_write = l < n_layers.saturating_sub(g4.n_kv_shared_layers);
        b.push_layer_norms(l, h);
        b.push(
            format!("blk.{l}.attn_q.weight"),
            (q_dim_l / tp).max(1),
            h,
            1,
        );
        if has_kv_write {
            b.push(
                format!("blk.{l}.attn_k.weight"),
                (kv_dim_l / tp).max(1),
                h,
                1,
            );
            if is_swa {
                b.push(
                    format!("blk.{l}.attn_v.weight"),
                    (kv_dim_l / tp).max(1),
                    h,
                    1,
                );
            }
        }
        b.push(
            format!("blk.{l}.attn_output.weight"),
            h,
            (q_dim_l / tp).max(1),
            1,
        );
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push_moe_experts(l, h, ex_inter, config.n_experts);
            if config.frontier.has_shared_expert && config.frontier.shared_intermediate_size > 0 {
                let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                b.push_shared_expert(l, h, sh);
            }
        }
    }
}

fn collect_deepseek41(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let ds = &config.frontier.deepseek41;
    let engram_rows: usize = ds.engram_num_embeddings.iter().sum();
    b.host_tables.push(HostTableEntry {
        name: "engram.dubu",
        rows: engram_rows,
        cols: 256,
        dtype: DType::F8_E4M3,
        fixed_bytes: Some(engram_rows * (256 + 8)),
    });
    let hc = ds.hc_mult.max(1);
    let hc_mix = (2 + hc) * hc;
    let nh_tp = (config.n_heads / tp).max(1);
    let o_grp_tp = (ds.o_groups.max(1) / tp).max(1);
    let hpg = (config.n_heads / ds.o_groups.max(1)).max(1);
    let ex_inter = (config.expert_intermediate_size / tp).max(1);
    for l in 0..n_layers {
        b.push(format!("blk.{l}.attn_q_a.weight"), ds.q_lora_rank, h, 1);
        b.push(
            format!("blk.{l}.attn_q_b.weight"),
            nh_tp * config.head_dim,
            ds.q_lora_rank,
            1,
        );
        b.push(format!("blk.{l}.attn_kv.weight"), config.head_dim, h, 1);
        b.push(
            format!("blk.{l}.attn_out_a.weight"),
            ds.o_group_rank,
            hpg * config.head_dim,
            o_grp_tp,
        );
        b.push(
            format!("blk.{l}.attn_out_b.weight"),
            h,
            o_grp_tp * ds.o_group_rank,
            1,
        );
        b.push(format!("blk.{l}.hc_attn_fn.weight"), hc_mix, hc * h, 1);
        b.push(format!("blk.{l}.hc_ffn_fn.weight"), hc_mix, hc * h, 1);
        let ratio = ds.csa2_compress_ratios.get(l).copied().unwrap_or(0);
        if ratio > 0 {
            let owns_comp = if !ds.csa2_comp_src.is_empty() {
                let comp_src = ds.csa2_comp_src.get(l).copied().unwrap_or(-1);
                comp_src < 0 || comp_src as usize == l
            } else {
                let kv_src = ds.csa2_kv_src.get(l).copied().unwrap_or(-1);
                kv_src < 0 || kv_src as usize == l
            };
            if owns_comp {
                b.push(
                    format!("blk.{l}.attn_comp_wkv.weight"),
                    config.head_dim,
                    h,
                    1,
                );
                b.push(
                    format!("blk.{l}.attn_comp_wgate.weight"),
                    config.head_dim,
                    h,
                    1,
                );
                b.push(
                    format!("blk.{l}.indexer_attn_k.weight"),
                    ds.csa2_indexer_dim,
                    config.head_dim,
                    1,
                );
            }
            b.push(
                format!("blk.{l}.indexer_attn_q_b.weight"),
                ds.csa2_indexer_heads * ds.csa2_indexer_dim,
                ds.q_lora_rank,
                1,
            );
            b.push(
                format!("blk.{l}.indexer_proj.weight"),
                ds.csa2_indexer_heads,
                h,
                1,
            );
        }
        if ds.engram_layers.contains(&l) {
            b.push(format!("blk.{l}.engram_kv.weight"), (hc + 1) * h, 6144, 1);
        }
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            b.push_moe_experts(l, h, ex_inter, config.n_experts);
            if config.frontier.has_shared_expert && config.frontier.shared_intermediate_size > 0 {
                let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                b.push_shared_expert(l, h, sh);
            }
        }
    }
}

fn collect_default(b: &mut InventoryBuilder, config: &ModelConfig, tp: usize) {
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    for l in 0..n_layers {
        b.push_layer_norms(l, h);
        b.push(format!("blk.{l}.attn_q.weight"), (q_dim / tp).max(1), h, 1);
        b.push(format!("blk.{l}.attn_k.weight"), (kv_dim / tp).max(1), h, 1);
        b.push(format!("blk.{l}.attn_v.weight"), (kv_dim / tp).max(1), h, 1);
        b.push(
            format!("blk.{l}.attn_output.weight"),
            h,
            (q_dim / tp).max(1),
            1,
        );
        if config.arch == ModelArch::MuseGlimmer {
            b.push(
                format!("blk.{l}.attn_gate.weight"),
                (q_dim / tp).max(1),
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_q_norm.weight"),
                1,
                config.head_dim.max(1),
                1,
            );
            b.push(
                format!("blk.{l}.attn_k_norm.weight"),
                1,
                config.head_dim.max(1),
                1,
            );
            b.push(format!("blk.{l}.attn_post_norm.weight"), 1, h, 1);
            b.push(format!("blk.{l}.ffn_post_norm.weight"), 1, h, 1);
        }
        if matches!(config.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop) {
            let ink = &config.frontier.inkling2;
            let k_conv = ink.shortconv_kernel.max(2);
            let is_swa = config
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            b.push(
                format!("blk.{l}.attn_gate.weight"),
                (q_dim / tp).max(1),
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_rel.weight"),
                ((config.n_heads / tp).max(1) * ink.n_rel).max(1),
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_sink_proj.weight"),
                (config.n_heads / tp).max(1),
                h,
                1,
            );
            b.push(
                format!("blk.{l}.attn_k_conv.weight"),
                (kv_dim / tp).max(1),
                k_conv,
                1,
            );
            b.push(
                format!("blk.{l}.attn_v_conv.weight"),
                (kv_dim / tp).max(1),
                k_conv,
                1,
            );
            b.push(format!("blk.{l}.attn_post_conv.weight"), h, k_conv, 1);
            b.push(format!("blk.{l}.ffn_post_conv.weight"), h, k_conv, 1);
            b.push(
                format!("blk.{l}.attn_rel_bias.weight"),
                ink.rel_extent.max(1),
                ink.n_rel.max(1),
                1,
            );
            b.push(format!("blk.{l}.ffn_res_query.weight"), 1, h, 1);
            if !is_swa {
                b.push(
                    format!("blk.{l}.attn_k_conv_proj.weight"),
                    ((config.n_kv_heads / tp).max(1) * k_conv).max(1),
                    h,
                    1,
                );
                b.push(
                    format!("blk.{l}.attn_v_conv_proj.weight"),
                    ((config.n_kv_heads / tp).max(1) * k_conv).max(1),
                    h,
                    1,
                );
            }
        }
        if config.frontier.minimax_m3.msa_indexer_dim > 0 {
            let ik_d = config.frontier.minimax_m3.msa_indexer_dim;
            let ik_h = config.frontier.minimax_m3.msa_indexer_heads;
            let iq_rows = if tp > 1 && ik_h.is_multiple_of(tp) {
                (ik_h / tp) * ik_d
            } else {
                ik_h * ik_d
            };
            b.push(format!("blk.{l}.indexer.q_proj.weight"), iq_rows, h, 1);
            b.push(format!("blk.{l}.indexer.k_proj.weight"), ik_d, h, 1);
        }
        if l < n_dense_lead || config.n_experts == 0 {
            let inter = (config.intermediate_size / tp).max(1);
            b.push_dense_ffn(l, h, inter);
        } else {
            b.push(
                format!("blk.{l}.ffn_gate_inp.weight"),
                config.n_experts,
                h,
                1,
            );
            let sh = config.frontier.shared_intermediate_size / tp;
            if sh > 0 {
                b.push_shared_expert(l, h, sh);
            }
            let ex_inter = (config.expert_intermediate_size / tp).max(1);
            b.push_moe_experts(l, h, ex_inter, config.n_experts);
        }
    }
}
