use anyhow::Result;
use dubu_core::core::{
    BudgetPlanInput, BudgetQuantPlan, DType, DeviceProfile, ImatrixTable, TensorPlanSpec,
    WorkloadClass, classify_tensor_role, exact_matrix_bytes, solve_budget_quant_plan,
};
use dubu_kv::kv::KvDType;
use dubu_models::models::{ModelArch, ModelConfig};

pub(super) fn est_matrix_bytes(rows: usize, cols: usize, dt: DType) -> usize {
    match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = dubu_core::core::repack::q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::DQ4 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols.div_ceil(32);
            (pr * bpr * 4 + rows.div_ceil(4) * bpr) * 4
        }
        DType::DQ2
        | DType::DQ2_64
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8 => exact_matrix_bytes(rows, cols, dt) as usize,
        _ => dt.matrix_bytes(rows, cols).unwrap_or(rows * cols),
    }
}
/// Build a budget-constrained mixed-precision weight & KV cache plan for `config`
/// targeting the canonical `.dubu` offset-binary Row-Quad ladder.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
) -> Result<BudgetQuantPlan> {
    build_model_budget_plan_with_calibration(
        config, tp, budget_gb, workload, ctx, batch, d_over_n, imatrix, None,
    )
}

/// Build a budget-constrained mixed-precision plan incorporating optional empirical distortions
/// and per-layer/per-tensor KLD sensitivity overrides.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan_with_calibration(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
    sensitivity: Option<&super::SensitivityProfile>,
) -> Result<BudgetQuantPlan> {
    build_model_budget_plan_for_recipe(
        config,
        tp,
        budget_gb,
        workload,
        ctx,
        batch,
        d_over_n,
        imatrix,
        sensitivity,
        false,
    )
}

/// Build a budget-constrained mixed-precision plan with optional DynamicHq floor guards,
/// empirical KLD/Max-KLD telemetry, and super-weight protection.
#[allow(clippy::too_many_arguments)]
pub fn build_model_budget_plan_for_recipe(
    config: &ModelConfig,
    tp: usize,
    budget_gb: f64,
    workload: WorkloadClass,
    ctx: usize,
    batch: usize,
    d_over_n: Option<f64>,
    imatrix: Option<&ImatrixTable>,
    sensitivity: Option<&super::SensitivityProfile>,
    dynamic_hq: bool,
) -> Result<BudgetQuantPlan> {
    let tp = tp.max(1);
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let vocab_tp = (config.vocab_size / tp).max(1);
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let boost = |name: &str, cols: usize, n_exp: usize| -> f64 {
        imatrix.map_or(1.0, |im| im.tensor_sensitivity_boost(name, cols, n_exp))
    };
    let mut tensors = Vec::new();
    let mut push_spec = |name: String, rows: usize, cols: usize, count: usize| {
        let layer_idx = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        let role = classify_tensor_role(&name, layer_idx, n_layers, n_dense_lead);
        let sb = boost(&name, cols, count);
        let mut spec = TensorPlanSpec::new(name.clone(), role, rows, cols, count, sb);
        if let Some(prof) = sensitivity {
            spec.layer_kld_sensitivity = prof.tensor_kld_multiplier(&name, layer_idx);
            if let Some(emp) = prof.empirical_distortions.get(&name) {
                spec.empirical_distortions = Some(emp.clone());
            }
            if let Some(worst) = prof.worst_row_distortions.get(&name) {
                spec.worst_row_distortions = Some(worst.clone());
            }
            if let Some(kld) = prof.empirical_kld.get(&name) {
                spec.empirical_kld = Some(kld.clone());
            }
            spec.is_super_weight = prof.is_super_weight(&name);
        }
        tensors.push(spec);
    };

    push_spec("token_embd.weight".to_owned(), vocab_tp, h, 1);
    if !config.tie_word_embeddings {
        push_spec("output.weight".to_owned(), vocab_tp, h, 1);
    }
    push_spec("output_norm.weight".to_owned(), 1, h, 1);

    if config.arch == ModelArch::Qwen4 {
        let q4 = &config.frontier.qwen4;
        let hc = q4.hc_mult.max(1);
        let hc_lr = q4.hc_low_rank.max(256);
        let ssm_k_dim = q4.ssm_k_heads * q4.ssm_d_k;
        let ssm_v_dim = q4.ssm_v_heads * q4.ssm_d_v;
        push_spec("output_hc_down.weight".to_owned(), hc_lr, hc * h, 1);
        push_spec("output_hc_up.weight".to_owned(), h, hc_lr, 1);
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(
                format!("blk.{l}.hc_attn_down_inject.weight"),
                hc_lr + hc,
                hc * h,
                1,
            );
            push_spec(format!("blk.{l}.hc_attn_up.weight"), hc * h, hc_lr, 1);
            push_spec(
                format!("blk.{l}.hc_ffn_down_inject.weight"),
                hc_lr + hc,
                hc * h,
                1,
            );
            push_spec(format!("blk.{l}.hc_ffn_up.weight"), hc * h, hc_lr, 1);
            if q4.is_recurrent_layer(l) {
                push_spec(
                    format!("blk.{l}.attn_qkv.weight"),
                    (ssm_k_dim * 2 + ssm_v_dim) / tp,
                    h,
                    1,
                );
                push_spec(format!("blk.{l}.attn_gate.weight"), ssm_v_dim / tp, h, 1);
                push_spec(
                    format!("blk.{l}.ssm_beta_alpha.weight"),
                    (2 * q4.ssm_v_heads / tp).max(1),
                    h,
                    1,
                );
                push_spec(format!("blk.{l}.ssm_out.weight"), h, ssm_v_dim / tp, 1);
            } else {
                push_spec(format!("blk.{l}.attn_q.weight"), q_dim * 2 / tp, h, 1);
                push_spec(format!("blk.{l}.attn_k.weight"), kv_dim / tp, h, 1);
                push_spec(format!("blk.{l}.attn_v.weight"), kv_dim / tp, h, 1);
                push_spec(format!("blk.{l}.attn_output.weight"), h, q_dim / tp, 1);
                if q4.qsa_indexer_dim > 0 && q4.qsa_indexer_heads > 0 {
                    push_spec(
                        format!("blk.{l}.indexer.q_proj.weight"),
                        q4.qsa_indexer_heads * q4.qsa_indexer_dim,
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.indexer.k_proj.weight"),
                        q4.qsa_indexer_dim,
                        h,
                        1,
                    );
                }
            }
            if q4.ple_layers.contains(&l) {
                let ple_d = (q4.ple_n_heads * config.head_dim).max(h);
                push_spec(format!("blk.{l}.ple_key.weight"), hc * h, ple_d, 1);
                push_spec(format!("blk.{l}.ple_value.weight"), h, ple_d, 1);
            }
            if config.n_experts > 0 {
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            }
            let sh = (config.frontier.shared_intermediate_size / tp).max(1);
            if config.frontier.shared_intermediate_size > 0 {
                push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
            }
        }
    } else if config.arch == ModelArch::Ernie55 {
        let e55 = &config.frontier.ernie55;
        let hc = e55.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = e55.mla_qk_head_dim.saturating_sub(rot_dim);
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (e55.o_groups / tp).max(1);
        let hpg = (config.n_heads / e55.o_groups.max(1)).max(1);
        push_spec("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.hc_attn_fn.weight"), hc_mix, hc * h, 1);
            push_spec(format!("blk.{l}.hc_ffn_fn.weight"), hc_mix, hc * h, 1);
            push_spec(format!("blk.{l}.attn_q_a.weight"), e55.q_lora_rank, h, 1);
            push_spec(format!("blk.{l}.attn_sinks.weight"), 1, nh_tp, 1);
            push_spec(
                format!("blk.{l}.attn_vha.weight"),
                1,
                config.n_heads * nh_tp,
                1,
            );
            let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
            if ratio != 0 {
                push_spec(
                    format!("blk.{l}.attn_q_b.weight"),
                    nh_tp * e55.hca_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    o_grp_tp * e55.o_lora_rank,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.attn_kv.weight"), e55.hca_head_dim, h, 1);
                push_spec(
                    format!("blk.{l}.attn_output_a.weight"),
                    e55.o_lora_rank,
                    hpg * e55.hca_head_dim,
                    o_grp_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_output_b.weight"),
                    h,
                    o_grp_tp * e55.o_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_kv.weight"),
                    e55.hca_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_gate.weight"),
                    e55.hca_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_compressor_ape.weight"),
                    1,
                    ratio * e55.hca_head_dim,
                    1,
                );
            } else {
                push_spec(
                    format!("blk.{l}.attn_q_b.weight"),
                    nh_tp * e55.mla_qk_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    nh_tp * e55.mla_v_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_kv_a_mqa.weight"),
                    e55.kv_lora_rank + rot_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_b.weight"),
                    e55.kv_lora_rank,
                    qk_nope,
                    nh_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_v_b.weight"),
                    e55.mla_v_head_dim,
                    e55.kv_lora_rank,
                    nh_tp,
                );
                push_spec(
                    format!("blk.{l}.attn_output.weight"),
                    h,
                    nh_tp * e55.mla_v_head_dim,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_k.weight"),
                    e55.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_q_b.weight"),
                    e55.indexer_n_heads * e55.indexer_head_dim,
                    e55.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.proj.weight"),
                    e55.indexer_n_heads,
                    h,
                    1,
                );
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    2 * config.n_experts,
                    h,
                    1,
                );
                let lat = e55.expert_latent_size.max(1);
                push_spec(format!("blk.{l}.ffn_routed_down.weight"), lat, h, 1);
                push_spec(format!("blk.{l}.ffn_routed_up.weight"), h, lat, 1);
                let sh = config.frontier.shared_intermediate_size;
                if sh > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    lat,
                    ex_inter,
                    config.n_experts,
                );
            }
        }
    } else if config.arch == ModelArch::NemoChonk {
        let nc = &config.frontier.nemochonk;
        let hc = nc.hc_mult.max(1);
        let nh_tp = (config.n_heads / tp).max(1);
        let nh_ssm_tp = (nc.ssm_n_heads / tp).max(1);
        push_spec("hc_head_read.weight".to_owned(), 1, hc, 1);
        for l in 0..n_layers {
            let pfx = format!("blk.{l}");
            push_spec(format!("{pfx}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("{pfx}.hc_attn_read.weight"), 1, hc, 1);
            push_spec(format!("{pfx}.hc_attn_write.weight"), 1, hc, 1);
            push_spec(format!("{pfx}.hc_attn_mix.weight"), 1, hc * hc, 1);
            let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
            if is_gdp {
                let d_l = nh_ssm_tp * nc.ssm_d_k;
                let v_l = nh_ssm_tp * nc.ssm_d_v;
                let r = nc.ssm_r_steps;
                let ch_l = d_l + r * (d_l + v_l);
                push_spec(format!("{pfx}.attn_q.weight"), d_l, h, 1);
                push_spec(format!("{pfx}.attn_k.weight"), r * d_l, h, 1);
                push_spec(format!("{pfx}.attn_v.weight"), r * v_l, h, 1);
                push_spec(format!("{pfx}.attn_gate.weight"), v_l, h, 1);
                push_spec(format!("{pfx}.attn_output.weight"), h, v_l, 1);
                push_spec(
                    format!("{pfx}.ssm_conv1d.weight"),
                    1,
                    ch_l * nc.ssm_conv_kernel,
                    1,
                );
                push_spec(format!("{pfx}.ssm_alpha.weight"), nh_ssm_tp, h, 1);
                push_spec(format!("{pfx}.ssm_beta.weight"), r * nh_ssm_tp, h, 1);
                push_spec(format!("{pfx}.ssm_a.weight"), 1, nh_ssm_tp, 1);
                push_spec(format!("{pfx}.ssm_dt.bias"), 1, nh_ssm_tp, 1);
                push_spec(format!("{pfx}.ssm_norm.weight"), 1, v_l, 1);
            } else {
                push_spec(
                    format!("{pfx}.attn_q.weight"),
                    nh_tp * config.head_dim,
                    h,
                    1,
                );
                push_spec(format!("{pfx}.attn_k.weight"), config.head_dim, h, 1);
                push_spec(format!("{pfx}.attn_v.weight"), config.head_dim, h, 1);
                push_spec(
                    format!("{pfx}.attn_output.weight"),
                    h,
                    nh_tp * config.head_dim,
                    1,
                );
                push_spec(format!("{pfx}.indexer.q_norm.weight"), 1, h, 1);
                push_spec(format!("{pfx}.indexer.q_norm.bias"), 1, h, 1);
                push_spec(
                    format!("{pfx}.indexer.k_norm.weight"),
                    1,
                    nc.indexer_head_dim,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.k_norm.bias"),
                    1,
                    nc.indexer_head_dim,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.attn_q_b.weight"),
                    nc.indexer_n_heads * nc.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.attn_k.weight"),
                    nc.indexer_head_dim,
                    h,
                    1,
                );
                push_spec(
                    format!("{pfx}.indexer.proj.weight"),
                    nc.indexer_n_heads,
                    h,
                    1,
                );
            }
            let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
            let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
            if n_ff > 0 || n_ff_exp > 0 {
                push_spec(format!("{pfx}.ffn_norm.weight"), 1, h, 1);
                push_spec(format!("{pfx}.hc_ffn_read.weight"), 1, hc, 1);
                push_spec(format!("{pfx}.hc_ffn_write.weight"), 1, hc, 1);
                push_spec(format!("{pfx}.hc_ffn_mix.weight"), 1, hc * hc, 1);
                if n_ff_exp == 0 {
                    let inter = (n_ff / tp).max(1);
                    push_spec(format!("{pfx}.ffn_up.weight"), inter, h, 1);
                    push_spec(format!("{pfx}.ffn_down.weight"), h, inter, 1);
                } else {
                    let lat = nc.moe_latent_size;
                    let ex_inter = (n_ff_exp / tp).max(1);
                    push_spec(format!("{pfx}.hc_moe_read.weight"), 1, hc, 1);
                    push_spec(format!("{pfx}.ffn_pre_exp_norm.weight"), 1, h, 1);
                    push_spec(format!("{pfx}.ffn_gate_inp.weight"), config.n_experts, h, 1);
                    push_spec(format!("{pfx}.exp_probs_b.bias"), 1, config.n_experts, 1);
                    push_spec(format!("{pfx}.ffn_latent_down.weight"), lat, h, 1);
                    push_spec(format!("{pfx}.ffn_latent_up.weight"), h, lat, 1);
                    push_spec(format!("{pfx}.ffn_routed_norm.weight"), 1, lat, 1);
                    push_spec(
                        format!("{pfx}.ffn_up_exps.weight"),
                        ex_inter,
                        lat,
                        config.n_experts,
                    );
                    push_spec(
                        format!("{pfx}.ffn_down_exps.weight"),
                        lat,
                        ex_inter,
                        config.n_experts,
                    );
                    push_spec(format!("{pfx}.ffn_up_shexp.weight"), ex_inter, h, 1);
                    push_spec(format!("{pfx}.ffn_down_shexp.weight"), h, ex_inter, 1);
                }
            }
        }
    } else if config.arch == ModelArch::Ling3 {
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
        let mut pinned_ling3_specs = Vec::new();
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            if l3.is_csa_layer(l) {
                push_spec(format!("blk.{l}.attn_q_a.weight"), l3.q_lora_rank, h, 1);
                push_spec(
                    format!("blk.{l}.attn_q_b.weight"),
                    nh_tp * key_mla,
                    l3.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.attn_kv_a_mqa.weight"), abs_dim, h, 1);
                // Pin attn_k_b / attn_v_b to Q8_0 via TokenEmbedding role (linear_row_slice).
                let kb_name = format!("blk.{l}.attn_k_b.weight");
                pinned_ling3_specs.push(TensorPlanSpec::new(
                    kb_name.clone(),
                    dubu_core::core::TensorRole::TokenEmbedding,
                    l3.kv_lora_rank,
                    qk_nope,
                    nh_tp,
                    boost(&kb_name, qk_nope, nh_tp),
                ));
                let vb_name = format!("blk.{l}.attn_v_b.weight");
                pinned_ling3_specs.push(TensorPlanSpec::new(
                    vb_name.clone(),
                    dubu_core::core::TensorRole::TokenEmbedding,
                    v_dim,
                    l3.kv_lora_rank,
                    nh_tp,
                    boost(&vb_name, l3.kv_lora_rank, nh_tp),
                ));
                push_spec(format!("blk.{l}.attn_gate.weight"), nh_tp, h, 1);
                push_spec(format!("blk.{l}.attn_output.weight"), h, nh_tp * v_dim, 1);
                push_spec(
                    format!("blk.{l}.indexer.attn_q_b.weight"),
                    idx_h * idx_d,
                    l3.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.indexer.attn_k.weight"), idx_d, h, 1);
                push_spec(format!("blk.{l}.indexer.attn_k_gate.weight"), idx_d, h, 1);
                push_spec(format!("blk.{l}.indexer.proj.weight"), idx_h, h, 1);
            } else {
                push_spec(format!("blk.{l}.attn_q.weight"), kda_ch_tp, h, 1);
                push_spec(format!("blk.{l}.attn_k.weight"), kda_ch_tp, h, 1);
                push_spec(format!("blk.{l}.attn_v.weight"), kda_ch_tp, h, 1);
                push_spec(format!("blk.{l}.attn_f.weight"), kda_ch_tp, h, 1);
                push_spec(format!("blk.{l}.attn_g.weight"), kda_ch_tp, h, 1);
                push_spec(format!("blk.{l}.attn_b.weight"), kda_nh_tp, h, 1);
                push_spec(format!("blk.{l}.attn_output.weight"), h, kda_ch_tp, 1);
                push_spec(
                    format!("blk.{l}.attn_q_conv1d.weight"),
                    kda_ch_tp,
                    l3.kda_conv_kernel,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_conv1d.weight"),
                    kda_ch_tp,
                    l3.kda_conv_kernel,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_v_conv1d.weight"),
                    kda_ch_tp,
                    l3.kda_conv_kernel,
                    1,
                );
                push_spec(format!("blk.{l}.attn_a_log.weight"), 1, kda_nh_tp, 1);
                push_spec(format!("blk.{l}.attn_dt_bias.weight"), 1, kda_ch_tp, 1);
                push_spec(format!("blk.{l}.attn_o_norm.weight"), 1, kda_d, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
                if config.frontier.has_shared_expert && config.frontier.shared_intermediate_size > 0
                {
                    let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
            }
        }
        tensors.extend(pinned_ling3_specs);
    } else if config.arch == ModelArch::Hy4Flash {
        let hy = &config.frontier.hy4;
        let hc = hy.hc_mult.max(1);
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = hy.key_length_mla.saturating_sub(rot_dim);
        let v_mla = hy.value_length_mla.max(1);
        let abs_dim = hy.kv_lora_rank + rot_dim;
        let idx_h = hy.indexer_heads.max(1);
        let idx_d = hy.indexer_dim.max(1);
        let p_cols = (hy.engram_ngram_size.saturating_sub(1).max(1)
            * hy.engram_heads_per_ngram.max(1))
        .max(1);
        let ple_dim = hy.engram_ple_dim.max(1);
        push_spec("output_hc_fn.weight".to_owned(), hc, hc * h, 1);
        let mut pinned_hy4_specs = Vec::new();
        for l in 0..n_layers {
            let total_nh = hy.head_counts.get(l).copied().unwrap_or(config.n_heads);
            let local_nh = (total_nh / tp).max(1);
            let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.hc_attn_fn.weight"), 2 * hc, hc * h, 1);
            push_spec(format!("blk.{l}.hc_ffn_fn.weight"), 2 * hc, hc * h, 1);
            if hy.engram_layers.contains(&l) {
                push_spec(
                    format!("blk.{l}.engram_kv.weight"),
                    (hc + 1) * h,
                    p_cols * ple_dim,
                    1,
                );
            }
            push_spec(format!("blk.{l}.attn_q_a.weight"), hy.q_lora_rank, h, 1);
            push_spec(
                format!("blk.{l}.attn_q_b.weight"),
                local_nh * hy.key_length_mla,
                hy.q_lora_rank,
                1,
            );
            push_spec(format!("blk.{l}.attn_kv_a_mqa.weight"), abs_dim, h, 1);
            // hy4_batched_head_proj requires Q8_0SoA (or F32); pin attn_k_b / attn_v_b via TokenEmbedding role.
            let kb_name = format!("blk.{l}.attn_k_b.weight");
            pinned_hy4_specs.push(TensorPlanSpec::new(
                kb_name.clone(),
                dubu_core::core::TensorRole::TokenEmbedding,
                hy.kv_lora_rank,
                qk_nope,
                local_nh,
                boost(&kb_name, qk_nope, local_nh),
            ));
            let vb_name = format!("blk.{l}.attn_v_b.weight");
            pinned_hy4_specs.push(TensorPlanSpec::new(
                vb_name.clone(),
                dubu_core::core::TensorRole::TokenEmbedding,
                v_mla,
                hy.kv_lora_rank,
                local_nh,
                boost(&vb_name, hy.kv_lora_rank, local_nh),
            ));
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                local_nh * v_mla,
                1,
            );
            push_spec(format!("blk.{l}.attn_gate.weight"), local_nh * v_mla, h, 1);
            if has_idx {
                push_spec(format!("blk.{l}.indexer.attn_k.weight"), idx_d, h, 1);
                push_spec(
                    format!("blk.{l}.indexer_compressor_value.weight"),
                    idx_d,
                    idx_d,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer_compressor_gate.weight"),
                    idx_d,
                    idx_d,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer.attn_q_b.weight"),
                    idx_h * idx_d,
                    hy.q_lora_rank,
                    1,
                );
                push_spec(format!("blk.{l}.indexer.proj.weight"), idx_h, h, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let lat = if hy.expert_latent_length > 0 {
                    push_spec(
                        format!("blk.{l}.ffn_routed_down.weight"),
                        hy.expert_latent_length,
                        h,
                        1,
                    );
                    push_spec(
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
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    lat,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    lat,
                    ex_inter,
                    config.n_experts,
                );
                let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                if config.frontier.shared_intermediate_size > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
            }
        }
        tensors.extend(pinned_hy4_specs);
    } else if config.arch == ModelArch::Gemma4 {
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
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(
                format!("blk.{l}.attn_q.weight"),
                (q_dim_l / tp).max(1),
                h,
                1,
            );
            push_spec(
                format!("blk.{l}.attn_k.weight"),
                (kv_dim_l / tp).max(1),
                h,
                1,
            );
            if is_swa {
                push_spec(
                    format!("blk.{l}.attn_v.weight"),
                    (kv_dim_l / tp).max(1),
                    h,
                    1,
                );
            }
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                (q_dim_l / tp).max(1),
                1,
            );
            if config.n_experts > 0 {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            } else {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            }
        }
    } else if config.arch == ModelArch::DeepSeekV41 {
        let ds = &config.frontier.deepseek41;
        let hc = ds.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (ds.o_groups.max(1) / tp).max(1);
        let hpg = (config.n_heads / ds.o_groups.max(1)).max(1);
        let ex_inter = (config.expert_intermediate_size / tp).max(1);
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_q_a.weight"), ds.q_lora_rank, h, 1);
            push_spec(
                format!("blk.{l}.attn_q_b.weight"),
                nh_tp * config.head_dim,
                ds.q_lora_rank,
                1,
            );
            push_spec(format!("blk.{l}.attn_kv.weight"), config.head_dim, h, 1);
            push_spec(
                format!("blk.{l}.attn_out_a.weight"),
                ds.o_group_rank,
                hpg * config.head_dim,
                o_grp_tp,
            );
            push_spec(
                format!("blk.{l}.attn_out_b.weight"),
                h,
                o_grp_tp * ds.o_group_rank,
                1,
            );
            push_spec(format!("blk.{l}.hc_attn_fn.weight"), hc_mix, hc * h, 1);
            push_spec(format!("blk.{l}.hc_ffn_fn.weight"), hc_mix, hc * h, 1);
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
                    push_spec(
                        format!("blk.{l}.attn_comp_wkv.weight"),
                        config.head_dim,
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.attn_comp_wgate.weight"),
                        config.head_dim,
                        h,
                        1,
                    );
                    push_spec(
                        format!("blk.{l}.indexer_attn_k.weight"),
                        ds.csa2_indexer_dim,
                        config.head_dim,
                        1,
                    );
                }
                push_spec(
                    format!("blk.{l}.indexer_attn_q_b.weight"),
                    ds.csa2_indexer_heads * ds.csa2_indexer_dim,
                    ds.q_lora_rank,
                    1,
                );
                push_spec(
                    format!("blk.{l}.indexer_proj.weight"),
                    ds.csa2_indexer_heads,
                    h,
                    1,
                );
            }
            if ds.engram_layers.contains(&l) {
                push_spec(format!("blk.{l}.engram_kv.weight"), (hc + 1) * h, 6144, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
                if config.frontier.has_shared_expert && config.frontier.shared_intermediate_size > 0
                {
                    let sh = (config.frontier.shared_intermediate_size / tp).max(1);
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
            }
        }
    } else {
        for l in 0..n_layers {
            push_spec(format!("blk.{l}.attn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.ffn_norm.weight"), 1, h, 1);
            push_spec(format!("blk.{l}.attn_q.weight"), (q_dim / tp).max(1), h, 1);
            push_spec(format!("blk.{l}.attn_k.weight"), (kv_dim / tp).max(1), h, 1);
            push_spec(format!("blk.{l}.attn_v.weight"), (kv_dim / tp).max(1), h, 1);
            push_spec(
                format!("blk.{l}.attn_output.weight"),
                h,
                (q_dim / tp).max(1),
                1,
            );
            if config.arch == ModelArch::MuseGlimmer {
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    (q_dim / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_q_norm.weight"),
                    1,
                    config.head_dim.max(1),
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_norm.weight"),
                    1,
                    config.head_dim.max(1),
                    1,
                );
                push_spec(format!("blk.{l}.attn_post_norm.weight"), 1, h, 1);
                push_spec(format!("blk.{l}.ffn_post_norm.weight"), 1, h, 1);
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
                push_spec(
                    format!("blk.{l}.attn_gate.weight"),
                    (q_dim / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_rel.weight"),
                    ((config.n_heads / tp).max(1) * ink.n_rel).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_sink_proj.weight"),
                    (config.n_heads / tp).max(1),
                    h,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_k_conv.weight"),
                    (kv_dim / tp).max(1),
                    k_conv,
                    1,
                );
                push_spec(
                    format!("blk.{l}.attn_v_conv.weight"),
                    (kv_dim / tp).max(1),
                    k_conv,
                    1,
                );
                push_spec(format!("blk.{l}.attn_post_conv.weight"), h, k_conv, 1);
                push_spec(format!("blk.{l}.ffn_post_conv.weight"), h, k_conv, 1);
                push_spec(
                    format!("blk.{l}.attn_rel_bias.weight"),
                    ink.rel_extent.max(1),
                    ink.n_rel.max(1),
                    1,
                );
                push_spec(format!("blk.{l}.ffn_res_query.weight"), 1, h, 1);
                if !is_swa {
                    push_spec(
                        format!("blk.{l}.attn_k_conv_proj.weight"),
                        ((config.n_kv_heads / tp).max(1) * k_conv).max(1),
                        h,
                        1,
                    );
                    push_spec(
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
                push_spec(format!("blk.{l}.indexer.q_proj.weight"), iq_rows, h, 1);
                push_spec(format!("blk.{l}.indexer.k_proj.weight"), ik_d, h, 1);
            }
            if l < n_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                push_spec(format!("blk.{l}.ffn_gate.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_up.weight"), inter, h, 1);
                push_spec(format!("blk.{l}.ffn_down.weight"), h, inter, 1);
            } else {
                push_spec(
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    config.n_experts,
                    h,
                    1,
                );
                let sh = config.frontier.shared_intermediate_size / tp;
                if sh > 0 {
                    push_spec(format!("blk.{l}.ffn_gate_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_up_shexp.weight"), sh, h, 1);
                    push_spec(format!("blk.{l}.ffn_down_shexp.weight"), h, sh, 1);
                }
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                push_spec(
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_up_exps.weight"),
                    ex_inter,
                    h,
                    config.n_experts,
                );
                push_spec(
                    format!("blk.{l}.ffn_down_exps.weight"),
                    h,
                    ex_inter,
                    config.n_experts,
                );
            }
        }
    }

    let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
    let mut tp_cfg = config.clone();
    if tp > 1 {
        tp_cfg.n_kv_heads = (tp_cfg.n_kv_heads / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_swa = (tp_cfg.frontier.gemma4.n_kv_heads_swa / tp).max(1);
        tp_cfg.frontier.gemma4.n_kv_heads_global =
            (tp_cfg.frontier.gemma4.n_kv_heads_global / tp).max(1);
    }
    let eff_ctx = ctx.max(16);
    let kv_q8_single = if config.arch == ModelArch::Ernie55 {
        let base_kv = tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes());
        let e55 = &config.frontier.ernie55;
        let comp_b: u64 = (0..n_layers)
            .map(|l| {
                let r = e55.compress_ratios.get(l).copied().unwrap_or(128);
                if let Some(q) = eff_ctx.checked_div(r) {
                    (q as u64) * (e55.hca_head_dim as u64) * 4
                } else {
                    (eff_ctx as u64) * (e55.indexer_head_dim as u64) * 4
                }
            })
            .sum();
        base_kv + comp_b
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q8)
            .map_or(0, |c| c.total_bytes())
    };
    let kv_q4h_single = if matches!(
        config.arch,
        ModelArch::Inkling2 | ModelArch::Inkling2Loop | ModelArch::Ernie55 | ModelArch::NemoChonk
    ) {
        kv_q8_single
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q4)
            .map_or(kv_q8_single, |c| c.total_bytes())
    };

    let batch_mult = batch.max(1) as u64;
    let budget_bytes_per_node = (budget_gb.max(0.5) * 1024.0 * 1024.0 * 1024.0) as u64;
    let topo = dubu_core::core::MemoryTopology::detect();
    let fast_interleaved_bytes = if topo.is_asymmetrical {
        Some(topo.fast_interleaved_bytes)
    } else {
        None
    };

    let mut plan = solve_budget_quant_plan(&BudgetPlanInput {
        budget_bytes_per_node,
        reserve_bytes_per_node: Some(0),
        scratch_bytes_per_node: None,
        kv_bytes_q8_per_node: kv_q8_single.saturating_mul(batch_mult),
        kv_bytes_q4h_per_node: kv_q4h_single.saturating_mul(batch_mult),
        workload,
        context_len: eff_ctx,
        concurrency: batch.max(1),
        overtraining_d_over_n: d_over_n,
        fast_interleaved_bytes,
        dynamic_hq,
        tensors,
    });
    if config.n_experts > 0 && n_layers > n_dense_lead {
        let ex_inter = (config.expert_intermediate_size / tp).max(1);
        let n_exp = config.n_experts;
        let mut avg_probs = vec![0.0f64; n_exp];
        let mut prob_layers = 0usize;
        if let Some(im) = imatrix {
            for l in n_dense_lead..n_layers {
                if let Some(lp) = im
                    .expert_router_probs(&format!("blk.{l}.ffn_gate_exps.weight"), n_exp)
                    .or_else(|| {
                        im.expert_router_probs(&format!("blk.{l}.ffn_up_exps.weight"), n_exp)
                    })
                {
                    for (dst, &p) in avg_probs.iter_mut().zip(lp.iter()) {
                        *dst += p;
                    }
                    prob_layers += 1;
                }
            }
        }
        let (router_probs, router_source) = if prob_layers > 0 {
            let inv = 1.0 / (prob_layers as f64);
            for p in &mut avg_probs {
                *p *= inv;
            }
            (avg_probs, "imatrix")
        } else {
            let zipf: Vec<f64> = (0..n_exp)
                .map(|e| 1.0 / ((e + 1) as f64).powf(0.85))
                .collect();
            (zipf, "zipf-prior")
        };
        let moe_uma_budget = plan.weights_bytes.min(budget_bytes_per_node) / 2;
        let exp_plan = dubu_core::core::solve_expert_mixed_precision_plan(
            ex_inter,
            h,
            &router_probs,
            moe_uma_budget.max(1),
            DType::DQ4,
            DType::DQ3,
            DType::DQ2,
        );
        let hot_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ4)
            .count();
        let mid_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ3)
            .count();
        let cold_cnt = exp_plan
            .entries
            .iter()
            .filter(|e| e.dtype == DType::DQ2)
            .count();
        plan.advisories.push(format!(
            "MoE mixed-precision plan (4.25/3.25/2.25 bpw across {n_exp} experts, router={router_source}): hot(DQ4)={hot_cnt}, warm(DQ3)={mid_cnt}, cold_ssd(DQ2)={cold_cnt}, avg={:.2} bpw, uma_mass={:.1}%",
            exp_plan.average_bpw,
            exp_plan.router_mass_in_uma * 100.0,
        ));
    }
    Ok(plan)
}
