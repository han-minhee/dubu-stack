use anyhow::Result;
use dubu_core::{
    BudgetPlanInput, BudgetQuantPlan, DType, DeviceProfile, ImatrixTable, TensorPlanSpec,
    WorkloadClass, classify_tensor_role, exact_matrix_bytes, solve_budget_quant_plan,
};
use dubu_kv::KvDType;
use dubu_models::{ModelArch, ModelConfig};

#[allow(unused_imports)]
use super::encode::*;
#[allow(unused_imports)]
use super::gguf::*;
#[allow(unused_imports)]
use super::hf::*;
#[allow(unused_imports)]
use super::recipe::*;
#[allow(unused_imports)]
use super::safetensors::*;
#[allow(unused_imports)]
use super::*;

pub(super) fn est_matrix_bytes(rows: usize, cols: usize, dt: DType) -> usize {
    match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = dubu_core::repack::q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::DQ4 => {
            let pr = rows.div_ceil(4) * 4;
            let bpr = cols / 32;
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

pub(super) fn print_analysis(config: &ModelConfig, tp: usize, recipe: QuantRecipe) {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let vocab_tp = config.vocab_size / tp;

    let emb_dt = recipe.tensor_dtype("token_embd.weight", None);
    let out_dt = recipe.tensor_dtype("output.weight", None);
    let attn_dt = recipe.tensor_dtype("blk.0.attn_q.weight", Some(0));
    let dense_dt = recipe.tensor_dtype("blk.0.ffn_gate.weight", Some(0));
    let ik_dt = recipe.tensor_dtype("blk.0.indexer.q_proj.weight", Some(0));

    let emb_bytes = est_matrix_bytes(vocab_tp, h, emb_dt);
    let out_bytes = est_matrix_bytes(vocab_tp, h, out_dt);
    if config.arch == ModelArch::Qwen4 {
        let q4 = &config.frontier.qwen4;
        let ple_rows: usize = q4.ple_vocab_sizes.iter().map(|&v| v as usize).sum();
        let ple_dt = recipe.tensor_dtype("per_layer_token_embd.weight", None);
        let host_ple_bytes = if ple_rows > 0 {
            est_matrix_bytes(ple_rows, 128, ple_dt)
        } else {
            // Standard Qwen4-35B-A3B PLE (~20.5B parameters)
            est_matrix_bytes(20_500_000_000 / 128, 128, ple_dt)
        };
        let mut q4_attn = 0usize;
        let mut q4_moe = 0usize;
        let mut q4_shared = 0usize;
        let ssm_k_dim = q4.ssm_k_heads * q4.ssm_d_k;
        let ssm_v_dim = q4.ssm_v_heads * q4.ssm_d_v;
        for l in 0..config.n_layers {
            if q4.is_recurrent_layer(l) {
                q4_attn += est_matrix_bytes((ssm_k_dim * 2 + ssm_v_dim * 2) / tp, h, attn_dt)
                    + est_matrix_bytes(h, ssm_v_dim / tp, attn_dt);
            } else {
                q4_attn += est_matrix_bytes(q_dim * 2 / tp, h, attn_dt)
                    + est_matrix_bytes(kv_dim / tp, h, attn_dt) * 2
                    + est_matrix_bytes(h, q_dim / tp, attn_dt);
            }
            let gate_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_exps.weight"), Some(l));
            let up_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_up_exps.weight"), Some(l));
            let down_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_down_exps.weight"), Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            q4_moe += config.n_experts
                * (est_matrix_bytes(ex_inter, h, gate_dt)
                    + est_matrix_bytes(ex_inter, h, up_dt)
                    + est_matrix_bytes(h, ex_inter, down_dt));
            let sh = config.frontier.shared_intermediate_size / tp;
            q4_shared += est_matrix_bytes(sh, h, dense_dt) * 2 + est_matrix_bytes(h, sh, dense_dt);
        }
        let weights_total = emb_bytes + out_bytes + q4_attn + q4_moe + q4_shared;
        println!(
            "=== UMA Qwen4 Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (attn={:.2}, shared={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            q4_attn as f64 / gib,
            q4_shared as f64 / gib,
            q4_moe as f64 / gib
        );
        println!(
            "  Host/SSD PLE ({:<6})  : ~{:.2} GiB (SSD-offloaded via HostEmbeddingTable)",
            ple_dt.name(),
            host_ple_bytes as f64 / gib
        );
        println!(
            "  Est total system+VRAM  : ~{:.2} GiB",
            (weights_total + host_ple_bytes) as f64 / gib
        );
        return;
    }
    if config.arch == ModelArch::NemoChonk {
        let nc = &config.frontier.nemochonk;
        let mut attn_b = 0usize;
        let mut ffn_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = (h + nc.hc_mult) * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let nh_ssm_tp = (nc.ssm_n_heads / tp).max(1);
        for l in 0..config.n_layers {
            let pfx = format!("blk.{l}");
            f32_b += (h + nc.hc_mult * 2 + nc.hc_mult * nc.hc_mult) * 4;
            let is_gdp = nc.is_gdp.get(l).copied().unwrap_or(false);
            if is_gdp {
                let d_l = nh_ssm_tp * nc.ssm_d_k;
                let v_l = nh_ssm_tp * nc.ssm_d_v;
                let r = nc.ssm_r_steps;
                let ch_l = d_l + r * (d_l + v_l);
                let q_dt = recipe.tensor_dtype(&format!("{pfx}.attn_q.weight"), Some(l));
                let k_dt = recipe.tensor_dtype(&format!("{pfx}.attn_k.weight"), Some(l));
                let v_dt = recipe.tensor_dtype(&format!("{pfx}.attn_v.weight"), Some(l));
                let g_dt = recipe.tensor_dtype(&format!("{pfx}.attn_gate.weight"), Some(l));
                let o_dt = recipe.tensor_dtype(&format!("{pfx}.attn_output.weight"), Some(l));
                let a_dt = recipe.tensor_dtype(&format!("{pfx}.ssm_alpha.weight"), Some(l));
                let b_dt = recipe.tensor_dtype(&format!("{pfx}.ssm_beta.weight"), Some(l));
                attn_b += est_matrix_bytes(d_l, h, q_dt)
                    + est_matrix_bytes(r * d_l, h, k_dt)
                    + est_matrix_bytes(r * v_l, h, v_dt)
                    + est_matrix_bytes(v_l, h, g_dt)
                    + est_matrix_bytes(h, v_l, o_dt)
                    + est_matrix_bytes(nh_ssm_tp, h, a_dt)
                    + est_matrix_bytes(r * nh_ssm_tp, h, b_dt);
                f32_b += (ch_l * nc.ssm_conv_kernel + nh_ssm_tp * 2 + v_l) * 4;
            } else {
                let q_dt = recipe.tensor_dtype(&format!("{pfx}.attn_q.weight"), Some(l));
                let k_dt = recipe.tensor_dtype(&format!("{pfx}.attn_k.weight"), Some(l));
                let v_dt = recipe.tensor_dtype(&format!("{pfx}.attn_v.weight"), Some(l));
                let o_dt = recipe.tensor_dtype(&format!("{pfx}.attn_output.weight"), Some(l));
                let iq_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.attn_q_b.weight"), Some(l));
                let ik_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.attn_k.weight"), Some(l));
                let ip_dt = recipe.tensor_dtype(&format!("{pfx}.indexer.proj.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * config.head_dim, h, q_dt)
                    + est_matrix_bytes(config.head_dim, h, k_dt)
                    + est_matrix_bytes(config.head_dim, h, v_dt)
                    + est_matrix_bytes(h, nh_tp * config.head_dim, o_dt)
                    + est_matrix_bytes(nc.indexer_n_heads * nc.indexer_head_dim, h, iq_dt)
                    + est_matrix_bytes(nc.indexer_head_dim, h, ik_dt)
                    + est_matrix_bytes(nc.indexer_n_heads, h, ip_dt);
                f32_b += (h * 2 + nc.indexer_head_dim * 2) * 4;
            }
            let n_ff = nc.layer_ffn_len.get(l).copied().unwrap_or(0);
            let n_ff_exp = nc.layer_expert_ffn_len.get(l).copied().unwrap_or(0);
            if n_ff > 0 || n_ff_exp > 0 {
                f32_b += (h + nc.hc_mult * 2 + nc.hc_mult * nc.hc_mult) * 4;
                if n_ff_exp == 0 {
                    let inter = (n_ff / tp).max(1);
                    let u_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up.weight"), Some(l));
                    let d_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down.weight"), Some(l));
                    ffn_b += est_matrix_bytes(inter, h, u_dt) + est_matrix_bytes(h, inter, d_dt);
                } else {
                    let lat = nc.moe_latent_size;
                    let ex_inter = (n_ff_exp / tp).max(1);
                    let sh_u_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_up_shexp.weight"), Some(l));
                    let sh_d_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_down_shexp.weight"), Some(l));
                    let ld_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_latent_down.weight"), Some(l));
                    let lu_dt =
                        recipe.tensor_dtype(&format!("{pfx}.ffn_latent_up.weight"), Some(l));
                    let u_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up_exps.weight"), Some(l));
                    let d_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down_exps.weight"), Some(l));
                    ffn_b += est_matrix_bytes(ex_inter, h, sh_u_dt)
                        + est_matrix_bytes(h, ex_inter, sh_d_dt)
                        + est_matrix_bytes(lat, h, ld_dt)
                        + est_matrix_bytes(h, lat, lu_dt);
                    moe_b += config.n_experts
                        * (est_matrix_bytes(ex_inter, lat, u_dt)
                            + est_matrix_bytes(lat, ex_inter, d_dt));
                    f32_b += (nc.hc_mult + h + config.n_experts * h + config.n_experts + lat) * 4;
                }
            }
        }
        let weights_total = emb_bytes + out_bytes + attn_b + ffn_b + moe_b + f32_b;
        println!(
            "=== UMA NemoChonk Quantization Analysis (tp={tp}, recipe={}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            emb_bytes as f64 / gib,
            out_bytes as f64 / gib,
            attn_b as f64 / gib,
            ffn_b as f64 / gib,
            moe_b as f64 / gib,
            f32_b as f64 / gib,
        );
        return;
    }
    if config.arch == ModelArch::Ernie55 {
        let e55 = &config.frontier.ernie55;
        let mut attn_b = 0usize;
        let mut idx_b = 0usize;
        let mut dense_sh_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = h * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (e55.o_groups / tp).max(1);
        let hpg = (config.n_heads / e55.o_groups.max(1)).max(1);
        let rot_dim = config.frontier.rope_dim.max(1);
        let qk_nope = e55.mla_qk_head_dim.saturating_sub(rot_dim);
        let hc = e55.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        let hc_fn_dt = recipe.tensor_dtype("output_hc_fn.weight", None);
        attn_b += est_matrix_bytes(hc, hc * h, hc_fn_dt);
        f32_b += (hc + 1) * 4;
        for l in 0..config.n_layers {
            let qa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_q_a.weight"), Some(l));
            let qb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_q_b.weight"), Some(l));
            let gate_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_gate.weight"), Some(l));
            let hc_dt = recipe.tensor_dtype(&format!("blk.{l}.hc_attn_fn.weight"), Some(l));
            attn_b += est_matrix_bytes(hc_mix, hc * h, hc_dt) * 2
                + est_matrix_bytes(e55.q_lora_rank, h, qa_dt);
            f32_b +=
                (h * 2 + e55.q_lora_rank + nh_tp + config.n_heads * nh_tp + (hc_mix + 3) * 2) * 4;
            let ratio = e55.compress_ratios.get(l).copied().unwrap_or(128);
            if ratio != 0 {
                let kv_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_kv.weight"), Some(l));
                let oa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output_a.weight"), Some(l));
                let ob_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output_b.weight"), Some(l));
                let ckv_dt =
                    recipe.tensor_dtype(&format!("blk.{l}.attn_compressor_kv.weight"), Some(l));
                let cg_dt =
                    recipe.tensor_dtype(&format!("blk.{l}.attn_compressor_gate.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * e55.hca_head_dim, e55.q_lora_rank, qb_dt)
                    + est_matrix_bytes(o_grp_tp * e55.o_lora_rank, e55.q_lora_rank, gate_dt)
                    + est_matrix_bytes(e55.hca_head_dim, h, kv_dt)
                    + o_grp_tp * est_matrix_bytes(e55.o_lora_rank, hpg * e55.hca_head_dim, oa_dt)
                    + est_matrix_bytes(h, o_grp_tp * e55.o_lora_rank, ob_dt);
                idx_b += est_matrix_bytes(e55.hca_head_dim, h, ckv_dt)
                    + est_matrix_bytes(e55.hca_head_dim, h, cg_dt);
                f32_b += (e55.hca_head_dim * 2 + ratio * e55.hca_head_dim) * 4;
            } else {
                let mqa_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_kv_a_mqa.weight"), Some(l));
                let kb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_k_b.weight"), Some(l));
                let vb_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_v_b.weight"), Some(l));
                let wo_dt = recipe.tensor_dtype(&format!("blk.{l}.attn_output.weight"), Some(l));
                let ik_dt_e =
                    recipe.tensor_dtype(&format!("blk.{l}.indexer.attn_k.weight"), Some(l));
                let iq_dt_e =
                    recipe.tensor_dtype(&format!("blk.{l}.indexer.attn_q_b.weight"), Some(l));
                let ip_dt_e = recipe.tensor_dtype(&format!("blk.{l}.indexer.proj.weight"), Some(l));
                attn_b += est_matrix_bytes(nh_tp * e55.mla_qk_head_dim, e55.q_lora_rank, qb_dt)
                    + est_matrix_bytes(nh_tp * e55.mla_v_head_dim, e55.q_lora_rank, gate_dt)
                    + est_matrix_bytes(e55.kv_lora_rank + rot_dim, h, mqa_dt)
                    + nh_tp * est_matrix_bytes(e55.kv_lora_rank, qk_nope, kb_dt)
                    + nh_tp * est_matrix_bytes(e55.mla_v_head_dim, e55.kv_lora_rank, vb_dt)
                    + est_matrix_bytes(h, nh_tp * e55.mla_v_head_dim, wo_dt);
                idx_b += est_matrix_bytes(e55.indexer_head_dim, h, ik_dt_e)
                    + est_matrix_bytes(
                        e55.indexer_n_heads * e55.indexer_head_dim,
                        e55.q_lora_rank,
                        iq_dt_e,
                    )
                    + est_matrix_bytes(e55.indexer_n_heads, h, ip_dt_e);
                f32_b += (e55.kv_lora_rank + e55.indexer_head_dim * 2) * 4;
            }
            if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
                let inter = (config.intermediate_size / tp).max(1);
                dense_sh_b +=
                    est_matrix_bytes(inter, h, dense_dt) * 2 + est_matrix_bytes(h, inter, dense_dt);
            } else {
                let r_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_routed_down.weight"), Some(l));
                let sh_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_shexp.weight"), Some(l));
                let gu_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_gate_exps.weight"), Some(l));
                let dn_dt = recipe.tensor_dtype(&format!("blk.{l}.ffn_down_exps.weight"), Some(l));
                let lat = e55.expert_latent_size.max(1);
                let sh = config.frontier.shared_intermediate_size;
                let ex_inter = (config.expert_intermediate_size / tp).max(1);
                dense_sh_b += est_matrix_bytes(lat, h, r_dt)
                    + est_matrix_bytes(h, lat, r_dt)
                    + if sh > 0 {
                        est_matrix_bytes(sh, h, sh_dt) * 2 + est_matrix_bytes(h, sh, sh_dt)
                    } else {
                        0
                    };
                moe_b += config.n_experts
                    * (est_matrix_bytes(ex_inter, lat, gu_dt) * 2
                        + est_matrix_bytes(lat, ex_inter, dn_dt));
                f32_b += (2 * config.n_experts * h + config.n_experts * 2 + lat) * 4;
            }
        }
        let weights_total = emb_bytes + out_bytes + attn_b + idx_b + dense_sh_b + moe_b + f32_b;
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len;
        let kv_f16 = config
            .kv_cache_config(&profile, ctx, KvDType::F16)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA ERNIE 5.5 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  weights total / node   : {:.2} GiB (emb={:.2}, out={:.2}, attn={:.2}, idx/comp={:.2}, dense+sh+lat={:.2}, moe={:.2}, f32={:.2})",
            weights_total as f64 / gib,
            emb_bytes as f64 / gib,
            out_bytes as f64 / gib,
            attn_b as f64 / gib,
            idx_b as f64 / gib,
            dense_sh_b as f64 / gib,
            moe_b as f64 / gib,
            f32_b as f64 / gib,
        );
        println!(
            "  KV_F16 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_f16 as f64 / gib
        );
        println!(
            "  TOTAL PER NODE         : {:.2} GiB",
            (weights_total + kv_f16) as f64 / gib + 1.5
        );
        return;
    }
    if config.arch == ModelArch::DeepSeekV41 {
        let ds = &config.frontier.deepseek41;
        let rep_emb = est_matrix_bytes(config.vocab_size, h, emb_dt);
        let rep_out = if config.tie_word_embeddings {
            0
        } else {
            est_matrix_bytes(config.vocab_size, h, out_dt)
        };
        let mut attn_b = 0usize;
        let mut idx_b = 0usize;
        let mut sh_b = 0usize;
        let mut moe_b = 0usize;
        let mut f32_b = h * 4;
        let nh_tp = (config.n_heads / tp).max(1);
        let o_grp_tp = (ds.o_groups.max(1) / tp).max(1);
        let hpg = (config.n_heads / ds.o_groups.max(1)).max(1);
        let hc = ds.hc_mult.max(1);
        let hc_mix = (2 + hc) * hc;
        for l in 0..config.n_layers {
            let pfx = format!("blk.{l}");
            attn_b += est_matrix_bytes(
                ds.q_lora_rank,
                h,
                recipe.tensor_dtype(&format!("{pfx}.attn_q_a.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                nh_tp * config.head_dim,
                ds.q_lora_rank,
                recipe.tensor_dtype(&format!("{pfx}.attn_q_b.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                config.head_dim,
                h,
                recipe.tensor_dtype(&format!("{pfx}.attn_kv.weight"), Some(l)),
            );
            attn_b += o_grp_tp
                * est_matrix_bytes(
                    ds.o_group_rank,
                    hpg * config.head_dim,
                    recipe.tensor_dtype(&format!("{pfx}.attn_out_a.0.weight"), Some(l)),
                );
            attn_b += est_matrix_bytes(
                h,
                o_grp_tp * ds.o_group_rank,
                recipe.tensor_dtype(&format!("{pfx}.attn_out_b.weight"), Some(l)),
            );
            attn_b += est_matrix_bytes(
                hc_mix,
                hc * h,
                recipe.tensor_dtype(&format!("{pfx}.hc_attn_fn.weight"), Some(l)),
            ) * 2;
            let ratio = ds.csa2_compress_ratios.get(l).copied().unwrap_or(0);
            if ratio > 0 {
                let comp_src = ds.csa2_comp_src.get(l).copied().unwrap_or(-1);
                if comp_src < 0 || comp_src as usize == l {
                    idx_b += est_matrix_bytes(config.head_dim, h, DType::Q8_0)
                        + est_matrix_bytes(config.head_dim, h, DType::Q8_0)
                        + est_matrix_bytes(ds.csa2_indexer_dim, config.head_dim, DType::Q8_0);
                }
                idx_b += est_matrix_bytes(
                    ds.csa2_indexer_heads * ds.csa2_indexer_dim,
                    ds.q_lora_rank,
                    DType::Q8_0,
                ) + est_matrix_bytes(ds.csa2_indexer_heads, h, DType::Q8_0);
            }
            if ds.engram_layers.contains(&l) {
                idx_b += est_matrix_bytes((hc + 1) * h, 6144, DType::Q8_0);
            }
            let gate_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_gate_exps.weight"), Some(l));
            let up_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_up_exps.weight"), Some(l));
            let down_dt = recipe.tensor_dtype(&format!("{pfx}.ffn_down_exps.weight"), Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            moe_b += config.n_experts
                * (est_matrix_bytes(ex_inter, h, gate_dt)
                    + est_matrix_bytes(ex_inter, h, up_dt)
                    + est_matrix_bytes(h, ex_inter, down_dt));
            if config.frontier.has_shared_expert {
                let sh = config.frontier.shared_intermediate_size / tp;
                sh_b +=
                    est_matrix_bytes(sh, h, DType::Q8_0) * 2 + est_matrix_bytes(h, sh, DType::Q8_0);
            }
            f32_b += (h * 2 + config.n_experts * 2 + hc_mix * 2) * 4;
        }
        let weights_total = rep_emb + rep_out + attn_b + idx_b + sh_b + moe_b + f32_b;
        let engram_rows: usize = ds.engram_num_embeddings.iter().sum();
        let ssd_engram_b = engram_rows * (256 + 8);
        let profile = DeviceProfile::detect("generic", "cpu", 64, 32768, true, true);
        let ctx = config.max_context_len.min(32_768);
        let kv_q8 = config
            .kv_cache_config_dist(&profile, ctx, KvDType::Q8, None)
            .map_or(0, |c| c.total_bytes() as usize);
        println!(
            "=== UMA DeepSeek-V4.1 Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
            recipe.name()
        );
        println!(
            "  GPU weights / node     : {:.2} GiB (emb+out={:.2}, attn={:.2}, idx/eg={:.2}, sh={:.2}, moe={:.2})",
            weights_total as f64 / gib,
            (rep_emb + rep_out) as f64 / gib,
            attn_b as f64 / gib,
            idx_b as f64 / gib,
            sh_b as f64 / gib,
            moe_b as f64 / gib,
        );
        println!(
            "  SSD Engram (F8_E8M0)   : {:.2} GiB (engram.dubu, offloaded)",
            ssd_engram_b as f64 / gib
        );
        println!(
            "  KV_Q8 @ ctx={ctx:<7}   : {:.2} GiB / node",
            kv_q8 as f64 / gib
        );
        println!(
            "  TOTAL RESIDENT / NODE  : {:.2} GiB",
            (weights_total + kv_q8) as f64 / gib
        );
        return;
    }

    let mut attn_bytes = 0usize;
    let mut dense_bytes = 0usize;
    let mut moe_bytes = 0usize;
    let mut indexer_bytes = 0usize;
    let mut norm_router_bytes = h * 4; // output_norm

    let is_inkling = matches!(config.arch, ModelArch::Inkling2 | ModelArch::Inkling2Loop);
    let ink = &config.frontier.inkling2;

    for l in 0..config.n_layers {
        let q_dt = recipe.tensor_dtype("blk.0.attn_q.weight", Some(l));
        let k_dt = recipe.tensor_dtype("blk.0.attn_k.weight", Some(l));
        let o_dt = recipe.tensor_dtype("blk.0.attn_output.weight", Some(l));
        let sh_dt = recipe.tensor_dtype("blk.0.ffn_gate_shexp.weight", Some(l));
        let d_dt = recipe.tensor_dtype("blk.0.ffn_gate.weight", Some(l));
        attn_bytes += est_matrix_bytes(q_dim / tp, h, q_dt)
            + est_matrix_bytes(kv_dim / tp, h, k_dt) * 2
            + est_matrix_bytes(h, q_dim / tp, o_dt);
        if is_inkling {
            let is_swa = config
                .frontier
                .sliding_window_pattern
                .get(l)
                .copied()
                .unwrap_or(false);
            let k_conv = ink.shortconv_kernel.max(2);
            let gate_dt = recipe.tensor_dtype("blk.0.attn_gate.weight", Some(l));
            let rel_dt = recipe.tensor_dtype("blk.0.attn_rel.weight", Some(l));
            let sink_dt = recipe.tensor_dtype("blk.0.attn_sink_proj.weight", Some(l));
            attn_bytes += est_matrix_bytes(q_dim / tp, h, gate_dt)
                + est_matrix_bytes((config.n_heads / tp).max(1) * ink.n_rel, h, rel_dt)
                + est_matrix_bytes((config.n_heads / tp).max(1), h, sink_dt);
            if !is_swa {
                let kc_dt = recipe.tensor_dtype("blk.0.attn_k_conv_proj.weight", Some(l));
                attn_bytes +=
                    est_matrix_bytes((config.n_kv_heads / tp).max(1) * k_conv, h, kc_dt) * 2;
                norm_router_bytes += h * 4 * 3;
            } else {
                norm_router_bytes += h * 4;
            }
            norm_router_bytes += (kv_dim / tp) * k_conv * 4 * 2
                + h * k_conv * 4 * 2
                + ink.rel_extent * ink.n_rel * 4
                + h * 4 * (if is_swa { 2 } else { 4 });
        } else {
            norm_router_bytes += h * 4 * 2 + config.head_dim * 4 * 2;
        }
        if config.frontier.minimax_m3.msa_indexer_dim > 0 {
            let ik_d = config.frontier.minimax_m3.msa_indexer_dim;
            let ik_h = config.frontier.minimax_m3.msa_indexer_heads;
            let iq_rows = if tp > 1 && ik_h.is_multiple_of(tp) {
                (ik_h / tp) * ik_d
            } else {
                ik_h * ik_d
            };
            indexer_bytes += est_matrix_bytes(iq_rows, h, ik_dt) + est_matrix_bytes(ik_d, h, ik_dt);
            norm_router_bytes += ik_d * 4 * 2;
        }
        if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
            let inter = config.intermediate_size / tp;
            dense_bytes += est_matrix_bytes(inter, h, d_dt) * 2 + est_matrix_bytes(h, inter, d_dt);
        } else {
            let sh = config.frontier.shared_intermediate_size / tp;
            if sh > 0 {
                dense_bytes += est_matrix_bytes(sh, h, sh_dt) * 2 + est_matrix_bytes(h, sh, sh_dt);
            }
            let gu_dt = recipe.tensor_dtype("blk.x.ffn_gate_exps.weight", Some(l));
            let dn_dt = recipe.tensor_dtype("blk.x.ffn_down_exps.weight", Some(l));
            let ex_inter = config.expert_intermediate_size / tp;
            let per_exp =
                est_matrix_bytes(ex_inter, h, gu_dt) * 2 + est_matrix_bytes(h, ex_inter, dn_dt);
            moe_bytes += per_exp * config.n_experts;
            norm_router_bytes += config.n_experts * h * 4 + config.n_experts * 4;
        }
    }

    let weights_total = emb_bytes
        + out_bytes
        + attn_bytes
        + dense_bytes
        + moe_bytes
        + indexer_bytes
        + norm_router_bytes;
    let kv_bytes_for = |n_ctx: usize| -> (usize, usize) {
        if is_inkling {
            let local_nkv = (config.n_kv_heads / tp).max(1);
            let n_swa = config
                .frontier
                .sliding_window_pattern
                .iter()
                .filter(|&&b| b)
                .count()
                .min(config.n_layers);
            let n_full = config.n_layers.saturating_sub(n_swa);
            let swa_toks = n_ctx.min(config.frontier.sliding_window.max(1));
            let kv_tokens = n_swa * swa_toks + n_full * n_ctx;
            let row_bytes = local_nkv * config.head_dim * 2 * 34 / 32;
            (kv_tokens * row_bytes, 0)
        } else {
            let kv = config.n_layers * n_ctx * (config.n_kv_heads / tp).max(1) * 2 * 68;
            let ik = if config.frontier.minimax_m3.msa_indexer_dim > 0 {
                config.n_layers * n_ctx * 68
            } else {
                0
            };
            (kv, ik)
        }
    };
    let ctx = config.max_context_len;
    let (kv_bytes_ctx, ik_bytes_ctx) = kv_bytes_for(ctx);
    let scratch_rdma_bytes = (1.5 * gib) as usize;
    let total_node = weights_total + kv_bytes_ctx + ik_bytes_ctx + scratch_rdma_bytes;

    println!(
        "=== UMA Quantization Analysis (tp={tp}, recipe={}, ctx={ctx}) ===",
        recipe.name()
    );
    println!(
        "  token_embd ({:<10}): {:.2} GiB / node",
        emb_dt.name(),
        emb_bytes as f64 / gib
    );
    println!(
        "  lm_head    ({:<10}): {:.2} GiB / node",
        out_dt.name(),
        out_bytes as f64 / gib
    );
    println!(
        "  attention  ({:<10}): {:.2} GiB / node",
        attn_dt.name(),
        attn_bytes as f64 / gib
    );
    println!(
        "  indexer    ({:<10}): {:.2} GiB / node",
        ik_dt.name(),
        indexer_bytes as f64 / gib
    );
    println!(
        "  dense+sh   ({:<10}): {:.2} GiB / node",
        dense_dt.name(),
        dense_bytes as f64 / gib
    );
    println!(
        "  routed moe             : {:.2} GiB / node",
        moe_bytes as f64 / gib
    );
    println!(
        "  norms+router (f32)     : {:.2} GiB / node",
        norm_router_bytes as f64 / gib
    );
    println!("  -------------------------------------------");
    println!(
        "  weights total / node   : {:.2} GiB",
        weights_total as f64 / gib
    );
    let kv_label = if is_inkling { "KV_Q8" } else { "KV_Q4" };
    println!(
        "  {kv_label} @ ctx={ctx:<7}: {:.2} GiB / node",
        kv_bytes_ctx as f64 / gib
    );
    println!(
        "  IK_Q4 @ ctx={ctx:<7}  : {:.2} GiB / node",
        ik_bytes_ctx as f64 / gib
    );
    println!(
        "  scratch + RDMA est     : {:.2} GiB / node",
        scratch_rdma_bytes as f64 / gib
    );
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        total_node as f64 / gib
    );
    if ctx >= 262_144 {
        let (kv256, ik256) = kv_bytes_for(262_144);
        println!(
            "  @ 256K ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv256 + ik256 + scratch_rdma_bytes) as f64 / gib,
            (kv256 + ik256) as f64 / gib
        );
    }
    if ctx >= 1_048_576 {
        let (kv1m, ik1m) = kv_bytes_for(1_048_576);
        println!(
            "  @ 1M   ctx total/node  : {:.2} GiB (KV+IK {:.2} GiB)",
            (weights_total + kv1m + ik1m + scratch_rdma_bytes) as f64 / gib,
            (kv1m + ik1m) as f64 / gib
        );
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
        tensors.push(TensorPlanSpec::new(name, role, rows, cols, count, sb));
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
                dubu_core::TensorRole::TokenEmbedding,
                hy.kv_lora_rank,
                qk_nope,
                local_nh,
                boost(&kb_name, qk_nope, local_nh),
            ));
            let vb_name = format!("blk.{l}.attn_v_b.weight");
            pinned_hy4_specs.push(TensorPlanSpec::new(
                vb_name.clone(),
                dubu_core::TensorRole::TokenEmbedding,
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
        ModelArch::Inkling2 | ModelArch::Inkling2Loop | ModelArch::Ernie55
    ) {
        kv_q8_single
    } else {
        tp_cfg
            .kv_cache_config(&profile, eff_ctx, KvDType::Q4)
            .map_or(kv_q8_single, |c| c.total_bytes())
    };

    let batch_mult = batch.max(1) as u64;
    let budget_bytes_per_node = (budget_gb.max(0.5) * 1024.0 * 1024.0 * 1024.0) as u64;
    let topo = dubu_core::MemoryTopology::detect();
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
        tensors,
    });
    if config.n_experts > 0 && n_layers > n_dense_lead {
        let ex_inter = (config.expert_intermediate_size / tp).max(1);
        let n_exp = config.n_experts;
        let router_probs: Vec<f64> = (0..n_exp)
            .map(|e| {
                let imp_boost = imatrix.map_or(1.0, |im| {
                    im.tensor_sensitivity_boost(
                        &format!("blk.{n_dense_lead}.ffn_gate_exps.weight"),
                        h,
                        n_exp,
                    )
                });
                let prior = 1.0 / ((e + 1) as f64).powf(0.85);
                prior * imp_boost
            })
            .collect();
        let moe_uma_budget = plan.weights_bytes.min(budget_bytes_per_node) / 2;
        let exp_plan = dubu_core::solve_expert_mixed_precision_plan(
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
            "MoE mixed-precision plan (4.25/3.25/2.25 bpw across {n_exp} experts): hot(DQ4)={hot_cnt}, warm(DQ3)={mid_cnt}, cold_ssd(DQ2)={cold_cnt}, avg={:.2} bpw, uma_mass={:.1}%",
            exp_plan.average_bpw,
            exp_plan.router_mass_in_uma * 100.0,
        ));
    }
    Ok(plan)
}

pub(super) fn print_budget_analysis(plan: &BudgetQuantPlan, tp: usize) {
    let gib = 1024.0 * 1024.0 * 1024.0;
    println!(
        "=== Budget-Constrained Quantization Plan (tp={tp}, workload={}, fits={}) ===",
        plan.workload.as_str(),
        plan.fits
    );
    if plan.reserve_bytes == 0 {
        println!(
            "  hard roof / node       : {:.2} GiB (scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    } else {
        println!(
            "  hard roof / node       : {:.2} GiB (reserve {:.2} GiB, scratch {:.2} GiB)",
            plan.budget_bytes as f64 / gib,
            plan.reserve_bytes as f64 / gib,
            plan.scratch_bytes as f64 / gib,
        );
    }
    println!(
        "  weights total / node   : {:.2} GiB ({:.2} bpw, {:.1}% protected high-prec)",
        plan.weights_bytes as f64 / gib,
        plan.effective_bpw,
        plan.protected_param_fraction * 100.0,
    );
    println!(
        "  KV cache ({:<5})       : {:.2} GiB / node (eviction_preferred={})",
        plan.kv.dtype_name,
        plan.kv.bytes_per_node as f64 / gib,
        plan.kv.eviction_preferred,
    );
    println!("  KV rationale           : {}", plan.kv.rationale);
    println!(
        "  TOTAL PER NODE         : {:.2} GiB",
        plan.total_bytes as f64 / gib
    );
    if !plan.dtype_param_counts.is_empty() {
        let total_p = plan.total_params.max(1) as f64;
        let summary: Vec<String> = plan
            .dtype_param_counts
            .iter()
            .map(|(dt, p)| format!("{dt}={:.1}%", (*p as f64 / total_p) * 100.0))
            .collect();
        println!("  dtype distribution     : {}", summary.join(", "));
    }
    for adv in &plan.advisories {
        println!("  [advisory] {adv}");
    }
}
