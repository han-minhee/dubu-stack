use super::{TensorRole, WorkloadClass};
use crate::core::dtype::DType;
use crate::core::repack::q8_0_row_strides;

/// Classify a GGUF/shard tensor name into its architectural sensitivity tier.
pub fn classify_tensor_role(
    name: &str,
    layer_idx: Option<usize>,
    n_layers: usize,
    n_layer_dense_lead: usize,
) -> TensorRole {
    if name.ends_with("_norm.weight")
        || name.ends_with(".bias")
        || name.ends_with("ffn_gate_inp.weight")
        || name.ends_with("ffn_gate_inp_shexp.weight")
        || name.ends_with("norm.weight")
        || name.ends_with("conv1d.weight")
        || name.ends_with("_res_query.weight")
        || name.ends_with(".attn_k_conv.weight")
        || name.ends_with(".attn_v_conv.weight")
        || name.ends_with(".attn_post_conv.weight")
        || name.ends_with(".ffn_post_conv.weight")
        || name.ends_with(".attn_rel_bias.weight")
        || name.ends_with(".attn_q_clip.weight")
        || name.ends_with(".attn_rel_clip.weight")
        || name.ends_with(".loop_msg_query.weight")
        || name.ends_with(".attn_b.weight")
        || name.ends_with(".attn_a_log.weight")
        || name.ends_with(".attn_dt_bias.weight")
        || name.ends_with(".attn_o_norm.weight")
        || name.ends_with(".attn_q_conv1d.weight")
        || name.ends_with(".attn_k_conv1d.weight")
        || name.ends_with(".attn_v_conv1d.weight")
        || name.ends_with(".indexer.attn_k_gate_ape.weight")
        || name.ends_with(".indexer.k_norm.bias")
        || name.ends_with(".ffn_gate_inp.bias")
        || name.ends_with(".ssm_a")
        || name.ends_with(".ssm_a.weight")
        || name.ends_with(".ssm_alpha.weight")
        || name.ends_with(".ssm_beta.weight")
        || name == "hc_head_read.weight"
        || name == "output_hc_fn.weight"
        || name == "hc_head_fn.weight"
        || name.ends_with(".hc_attn_fn.weight")
        || name.ends_with(".hc_ffn_fn.weight")
        || name.ends_with(".hc_attn_read.weight")
        || name.ends_with(".hc_attn_write.weight")
        || name.ends_with(".hc_attn_mix.weight")
        || name.ends_with(".hc_ffn_read.weight")
        || name.ends_with(".hc_ffn_write.weight")
        || name.ends_with(".hc_ffn_mix.weight")
        || name.ends_with(".hc_moe_read.weight")
        || name.ends_with(".scale")
        || name.ends_with(".attn_sinks.weight")
        || name.ends_with(".attn_vha.weight")
        || name.ends_with(".attn_compressor_ape.weight")
        || name.ends_with(".indexer_compressor_value.weight")
        || name.ends_with(".indexer_compressor_gate.weight")
        || name.ends_with(".indexer_compressor_ape.weight")
        || name.ends_with(".engram_gate.weight")
        || name.ends_with(".engram_kv_b.weight")
        || name.ends_with(".engram_lookup_norm.weight")
        || name.ends_with(".engram_pre_gamma.weight")
        || name.ends_with(".engram_hc_scale.weight")
        || name.ends_with(".exp_scale.weight")
        || name.ends_with("_base.weight")
        || name.ends_with("_scale.weight")
        || name.contains(".ssm_dt")
        || name.contains(".ssm_b")
        || name.contains(".ssm_c")
        || name.contains(".ssm_gate")
        || name.contains(".deltanet_")
    {
        return TensorRole::LockedF32;
    }
    if name == "output.weight" {
        return TensorRole::LmHead;
    }
    if name == "token_embd.weight"
        || name == "per_layer_token_embd.weight"
        || name == "per_layer_tok_embd.weight"
    {
        return TensorRole::TokenEmbedding;
    }
    if name.contains(".indexer.q_proj")
        || name.contains(".indexer.k_proj")
        || name.contains(".attn_indexer_q")
        || name.contains(".attn_indexer_k")
        || name.contains(".index_q_proj")
        || name.contains(".index_k_proj")
        || name.contains(".indexer.attn_k")
        || name.contains(".indexer.attn_k_gate")
        || name.contains(".indexer.attn_q_b")
        || name.contains(".indexer.proj")
        || name.contains(".indexer_attn_k")
        || name.contains(".indexer_attn_q_b")
        || name.contains(".indexer_proj")
        || name.contains(".attn_compressor_kv")
        || name.contains(".attn_compressor_gate")
        || name.contains(".attn_comp_wkv")
        || name.contains(".attn_comp_wgate")
        || name.contains(".engram_kv")
        || (name.contains(".indexer_compressor_") && !name.contains("_ape."))
    {
        return TensorRole::Indexer;
    }
    if name.contains(".attn_v.")
        || name.contains(".attn_output.")
        || name.contains(".attn_output_a")
        || name.contains(".attn_output_b")
        || name.contains(".attn_out_a")
        || name.contains(".attn_out_b")
        || name.contains(".attn_k.")
        || name.contains(".attn_k_b")
        || name.contains(".attn_v_b")
        || name.contains(".attn_kv.")
        || name.contains(".attn_kv_a_mqa")
        || name.contains(".attn_g.")
        || name.contains(".attn_gate.")
        || name.contains(".attn_rel.")
        || name.contains(".attn_sink_proj.")
        || name.contains(".attn_k_conv_proj.")
        || name.contains(".attn_v_conv_proj.")
        || name.contains(".ssm_out.")
        || name.contains(".linear_attn.out_proj.")
        || name.contains(".ple_key")
        || name.contains(".ple_value")
        || (name.contains(".hc_") && (name.contains("_up") || name.contains("_down")))
        || name.starts_with("output_hc_up")
        || name.starts_with("output_hc_down")
        || name.starts_with("hc_head_up")
        || name.starts_with("hc_head_down")
    {
        return TensorRole::AttnValueOrOutput;
    }
    if name.contains("_shexp.")
        || name.contains(".ffn_routed_down.")
        || name.contains(".ffn_routed_up.")
        || name.contains(".ffn_latent_down.")
        || name.contains(".ffn_latent_up.")
        || ((name.contains(".ffn_") && !name.contains("_exps."))
            && layer_idx.is_some_and(|l| l < n_layer_dense_lead))
    {
        return TensorRole::SharedExpertOrDenseLead;
    }
    let edge_head = (n_layers / 8).max(1);
    let edge_tail = (n_layers / 6).max(1);
    let is_edge =
        layer_idx.is_some_and(|l| l < edge_head || l >= n_layers.saturating_sub(edge_tail));
    if name.contains("ffn_down") || name.contains("ffn_down_exps") {
        if is_edge || layer_idx.is_some_and(|l| l.is_multiple_of(3)) {
            return TensorRole::SuperWeightDownProj;
        }
        return TensorRole::DownProj;
    }
    if name.contains(".attn_q.")
        || name.contains(".attn_q_a.")
        || name.contains(".attn_q_b.")
        || name.contains(".attn_f.")
        || name.contains(".attn_qkv.")
        || name.contains(".attn_qkv_gate.")
        || name.contains(".ssm_")
        || name.contains(".hc_")
        || name.starts_with("output_hc_")
        || name.starts_with("hc_head_")
        || name.contains(".nextn.eh_proj")
    {
        return TensorRole::AttnQuery;
    }
    if is_edge {
        return TensorRole::EdgeLayerFfn;
    }
    TensorRole::BulkFfnOrExpert
}
/// Exact packed `.dubu` byte footprint for a 2D matrix of shape `[rows, cols]`.
pub fn exact_matrix_bytes(rows: usize, cols: usize, dt: DType) -> u64 {
    let bytes = match dt {
        DType::F32 => rows * cols * 4,
        DType::BF16 | DType::F16 => rows * cols * 2,
        DType::Q8_0 => {
            let (qs_u32, sc_u32) = q8_0_row_strides(cols, false);
            rows * (qs_u32 + sc_u32) * 4
        }
        DType::DQ4 => {
            let rq = rows.div_ceil(4);
            let pr = rq * 4;
            let bpr = cols.div_ceil(32);
            (pr * bpr * 4 + rq * bpr) * 4
        }
        DType::DQ2 => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 8 + rq * bpr) * 4
        }
        DType::DQ2_64 => {
            let rq = rows.div_ceil(4);
            // Each 64-weight scale covers two packed 32-weight plane blocks, so the
            // plane block count must round to even (2 per padded 64-weight block).
            let bpr64 = cols.div_ceil(64);
            let bpr32 = bpr64 * 2;
            (rq * bpr32 * 8 + rq * bpr64) * 4
        }
        DType::DQ3 => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 12 + rq * bpr) * 4
        }
        DType::DQ3X => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 13 + rq * 4 * crate::core::rowquad::SPQ3_LDLQ_OUTLIERS_PER_ROW) * 4
        }
        DType::DQ4R => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 18) * 4
        }
        DType::DQ5 => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 20 + rq * bpr) * 4
        }
        DType::DQ6 => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 24 + rq * bpr) * 4
        }
        DType::DQ8 => {
            let rq = rows.div_ceil(4);
            let bpr = cols.div_ceil(32);
            (rq * bpr * 32 + rq * bpr) * 4
        }
        _ => dt.matrix_bytes(rows, cols).unwrap_or(rows * cols),
    };
    bytes as u64
}
pub(super) fn dtype_distortion(dt: DType) -> f64 {
    match dt {
        DType::F32 | DType::F16 | DType::BF16 => 0.0,
        DType::Q8_0 => 0.004,
        DType::DQ8 => 0.005,
        DType::DQ6 => 0.010,
        DType::DQ5 => 0.022,
        DType::DQ4 | DType::DQ4R => 0.055,
        DType::DQ3X => 0.160,
        DType::DQ3 => 0.240,
        DType::DQ2 => 1.200,
        DType::DQ2_64 => 1.350,
        _ => 0.500,
    }
}
/// Kumar et al. (ICLR 2025) & QiD scaling law PTQ degradation estimator:
/// `delta_PTQ(N_act, D, P_post) = C_T * (D^gamma_D / N_act^gamma_N) * exp(-P_post / gamma_post)`.
pub fn estimate_ptq_degradation(n_active_params: f64, d_tokens: f64, p_post_bpw: f64) -> f64 {
    let n = n_active_params.max(1e6);
    let d = d_tokens.max(1e9);
    let d_over_n = d / n;
    // Fitted scale constants matching exponential degradation blowup for D/N > 1000 below 4 bpw
    let c_t = 0.08;
    let gamma_d = 0.5316;
    let gamma_n = 0.45;
    let gamma_post = 1.25;
    c_t * (d.powf(gamma_d) / n.powf(gamma_n))
        * (-p_post_bpw / gamma_post).exp()
        * (1.0 + (d_over_n / 1000.0).min(10.0) * 0.2)
}
pub(super) fn role_sensitivity(role: TensorRole, workload: WorkloadClass) -> f64 {
    match role {
        TensorRole::LockedF32 => 1e6,
        TensorRole::LmHead => 12.0,
        TensorRole::Indexer => 9.0,
        TensorRole::AttnValueOrOutput => {
            if workload.is_precision_sensitive() {
                12.0
            } else {
                10.0
            }
        }
        TensorRole::SharedExpertOrDenseLead => 7.0,
        TensorRole::SuperWeightDownProj => 6.5,
        TensorRole::TokenEmbedding => 4.5,
        TensorRole::AttnQuery => 3.5,
        TensorRole::DownProj => 3.0,
        TensorRole::EdgeLayerFfn => 2.5,
        TensorRole::BulkFfnOrExpert => 1.0,
    }
}
pub(super) fn is_dtype_valid_for_shape(dt: DType, rows: usize, cols: usize) -> bool {
    match dt {
        DType::F32 | DType::BF16 | DType::F16 => true,
        DType::Q8_0 => cols.is_multiple_of(32),
        DType::DQ4
        | DType::DQ2
        | DType::DQ3
        | DType::DQ3X
        | DType::DQ4R
        | DType::DQ5
        | DType::DQ6
        | DType::DQ8 => rows >= 4 && cols.is_multiple_of(32),
        DType::DQ2_64 => rows >= 4 && cols.is_multiple_of(64),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{
        quantize_u2_i8, quantize_u2_i8_64, quantize_u3_sliced, quantize_u8_h, quantize_uprog24,
        quantize_uprog45, quantize_uprog46, quantize_ures24, quantize_uspq3_ldlq,
    };

    fn padded_weights(rows: usize, cols: usize) -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let v = ((i * 17 + 3) % 29) as f32 - 14.0;
                v * 0.01
            })
            .collect()
    }

    fn padded_cols(cols: usize, block: usize) -> usize {
        cols.div_ceil(block) * block
    }

    #[test]
    fn rowquad_exact_matrix_bytes_match_packed_sizes_on_non_multiple_columns() {
        let rows = 5usize;
        for &cols in &[33usize, 48, 65, 96] {
            let cols32 = padded_cols(cols, 32);
            let w32 = padded_weights(rows, cols32);
            let check = |dt: DType, actual_words: usize| {
                assert_eq!(
                    exact_matrix_bytes(rows, cols, dt),
                    (actual_words * 4) as u64,
                    "dt={dt:?} rows={rows} cols={cols} padded_cols={cols32}"
                );
            };

            check(
                DType::DQ4,
                quantize_uprog24(&w32, rows, cols32)
                    .unwrap()
                    .full_byte_len()
                    / 4,
            );
            check(
                DType::DQ2,
                quantize_u2_i8(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ3,
                quantize_u3_sliced(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ3X,
                quantize_uspq3_ldlq(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ4R,
                quantize_ures24(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ5,
                quantize_uprog45(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ6,
                quantize_uprog46(&w32, rows, cols32).unwrap().byte_len() / 4,
            );
            check(
                DType::DQ8,
                quantize_u8_h(&w32, rows, cols32).unwrap().byte_len() / 4,
            );

            let cols64 = padded_cols(cols, 64);
            let w64 = padded_weights(rows, cols64);
            let actual_dq2_64 = quantize_u2_i8_64(&w64, rows, cols64).unwrap().byte_len();
            assert_eq!(
                exact_matrix_bytes(rows, cols, DType::DQ2_64),
                actual_dq2_64 as u64,
                "dt=DQ2_64 rows={rows} cols={cols} padded_cols={cols64}"
            );
        }
    }
}
