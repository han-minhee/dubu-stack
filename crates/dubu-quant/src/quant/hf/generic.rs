use anyhow::{Context, Result};
use dubu_core::core::{DType, HessianArchive, ImatrixTable, ShardWriter};
use dubu_models::models::{HostLoraPair, ModelConfig};
use std::collections::{BTreeMap, BTreeSet};

use super::super::recipe::*;
use super::super::*;

pub(in crate::quant) fn quantize_hf_model(
    qctx: &QuantContext,
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
    writers: &mut [ShardWriter],
    lora: Option<&BTreeMap<String, HostLoraPair>>,
    lora_matched: &mut BTreeSet<String>,
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    {
        let emb_key = st
            .resolve_linear_base(&["language_model.model.embed_tokens", "model.embed_tokens"])
            .context("missing embed_tokens")?;
        let (r, c, w) = st.load_linear_f32(&emb_key)?;
        write_sharded_2d(
            qctx,
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            Some(0),
            imatrix,
            hessians,
        )?;
    }

    if !config.tie_word_embeddings {
        let out_key = st
            .resolve_linear_base(&["language_model.lm_head", "lm_head"])
            .context("missing lm_head")?;
        let (r, c, w) = st.load_linear_f32(&out_key)?;
        write_sharded_2d(
            qctx,
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            Some(0),
            imatrix,
            hessians,
        )?;
    }

    let onorm_key = st
        .resolve_key(&["language_model.model.norm.weight", "model.norm.weight"])
        .context("missing final norm.weight")?;
    let (_, onorm) = st.load_norm_f32(&onorm_key)?;
    write_replicated_1d(writers, "output_norm.weight", &onorm)?;

    let prefix = if st
        .weight_map
        .keys()
        .any(|k| k.starts_with("language_model.model."))
    {
        "language_model.model"
    } else {
        "model"
    };

    for l in 0..config.n_layers {
        println!("quantizing layer {}/{}...", l + 1, config.n_layers);
        let lp = format!("{prefix}.layers.{l}");
        let (_, an) = st.load_norm_f32(&format!("{lp}.input_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an)?;
        let (_, fnm) = st.load_norm_f32(&format!("{lp}.post_attention_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm)?;

        for (st_s, gg_s, axis) in [
            ("self_attn.q_proj", "attn_q", Some(0u8)),
            ("self_attn.k_proj", "attn_k", Some(0u8)),
            ("self_attn.v_proj", "attn_v", Some(0u8)),
            ("self_attn.o_proj", "attn_output", Some(1u8)),
        ] {
            let (rows, cols, mut mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
            let gname = format!("blk.{l}.{gg_s}.weight");
            maybe_fold_lora_2d(&gname, &mut mat, rows, cols, lora, lora_matched)?;
            write_sharded_2d(
                qctx,
                writers,
                &gname,
                rows,
                cols,
                &mat,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                axis,
                imatrix,
                hessians,
            )?;
        }
        if config.has_qk_norm {
            let (_, qn) = st.load_norm_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_q_norm.weight"), &qn)?;
            let (_, kn) = st.load_norm_f32(&format!("{lp}.self_attn.k_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_k_norm.weight"), &kn)?;
        }

        if config.frontier.minimax_m3.msa_indexer_dim > 0 {
            for (st_s, gg_s) in [
                ("self_attn.index_q_proj", "indexer.q_proj"),
                ("self_attn.index_k_proj", "indexer.k_proj"),
            ] {
                let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                let shard_axis = if st_s == "self_attn.index_q_proj"
                    && tp > 1
                    && config
                        .frontier
                        .minimax_m3
                        .msa_indexer_heads
                        .is_multiple_of(tp)
                {
                    Some(0u8)
                } else {
                    None
                };
                write_sharded_2d(
                    qctx,
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    shard_axis,
                    imatrix,
                    hessians,
                )?;
            }
            for (st_s, gg_s) in [
                ("self_attn.index_q_norm.weight", "indexer.q_norm.weight"),
                ("self_attn.index_k_norm.weight", "indexer.k_norm.weight"),
            ] {
                if st.weight_map.contains_key(&format!("{lp}.{st_s}")) {
                    let (_, v) = st.load_norm_f32(&format!("{lp}.{st_s}"))?;
                    write_replicated_1d(writers, &format!("blk.{l}.{gg_s}"), &v)?;
                }
            }
        }

        if l < config.frontier.n_layer_dense_lead || config.n_experts == 0 {
            for (st_s, gg_s, axis) in [
                ("mlp.gate_proj", "ffn_gate", Some(0u8)),
                ("mlp.up_proj", "ffn_up", Some(0u8)),
                ("mlp.down_proj", "ffn_down", Some(1u8)),
            ] {
                let (rows, cols, mut mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                maybe_fold_lora_2d(&gname, &mut mat, rows, cols, lora, lora_matched)?;
                write_sharded_2d(
                    qctx,
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                    hessians,
                )?;
            }
        } else {
            let (rr, rc, gate_w) = st.load_linear_f32(&format!("{lp}.block_sparse_moe.gate"))?;
            write_sharded_2d(
                qctx,
                writers,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                rr,
                rc,
                &gate_w,
                DType::F32,
                None,
                None,
                None,
            )?;
            let bias_key = format!("{lp}.block_sparse_moe.e_score_correction_bias");
            if st.weight_map.contains_key(&bias_key) {
                let (_, bv) = st.load_f32(&bias_key)?;
                write_replicated_1d(writers, &format!("blk.{l}.exp_probs_b.bias"), &bv)?;
            }
            for (st_s, gg_s, axis) in [
                (
                    "block_sparse_moe.shared_experts.gate_proj",
                    "ffn_gate_shexp",
                    Some(0u8),
                ),
                (
                    "block_sparse_moe.shared_experts.up_proj",
                    "ffn_up_shexp",
                    Some(0u8),
                ),
                (
                    "block_sparse_moe.shared_experts.down_proj",
                    "ffn_down_shexp",
                    Some(1u8),
                ),
            ] {
                let (rows, cols, mut mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
                let gname = format!("blk.{l}.{gg_s}.weight");
                maybe_fold_lora_2d(&gname, &mut mat, rows, cols, lora, lora_matched)?;
                write_sharded_2d(
                    qctx,
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                    hessians,
                )?;
            }

            // Stream and stack routed experts [n_experts] directly into quantized plane buffers per rank.
            for (st_w, gg_e, axis) in [
                ("w1", "ffn_gate_exps.weight", 0u8),
                ("w3", "ffn_up_exps.weight", 0u8),
                ("w2", "ffn_down_exps.weight", 1u8),
            ] {
                let gname = format!("blk.{l}.{gg_e}");
                let dt = recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead);
                let mut rank_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut rank_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut rank_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
                let mut plane_names: Vec<&'static str> = Vec::new();
                let mut out_rows = 0usize;
                let mut out_cols = 0usize;
                let mut exp_padded_rows = 0usize;

                for e in 0..config.n_experts {
                    let base = format!("{lp}.block_sparse_moe.experts.{e}.{st_w}");
                    let (erows, ecols, mat) = st.load_linear_f32(&base)?;
                    let b32_full = qctx.block32_hessian_for(&gname, ecols);
                    for rank in 0..tp {
                        let (sr, sc, sub, imp, b32_sub) = if axis == 0 {
                            let s = erows / tp;
                            let r0 = rank * s;
                            let imp =
                                imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
                            (
                                s,
                                ecols,
                                mat[r0 * ecols..(r0 + s) * ecols].to_vec(),
                                imp,
                                b32_full.clone(),
                            )
                        } else {
                            let s = ecols / tp;
                            let c0 = rank * s;
                            let imp = imatrix
                                .and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                            let b32_s = if tp == 1 {
                                b32_full.clone()
                            } else {
                                b32_full.as_ref().and_then(|hb| hb.slice_col_blocks(c0, s))
                            };
                            (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp, b32_s)
                        };
                        let (padded, planes) = encode_plane_matrix_with_block32(
                            qctx,
                            &gname,
                            &sub,
                            sr,
                            sc,
                            dt,
                            imp.as_deref(),
                            None,
                            b32_sub.as_ref(),
                        )?;
                        if rank == 0 && e == 0 {
                            out_rows = sr;
                            out_cols = sc;
                            exp_padded_rows = padded;
                            plane_names = planes.iter().map(|(n, _)| *n).collect();
                        }
                        if !planes.is_empty() {
                            rank_p0[rank].extend_from_slice(&planes[0].1);
                        }
                        if planes.len() > 1 {
                            rank_p1[rank].extend_from_slice(&planes[1].1);
                        }
                        if planes.len() > 2 {
                            rank_p2[rank].extend_from_slice(&planes[2].1);
                        }
                    }
                }
                for rank in 0..tp {
                    let mut p_refs: Vec<(&str, &[u8])> = Vec::new();
                    if !plane_names.is_empty() {
                        p_refs.push((plane_names[0], &rank_p0[rank]));
                    }
                    if plane_names.len() > 1 {
                        p_refs.push((plane_names[1], &rank_p1[rank]));
                    }
                    if plane_names.len() > 2 {
                        p_refs.push((plane_names[2], &rank_p2[rank]));
                    }
                    writers[rank].add_tensor(
                        &gname,
                        dt,
                        vec![config.n_experts, out_rows, out_cols],
                        exp_padded_rows,
                        Some(axis),
                        &p_refs,
                    )?;
                }
            }
        }
    }
    Ok(())
}
