use crate::core::{
    CoreError, DType, HessianArchive, ImatrixTable, ShardStreamingPlane, ShardWriter,
    quantize_q8_0_row,
};
use crate::models::{HostLoraPair, ModelConfig};
use anyhow::{Context, Result, bail};
use half::bf16;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::recipe::*;
use super::*;

pub(super) fn quantize_hf_model(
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
                    let b32_full = active_block32_hessian_for(&gname, ecols);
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

pub(super) fn quantize_hf_deepseek41(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
    writers: &mut [ShardWriter],
    output_dir: &Path,
    metadata_json: &Value,
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let ds = &config.frontier.deepseek41;

    // Replicated token embedding and LM head (`gpu_forward_deepseek41_dist` uses full vocab).
    {
        let emb_base = st
            .resolve_linear_base(&[
                "embed",
                "model.embed_tokens",
                "language_model.model.embed_tokens",
            ])
            .context("missing DeepSeekV41 embed")?;
        let (r, c, w) = st.load_linear_f32(&emb_base)?;
        write_sharded_2d(
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            None,
            imatrix,
            hessians,
        )?;
    }

    if !config.tie_word_embeddings {
        let head_base = st
            .resolve_linear_base(&["head", "lm_head", "language_model.lm_head"])
            .context("missing DeepSeekV41 head")?;
        let (r, c, w) = st.load_linear_f32(&head_base)?;
        write_sharded_2d(
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            None,
            imatrix,
            hessians,
        )?;
    }

    let onorm_key = st
        .resolve_key(&[
            "norm.weight",
            "model.norm.weight",
            "language_model.model.norm.weight",
        ])
        .context("missing DeepSeekV41 final norm.weight")?;
    let (_, onorm) = st.load_norm_f32(&onorm_key)?;
    write_replicated_1d(writers, "output_norm.weight", &onorm)?;

    let lpfx = if st.weight_map.keys().any(|k| k.starts_with("layers.")) {
        "layers"
    } else if st
        .weight_map
        .keys()
        .any(|k| k.starts_with("language_model.model.layers."))
    {
        "language_model.model.layers"
    } else {
        "model.layers"
    };

    let mut engram_writer: Option<ShardWriter> = None;

    for l in 0..n_layers {
        println!("quantizing DeepSeekV41 layer {}/{}...", l + 1, n_layers);
        let _ = std::io::stdout().flush();
        let lp = format!("{lpfx}.{l}");
        let bp = format!("blk.{l}");

        let (_, an) = st.load_norm_f32(&format!("{lp}.attn_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_norm.weight"), &an)?;
        let (_, fnm) = st.load_norm_f32(&format!("{lp}.ffn_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.ffn_norm.weight"), &fnm)?;

        let sink_key = format!("{lp}.attn.attn_sink");
        if st.weight_map.contains_key(&sink_key) {
            let (_, sinks) = st.load_f32(&sink_key)?;
            let local_nh = sinks.len() / tp;
            for (rank, w) in writers.iter_mut().enumerate() {
                let sub = &sinks[rank * local_nh..(rank + 1) * local_nh];
                w.add_tensor(
                    format!("{bp}.attn_sinks.weight"),
                    DType::F32,
                    vec![local_nh],
                    local_nh,
                    if tp > 1 { Some(0) } else { None },
                    &[("data", bytemuck::cast_slice(sub))],
                )?;
            }
        }

        let (_, qn) = st.load_norm_f32(&format!("{lp}.attn.q_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_q_a_norm.weight"), &qn)?;
        let (_, kvn) = st.load_norm_f32(&format!("{lp}.attn.kv_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_kv_norm.weight"), &kvn)?;

        for (st_s, gg_s, axis) in [
            ("attn.wq_a", "attn_q_a", None),
            (
                "attn.wq_b",
                "attn_q_b",
                if tp > 1 { Some(0u8) } else { None },
            ),
            ("attn.wkv", "attn_kv", None),
            (
                "attn.wo_b",
                "attn_out_b",
                if tp > 1 { Some(1u8) } else { None },
            ),
        ] {
            let (rows, cols, mat) = st.load_linear_f32(&format!("{lp}.{st_s}"))?;
            let gname = format!("{bp}.{gg_s}.weight");
            write_sharded_2d(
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

        // Split wo_a [o_groups * o_group_rank, g_in] into local_o_groups per rank.
        {
            let (woa_r, woa_c, woa_mat) = st.load_linear_f32(&format!("{lp}.attn.wo_a"))?;
            let o_groups = ds.o_groups.max(1);
            let o_group_rank = ds.o_group_rank;
            if woa_r != o_groups * o_group_rank {
                bail!(
                    "layer {l} wo_a rows {woa_r} != o_groups ({o_groups}) * o_group_rank ({o_group_rank})"
                );
            }
            if !o_groups.is_multiple_of(tp) {
                bail!("o_groups ({o_groups}) not divisible by tp ({tp})");
            }
            let local_ng = o_groups / tp;
            for (rank, w) in writers.iter_mut().enumerate() {
                for g in 0..local_ng {
                    let abs_g = rank * local_ng + g;
                    let r0 = abs_g * o_group_rank;
                    let sub = &woa_mat[r0 * woa_c..(r0 + o_group_rank) * woa_c];
                    let gname = format!("{bp}.attn_out_a.{g}.weight");
                    let dt = safe_2d_dtype(
                        recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                        o_group_rank,
                        woa_c,
                    );
                    let (padded, planes) =
                        encode_plane_matrix(sub, o_group_rank, woa_c, dt, None, None)?;
                    let refs: Vec<(&str, &[u8])> =
                        planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                    w.add_tensor(
                        &gname,
                        dt,
                        vec![o_group_rank, woa_c],
                        padded,
                        if tp > 1 { Some(0) } else { None },
                        &refs,
                    )?;
                }
            }
        }

        // Optional CSA2 compressor + lightning indexer tensors
        for (st_s, gg_s) in [
            ("attn.compressor.wkv", "attn_comp_wkv"),
            ("attn.compressor.wgate", "attn_comp_wgate"),
            ("attn.indexer.wk", "indexer_attn_k"),
            ("attn.indexer.wq_b", "indexer_attn_q_b"),
            ("attn.indexer.weights_proj", "indexer_proj"),
        ] {
            let base = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&format!("{base}.weight")) {
                let (rows, cols, mat) = st.load_linear_f32(&base)?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    None,
                    imatrix,
                    hessians,
                )?;
            }
        }
        for (st_s, gg_s) in [
            ("attn.compressor.norm.weight", "attn_comp_norm.weight"),
            ("attn.indexer.k_norm.weight", "indexer_k_norm.weight"),
        ] {
            let k = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&k) {
                let (_, v) = st.load_norm_f32(&k)?;
                write_replicated_1d(writers, &format!("{bp}.{gg_s}"), &v)?;
            }
        }

        // mHC tensors (no `.weight` suffix in DeepSeek-V4.1-Flash-1214 safetensors)
        for pfx in ["hc_attn", "hc_ffn"] {
            let fn_key = format!("{lp}.{pfx}_fn");
            let (fn_shape, fn_mat) = st.load_f32(&fn_key)?;
            if fn_shape.len() != 2 {
                bail!("expected 2D tensor for {fn_key}, got {:?}", fn_shape);
            }
            let gname = format!("{bp}.{pfx}_fn.weight");
            write_sharded_2d(
                writers,
                &gname,
                fn_shape[0],
                fn_shape[1],
                &fn_mat,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                None,
                imatrix,
                hessians,
            )?;
            let (_, base_v) = st.load_f32(&format!("{lp}.{pfx}_base"))?;
            write_replicated_1d(writers, &format!("{bp}.{pfx}_base.weight"), &base_v)?;
            let (_, scale_v) = st.load_f32(&format!("{lp}.{pfx}_scale"))?;
            write_replicated_1d(writers, &format!("{bp}.{pfx}_scale.weight"), &scale_v)?;
        }

        // Optional Engram conditional memory: stream gigantic table directly to engram.dubu
        let eg_emb_w = format!("{lp}.engram.embed.weight");
        let eg_emb_s = format!("{lp}.engram.embed.scale");
        if st.weight_map.contains_key(&eg_emb_w) {
            let (w_path, w_meta, w_off, w_len) = st.tensor_file_region(&eg_emb_w)?;
            let (s_path, s_meta, s_off, s_len) = st.tensor_file_region(&eg_emb_s)?;
            if w_meta.shape.len() != 2 || s_meta.shape.len() != 2 {
                bail!(
                    "expected 2D Engram table shapes, got {:?} / {:?}",
                    w_meta.shape,
                    s_meta.shape
                );
            }
            if engram_writer.is_none() {
                let eg_path = output_dir.join(crate::core::engram_filename());
                engram_writer = Some(ShardWriter::create(
                    &eg_path,
                    config.arch.prefix(),
                    0,
                    1,
                    "replicated",
                    recipe.name(),
                    serde_json::json!({
                        "kind": "engram",
                        "config": metadata_json.get("config").cloned().unwrap_or(Value::Null),
                    }),
                )?);
            }
            println!(
                "streaming {eg_emb_w} ({:?}, {:.2} GiB) -> engram.dubu",
                w_meta.shape,
                (w_len + s_len) as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            let _ = std::io::stdout().flush();
            engram_writer.as_mut().unwrap().add_tensor_streaming(
                format!("{bp}.engram_embd.weight"),
                DType::F8_E4M3,
                vec![w_meta.shape[0], w_meta.shape[1]],
                w_meta.shape[0],
                None,
                &[
                    ShardStreamingPlane {
                        plane_name: "weight",
                        path: &w_path,
                        offset: w_off,
                        byte_len: w_len,
                    },
                    ShardStreamingPlane {
                        plane_name: "scales",
                        path: &s_path,
                        offset: s_off,
                        byte_len: s_len,
                    },
                ],
            )?;
        }
        let eg_wkv = format!("{lp}.engram.wkv");
        if st.weight_map.contains_key(&format!("{eg_wkv}.weight")) {
            let (r, c, w) = st.load_linear_f32_direct(&eg_wkv)?;
            let gname = format!("{bp}.engram_kv.weight");
            write_sharded_2d(
                writers,
                &gname,
                r,
                c,
                &w,
                recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                None,
                imatrix,
                hessians,
            )?;
            let (_, q_w) = st.load_f32_direct(&format!("{lp}.engram.q_weight"))?;
            let (_, k_w) = st.load_f32_direct(&format!("{lp}.engram.k_weight"))?;
            if q_w.len() != k_w.len() {
                bail!(
                    "layer {l} engram q_weight len {} != k_weight len {}",
                    q_w.len(),
                    k_w.len()
                );
            }
            let gate_w: Vec<f32> = q_w.iter().zip(k_w.iter()).map(|(&q, &k)| q * k).collect();
            write_replicated_1d(writers, &format!("{bp}.engram_gate.weight"), &gate_w)?;
        }

        // MoE router + bias + shared experts + 384 MXFP4 routed experts
        let (rr, rc, gate_w) = st.load_linear_f32(&format!("{lp}.ffn.gate"))?;
        write_sharded_2d(
            writers,
            &format!("{bp}.ffn_gate_inp.weight"),
            rr,
            rc,
            &gate_w,
            DType::F32,
            None,
            None,
            None,
        )?;
        let bias_key = format!("{lp}.ffn.gate.bias");
        if st.weight_map.contains_key(&bias_key) {
            let (_, bv) = st.load_f32(&bias_key)?;
            write_replicated_1d(writers, &format!("{bp}.exp_probs_b.bias"), &bv)?;
        }
        for (st_s, gg_s, axis) in [
            ("ffn.shared_experts.w1", "ffn_gate_shexp", Some(0u8)),
            ("ffn.shared_experts.w3", "ffn_up_shexp", Some(0u8)),
            ("ffn.shared_experts.w2", "ffn_down_shexp", Some(1u8)),
        ] {
            let base = format!("{lp}.{st_s}");
            if st.weight_map.contains_key(&format!("{base}.weight")) {
                let (rows, cols, mat) = st.load_linear_f32(&base)?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    rows,
                    cols,
                    &mat,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    if tp > 1 { axis } else { None },
                    imatrix,
                    hessians,
                )?;
            }
        }

        for (st_w, gg_e, axis) in [
            ("w1", "ffn_gate_exps.weight", 0u8),
            ("w3", "ffn_up_exps.weight", 0u8),
            ("w2", "ffn_down_exps.weight", 1u8),
        ] {
            let gname = format!("{bp}.{gg_e}");
            let dt = recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead);
            let mut rank_p0: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p1: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut rank_p2: Vec<Vec<u8>> = vec![Vec::new(); tp];
            let mut plane_names: Vec<&'static str> = Vec::new();
            let (mut out_rows, mut out_cols, mut exp_padded_rows) = (0usize, 0usize, 0usize);

            for e in 0..config.n_experts {
                let base = format!("{lp}.ffn.experts.{e}.{st_w}");
                let (erows, ecols, mat) = st.load_linear_f32(&base)?;
                let b32_full = active_block32_hessian_for(&gname, ecols);
                for rank in 0..tp {
                    let (sr, sc, sub, imp, b32_sub) = if axis == 0 {
                        let s = erows / tp;
                        let r0 = rank * s;
                        let imp = imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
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
                        let imp =
                            imatrix.and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                        let b32_s = if tp == 1 {
                            b32_full.clone()
                        } else {
                            b32_full.as_ref().and_then(|hb| hb.slice_col_blocks(c0, s))
                        };
                        (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp, b32_s)
                    };
                    let (padded, planes) = encode_plane_matrix_with_block32(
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

    if let Some(ew) = engram_writer {
        let header = ew.finish()?;
        let eg_path = output_dir.join(crate::core::engram_filename());
        let disk_bytes = std::fs::metadata(&eg_path)?.len();
        println!(
            "wrote {} ({} tensors, {:.2} GiB on disk)",
            eg_path.display(),
            header.tensors.len(),
            disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn append_planes_to_rank(
    rank_bufs: &mut [Vec<Vec<u8>>],
    rank: usize,
    planes: Vec<(&'static str, Vec<u8>)>,
) -> Vec<&'static str> {
    let mut names = Vec::with_capacity(planes.len());
    if rank_bufs[rank].len() < planes.len() {
        rank_bufs[rank].resize_with(planes.len(), Vec::new);
    }
    for (pi, (pname, bytes)) in planes.into_iter().enumerate() {
        names.push(pname);
        rank_bufs[rank][pi].extend_from_slice(&bytes);
    }
    names
}

pub(super) fn quantize_hf_hy4_flash(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
    writers: &mut [ShardWriter],
    output_dir: &Path,
    metadata_json: &Value,
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let hy = &config.frontier.hy4;
    let h = config.hidden_size;
    let hc = hy.hc_mult.max(1);
    let kv_lora = hy.kv_lora_rank;
    let rope_dim = config.frontier.rope_dim;
    let qk_nope = hy.key_length_mla.saturating_sub(rope_dim);
    let v_mla = hy.value_length_mla;

    let prefix = if st
        .weight_map
        .contains_key("language_model.model.layers.0.input_layernorm.weight")
    {
        "language_model.model"
    } else {
        "model"
    };

    // Embeddings, LM head, final norm, and iHC head collapse.
    {
        let emb_base = st
            .resolve_linear_base(&[&format!("{prefix}.embed_tokens"), "model.embed_tokens"])
            .context("missing Hy4Flash embed_tokens")?;
        let (r, c, w) = st.load_linear_f32_direct(&emb_base)?;
        if tp > 1 && !r.is_multiple_of(tp) {
            bail!("token_embd rows {r} not divisible by tp={tp}");
        }
        write_sharded_2d(
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            if tp > 1 { Some(0) } else { None },
            imatrix,
            hessians,
        )?;
    }
    if !config.tie_word_embeddings {
        let head_base = st
            .resolve_linear_base(&["lm_head", "language_model.lm_head"])
            .context("missing Hy4Flash lm_head")?;
        let (r, c, w) = st.load_linear_f32_direct(&head_base)?;
        if tp > 1 && !r.is_multiple_of(tp) {
            bail!("lm_head rows {r} not divisible by tp={tp}");
        }
        write_sharded_2d(
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            if tp > 1 { Some(0) } else { None },
            imatrix,
            hessians,
        )?;
    }
    let onorm_key = st
        .resolve_key(&[&format!("{prefix}.norm.weight"), "model.norm.weight"])
        .context("missing Hy4Flash final norm.weight")?;
    let (_, onorm) = st.load_norm_f32_direct(&onorm_key)?;
    write_replicated_1d(writers, "output_norm.weight", &onorm)?;

    let hc_head_fn_key = st
        .resolve_key(&[
            &format!("{prefix}.hc_head.hc_head_fn"),
            &format!("{prefix}.hc_head.hc_fn"),
        ])
        .context("missing Hy4Flash hc_head_fn")?;
    let (hfn_shape, hfn_w) = st.load_f32_direct(&hc_head_fn_key)?;
    if hfn_shape.len() != 2 {
        bail!("expected 2D shape for {hc_head_fn_key}, got {hfn_shape:?}");
    }
    write_sharded_2d(
        writers,
        "output_hc_fn.weight",
        hfn_shape[0],
        hfn_shape[1],
        &hfn_w,
        DType::F32,
        None,
        None,
        None,
    )?;
    let hc_head_base_key = st
        .resolve_key(&[
            &format!("{prefix}.hc_head.hc_head_base"),
            &format!("{prefix}.hc_head.hc_base"),
        ])
        .context("missing Hy4Flash hc_head_base")?;
    let (_, hbase_w) = st.load_f32_direct(&hc_head_base_key)?;
    write_replicated_1d(writers, "output_hc_base.weight", &hbase_w)?;
    let hc_head_scale_key = st
        .resolve_key(&[
            &format!("{prefix}.hc_head.hc_head_scale"),
            &format!("{prefix}.hc_head.hc_scale"),
        ])
        .context("missing Hy4Flash hc_head_scale")?;
    let (_, hscale_w) = st.load_f32_direct(&hc_head_scale_key)?;
    write_replicated_1d(writers, "output_hc_scale.weight", &hscale_w)?;

    let mut engram_table_regions: Vec<(String, std::path::PathBuf, StTensorMeta, u64, u64)> =
        Vec::new();
    let n_eng_cols =
        hy.engram_ngram_size.saturating_sub(1).max(1) * hy.engram_heads_per_ngram.max(1);

    for l in 0..n_layers {
        println!("quantizing Hy4.1-flash layer {}/{}...", l + 1, n_layers);
        let _ = std::io::stdout().flush();
        let lp = format!("{prefix}.layers.{l}");
        let bp = format!("blk.{l}");
        let nh = hy.head_counts.get(l).copied().unwrap_or(config.n_heads);
        let has_idx = hy.indexer_types.get(l).copied().unwrap_or(false);

        // iHC attention and MLP pre/post gates (always F32).
        for (hf_sub, dubu_sub) in [
            ("hc_attn_layer.hc_pre", "hc_attn"),
            ("hc_mlp_layer.hc_pre", "hc_ffn"),
        ] {
            let (fn_shp, fn_w) = st.load_f32_direct(&format!("{lp}.{hf_sub}.hc_fn"))?;
            if fn_shp.len() != 2 {
                bail!("expected 2D hc_fn for layer {l} {hf_sub}, got {fn_shp:?}");
            }
            write_sharded_2d(
                writers,
                &format!("{bp}.{dubu_sub}_fn.weight"),
                fn_shp[0],
                fn_shp[1],
                &fn_w,
                DType::F32,
                None,
                None,
                None,
            )?;
            let (_, base_v) = st.load_f32_direct(&format!("{lp}.{hf_sub}.hc_base"))?;
            write_replicated_1d(writers, &format!("{bp}.{dubu_sub}_base.weight"), &base_v)?;
            let (_, scale_v) = st.load_f32_direct(&format!("{lp}.{hf_sub}.hc_scale"))?;
            write_replicated_1d(writers, &format!("{bp}.{dubu_sub}_scale.weight"), &scale_v)?;
        }

        // Engram conditional-memory projections (table itself streams into engram.dubu below).
        let eg_val_w = format!("{lp}.engram_layer.value_proj.weight");
        if hy.engram_layers.contains(&l) && st.weight_map.contains_key(&eg_val_w) {
            let lt_key = format!("{lp}.engram_layer.lookup_table");
            if st.weight_map.contains_key(&lt_key) {
                let (_, lt_vals) = st.load_i32_direct(&lt_key)?;
                if !hy.engram_token_map.is_empty() && lt_vals != hy.engram_token_map {
                    bail!(
                        "layer {l} Engram lookup_table mismatch vs ModelConfig.engram_token_map (len {} vs {})",
                        lt_vals.len(),
                        hy.engram_token_map.len()
                    );
                }
            }

            let mut kv_w_cat: Vec<f32> = Vec::new();
            let mut kv_b_cat: Vec<f32> = Vec::new();
            let mut engram_size = 0usize;
            for s in 0..hc {
                let kbase = format!("{lp}.engram_layer.key_projs.{s}");
                let (kr, kc, kw) = st.load_linear_f32_direct(&kbase)?;
                if kr != h {
                    bail!("layer {l} engram key_projs.{s} rows {kr} != hidden_size {h}");
                }
                if s == 0 {
                    engram_size = kc;
                } else if kc != engram_size {
                    bail!("layer {l} engram key_projs.{s} cols {kc} != {engram_size}");
                }
                kv_w_cat.extend_from_slice(&kw);
                let (_, kb) = st.load_f32_direct(&format!("{kbase}.bias"))?;
                kv_b_cat.extend_from_slice(&kb);
            }
            let vbase = format!("{lp}.engram_layer.value_proj");
            let (vr, vc, vw) = st.load_linear_f32_direct(&vbase)?;
            if vr != h || vc != engram_size {
                bail!("layer {l} engram value_proj shape ({vr},{vc}) != ({h},{engram_size})");
            }
            kv_w_cat.extend_from_slice(&vw);
            let (_, vb) = st.load_f32_direct(&format!("{vbase}.bias"))?;
            kv_b_cat.extend_from_slice(&vb);

            let kv_name = format!("{bp}.engram_kv.weight");
            write_sharded_2d(
                writers,
                &kv_name,
                (hc + 1) * h,
                engram_size,
                &kv_w_cat,
                recipe.tensor_dtype(&kv_name, Some(l), n_layers, n_dense_lead),
                None,
                imatrix,
                hessians,
            )?;
            write_replicated_1d(writers, &format!("{bp}.engram_kv_b.weight"), &kv_b_cat)?;

            let mut gate_cat = Vec::with_capacity(hc * h);
            for s in 0..hc {
                let (_, nq) =
                    st.load_norm_f32_direct(&format!("{lp}.engram_layer.norm_query.{s}.weight"))?;
                let (_, nk) =
                    st.load_norm_f32_direct(&format!("{lp}.engram_layer.norm_key.{s}.weight"))?;
                if nq.len() != h || nk.len() != h {
                    bail!("layer {l} engram norm_query/key.{s} length mismatch");
                }
                gate_cat.extend(nq.iter().zip(&nk).map(|(&q, &k)| q * k));
            }
            write_replicated_1d(writers, &format!("{bp}.engram_gate.weight"), &gate_cat)?;

            let mut lnorm_cat = Vec::with_capacity(n_eng_cols * hy.engram_ple_dim);
            for c in 0..n_eng_cols {
                let (_, ln) = st.load_norm_f32_direct(&format!(
                    "{lp}.engram_layer.lookup_per_head_norms.{c}.weight"
                ))?;
                lnorm_cat.extend_from_slice(&ln);
            }
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_lookup_norm.weight"),
                &lnorm_cat,
            )?;

            let (_, pre_gamma) =
                st.load_f32_direct(&format!("{lp}.engram_layer.unified_pre_gamma"))?;
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_pre_gamma.weight"),
                &pre_gamma,
            )?;

            let mut hc_scale_cat = Vec::with_capacity(hc * h);
            for s in 0..hc {
                let (_, hs) =
                    st.load_f32_direct(&format!("{lp}.engram_layer.unified_per_hc_scales.{s}"))?;
                hc_scale_cat.extend_from_slice(&hs);
            }
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_hc_scale.weight"),
                &hc_scale_cat,
            )?;

            let emb_key = format!("{lp}.engram_layer.multi_head_embedding.embedding.weight");
            if st.weight_map.contains_key(&emb_key) {
                let (epath, emeta, eoff, elen) = st.tensor_file_region(&emb_key)?;
                engram_table_regions.push((emb_key, epath, emeta, eoff, elen));
            }
        }

        // MLA attention.
        let (_, anorm) = st.load_norm_f32_direct(&format!("{lp}.input_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_norm.weight"), &anorm)?;

        let (_, sinks) = st.load_f32_direct(&format!("{lp}.self_attn.learnable_sink_param"))?;
        if tp > 1 {
            if !sinks.len().is_multiple_of(tp) {
                bail!(
                    "layer {l} learnable_sink_param len {} not divisible by tp={tp}",
                    sinks.len()
                );
            }
            let local_nh = sinks.len() / tp;
            for (rank, w) in writers.iter_mut().enumerate() {
                let sub = &sinks[rank * local_nh..(rank + 1) * local_nh];
                w.add_tensor(
                    format!("{bp}.attn_sinks.weight"),
                    DType::F32,
                    vec![local_nh],
                    local_nh,
                    Some(0),
                    &[("data", bytemuck::cast_slice(sub))],
                )?;
            }
        } else {
            write_replicated_1d(writers, &format!("{bp}.attn_sinks.weight"), &sinks)?;
        }

        for (hf_s, gg_s, axis) in [
            ("self_attn.q_a_proj", "attn_q_a", None),
            (
                "self_attn.q_b_proj",
                "attn_q_b",
                if tp > 1 { Some(0u8) } else { None },
            ),
            ("self_attn.kv_a_proj_with_mqa", "attn_kv_a_mqa", None),
            (
                "self_attn.o_proj",
                "attn_output",
                if tp > 1 { Some(1u8) } else { None },
            ),
            (
                "self_attn.linear_gate",
                "attn_gate",
                if tp > 1 { Some(0u8) } else { None },
            ),
        ] {
            let (rows, cols, mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
            let gname = format!("{bp}.{gg_s}.weight");
            write_sharded_2d(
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
        let (_, qanorm) =
            st.load_norm_f32_direct(&format!("{lp}.self_attn.q_a_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_q_a_norm.weight"), &qanorm)?;
        let (_, kvanorm) =
            st.load_norm_f32_direct(&format!("{lp}.self_attn.kv_a_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.attn_kv_a_norm.weight"), &kvanorm)?;
        let (_, pnorm) =
            st.load_norm_f32_direct(&format!("{lp}.self_attn.post_proj_norm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.post_attention_norm.weight"), &pnorm)?;

        // Split kv_b_proj [nh * (qk_nope + v_mla), kv_lora] into:
        //   attn_k_b: [local_nh * kv_lora, qk_nope] (transposed per head)
        //   attn_v_b: [local_nh * v_mla, kv_lora]   (not transposed)
        {
            let (kvr, kvc, kv_b) =
                st.load_linear_f32_direct(&format!("{lp}.self_attn.kv_b_proj"))?;
            let head_rows = qk_nope + v_mla;
            if !nh.is_multiple_of(tp) || kvr != nh * head_rows || kvc != kv_lora {
                bail!(
                    "layer {l} kv_b_proj shape ({kvr},{kvc}) != ({nh}*{head_rows},{kv_lora}) or nh not divisible by tp={tp}"
                );
            }
            let local_nh = nh / tp;
            let kb_dt = if qk_nope.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::F32
            };
            let vb_dt = if kv_lora.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::F32
            };
            for (rank, w) in writers.iter_mut().enumerate() {
                let h_start = rank * local_nh;
                let mut k_b_mat = vec![0.0f32; local_nh * kv_lora * qk_nope];
                let mut v_b_mat = vec![0.0f32; local_nh * v_mla * kv_lora];
                for hl in 0..local_nh {
                    let h_abs = h_start + hl;
                    let src_head_row0 = h_abs * head_rows;
                    for j in 0..qk_nope {
                        let src_row = &kv_b[(src_head_row0 + j) * kv_lora..][..kv_lora];
                        for k in 0..kv_lora {
                            k_b_mat[(hl * kv_lora + k) * qk_nope + j] = src_row[k];
                        }
                    }
                    let v_src0 = (src_head_row0 + qk_nope) * kv_lora;
                    let v_len = v_mla * kv_lora;
                    v_b_mat[hl * v_len..(hl + 1) * v_len]
                        .copy_from_slice(&kv_b[v_src0..v_src0 + v_len]);
                }
                let kb_name = format!("{bp}.attn_k_b.weight");
                let kb_imp = imatrix.and_then(|t| t.row_importance(&kb_name, qk_nope, None));
                let kb_h = hessians
                    .and_then(|ha| ha.get_rotated(&kb_name, qk_nope).transpose())
                    .transpose()?;
                let (kb_pad, kb_planes) = encode_plane_matrix(
                    &k_b_mat,
                    local_nh * kv_lora,
                    qk_nope,
                    kb_dt,
                    kb_imp.as_deref(),
                    kb_h.as_ref(),
                )?;
                let kb_refs: Vec<(&str, &[u8])> =
                    kb_planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                w.add_tensor(
                    &kb_name,
                    kb_dt,
                    vec![local_nh * kv_lora, qk_nope],
                    kb_pad,
                    if tp > 1 { Some(0) } else { None },
                    &kb_refs,
                )?;

                let vb_name = format!("{bp}.attn_v_b.weight");
                let vb_imp = imatrix.and_then(|t| t.row_importance(&vb_name, kv_lora, None));
                let vb_h = hessians
                    .and_then(|ha| ha.get_rotated(&vb_name, kv_lora).transpose())
                    .transpose()?;
                let (vb_pad, vb_planes) = encode_plane_matrix(
                    &v_b_mat,
                    local_nh * v_mla,
                    kv_lora,
                    vb_dt,
                    vb_imp.as_deref(),
                    vb_h.as_ref(),
                )?;
                let vb_refs: Vec<(&str, &[u8])> =
                    vb_planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                w.add_tensor(
                    &vb_name,
                    vb_dt,
                    vec![local_nh * v_mla, kv_lora],
                    vb_pad,
                    if tp > 1 { Some(0) } else { None },
                    &vb_refs,
                )?;
            }
        }

        // Compressed indexer (sparse layers only).
        if has_idx {
            let ip = format!("{lp}.self_attn.compressed_indexer");
            for (hf_s, gg_s, force_f32) in [
                ("token_key_projection", "indexer.attn_k.weight", false),
                (
                    "key_value_projection",
                    "indexer_compressor_value.weight",
                    true,
                ),
                (
                    "key_gate_projection",
                    "indexer_compressor_gate.weight",
                    true,
                ),
                ("query_projection", "indexer.attn_q_b.weight", false),
                ("head_weight_projection", "indexer.proj.weight", false),
            ] {
                let (rows, cols, mat) = st.load_linear_f32_direct(&format!("{ip}.{hf_s}"))?;
                let gname = format!("{bp}.{gg_s}");
                let dt = if force_f32 {
                    DType::F32
                } else {
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead)
                };
                write_sharded_2d(
                    writers, &gname, rows, cols, &mat, dt, None, imatrix, hessians,
                )?;
            }
            let (_, kn) = st.load_norm_f32_direct(&format!("{ip}.token_key_norm.weight"))?;
            write_replicated_1d(writers, &format!("{bp}.indexer.k_norm.weight"), &kn)?;
            let (_, cn) = st.load_norm_f32_direct(&format!("{ip}.key_norm.weight"))?;
            write_replicated_1d(
                writers,
                &format!("{bp}.indexer_compressor_norm.weight"),
                &cn,
            )?;
            let (_, ape) = st.load_f32_direct(&format!("{ip}.intra_group_ape"))?;
            write_replicated_1d(
                writers,
                &format!("{bp}.indexer_compressor_ape.weight"),
                &ape,
            )?;
        }

        // FFN (dense lead or LatentMoE).
        let (_, fnorm) =
            st.load_norm_f32_direct(&format!("{lp}.post_attention_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("{bp}.ffn_norm.weight"), &fnorm)?;

        if l < n_dense_lead {
            for (hf_s, gg_s, axis) in [
                (
                    "mlp.gate_proj",
                    "ffn_gate",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.up_proj",
                    "ffn_up",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.down_proj",
                    "ffn_down",
                    if tp > 1 { Some(1u8) } else { None },
                ),
            ] {
                let (rows, cols, mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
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
            let (_, fpost) = st.load_norm_f32_direct(&format!("{lp}.mlp.post_fc2_norm.weight"))?;
            write_replicated_1d(writers, &format!("{bp}.post_ffw_norm.weight"), &fpost)?;
        } else {
            let (rr, rc, gate_w) = st.load_linear_f32_direct(&format!("{lp}.mlp.gate"))?;
            write_sharded_2d(
                writers,
                &format!("{bp}.ffn_gate_inp.weight"),
                rr,
                rc,
                &gate_w,
                DType::F32,
                None,
                None,
                None,
            )?;
            let bias_key = format!("{lp}.mlp.gate.e_score_correction_bias");
            if st.weight_map.contains_key(&bias_key) {
                let (_, bv) = st.load_f32_direct(&bias_key)?;
                write_replicated_1d(writers, &format!("{bp}.exp_probs_b.bias"), &bv)?;
            }
            for (hf_s, gg_s, axis) in [
                ("mlp.routed_expert_down_proj", "ffn_routed_down", None),
                ("mlp.routed_expert_up_proj", "ffn_routed_up", None),
                (
                    "mlp.shared_experts.gate_proj",
                    "ffn_gate_shexp",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.shared_experts.up_proj",
                    "ffn_up_shexp",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.shared_experts.down_proj",
                    "ffn_down_shexp",
                    if tp > 1 { Some(1u8) } else { None },
                ),
            ] {
                let (rows, cols, mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
                let gname = format!("{bp}.{gg_s}.weight");
                write_sharded_2d(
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
            let (_, cnorm) =
                st.load_norm_f32_direct(&format!("{lp}.mlp.combine_output_norm.weight"))?;
            write_replicated_1d(writers, &format!("{bp}.post_ffw_norm.weight"), &cnorm)?;

            // Stream 3D routed experts one expert at a time directly from disk.
            let gu_packed_key = format!("{lp}.mlp.experts.gate_up_proj_packed");
            let gu_float_key = format!("{lp}.mlp.experts.gate_up_proj");
            let gate_name = format!("{bp}.ffn_gate_exps.weight");
            let up_name = format!("{bp}.ffn_up_exps.weight");
            let down_name = format!("{bp}.ffn_down_exps.weight");
            let gate_dt = recipe.tensor_dtype(&gate_name, Some(l), n_layers, n_dense_lead);
            let up_dt = recipe.tensor_dtype(&up_name, Some(l), n_layers, n_dense_lead);
            let down_dt = recipe.tensor_dtype(&down_name, Some(l), n_layers, n_dense_lead);

            let is_int4 = st.weight_map.contains_key(&gu_packed_key);
            if !is_int4 && !st.weight_map.contains_key(&gu_float_key) {
                bail!("layer {l} missing both gate_up_proj_packed and gate_up_proj");
            }

            // gate_up_proj -> ffn_gate_exps + ffn_up_exps (shard axis 0).
            {
                let (gu_path, gu_meta, gu_off, _) = st.tensor_file_region(if is_int4 {
                    &gu_packed_key
                } else {
                    &gu_float_key
                })?;
                if gu_meta.shape.len() != 3 {
                    bail!(
                        "layer {l} expected 3D gate_up experts, got {:?}",
                        gu_meta.shape
                    );
                }
                let n_exp = gu_meta.shape[0];
                let rows_2x = gu_meta.shape[1];
                if !rows_2x.is_multiple_of(2) {
                    bail!("layer {l} gate_up rows {rows_2x} is not even");
                }
                let d_ff = rows_2x / 2;
                let (lat, gu_scale_opt) = if is_int4 {
                    let gs_key = format!("{lp}.mlp.experts.gate_up_proj_scale");
                    let (sp, sm, soff, _) = st.tensor_file_region(&gs_key)?;
                    if sm.shape.len() != 3 || sm.shape[0] != n_exp || sm.shape[1] != rows_2x {
                        bail!(
                            "layer {l} incompatible gate_up scale shape {:?} vs {:?}",
                            sm.shape,
                            gu_meta.shape
                        );
                    }
                    let s_elem = match sm.dtype.as_str() {
                        "F32" => 4usize,
                        "BF16" | "F16" => 2usize,
                        other => bail!("unsupported INT4 scale dtype {other}"),
                    };
                    let s_cols = sm.shape[2];
                    let s_exp_bytes = rows_2x * s_cols * s_elem;
                    (
                        gu_meta.shape[2] * 8,
                        Some((sp, sm.dtype, soff, s_cols, s_exp_bytes)),
                    )
                } else {
                    (gu_meta.shape[2], None)
                };
                if !d_ff.is_multiple_of(tp) {
                    bail!("layer {l} expert d_ff {d_ff} not divisible by tp={tp}");
                }
                let shard_rows = d_ff / tp;
                let g_eff_dt = safe_2d_dtype(gate_dt, shard_rows, lat);
                let u_eff_dt = safe_2d_dtype(up_dt, shard_rows, lat);
                let elem_bytes = if is_int4 {
                    4usize
                } else {
                    match gu_meta.dtype.as_str() {
                        "F32" => 4usize,
                        "BF16" | "F16" => 2usize,
                        other => bail!("unsupported 3D expert float dtype {other}"),
                    }
                };
                let p_exp_bytes = rows_2x * gu_meta.shape[2] * elem_bytes;
                let mut g_bufs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut u_bufs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut g_names = Vec::new();
                let mut u_names = Vec::new();
                let (mut g_pad, mut u_pad) = (0usize, 0usize);

                let mut gu_file = File::open(&gu_path)?;
                let mut gs_file = gu_scale_opt
                    .as_ref()
                    .map(|(sp, _, _, _, _)| File::open(sp))
                    .transpose()?;
                let mut p_buf = vec![0u8; p_exp_bytes];
                let mut s_buf = gu_scale_opt
                    .as_ref()
                    .map(|(_, _, _, _, sb)| vec![0u8; *sb])
                    .unwrap_or_default();

                for e in 0..n_exp {
                    gu_file.seek(SeekFrom::Start(gu_off + (e as u64) * (p_exp_bytes as u64)))?;
                    gu_file.read_exact(&mut p_buf)?;
                    let full_gu =
                        if let Some((_, ref s_dt, s_off, s_cols, s_exp_bytes)) = gu_scale_opt {
                            let f = gs_file.as_mut().unwrap();
                            f.seek(SeekFrom::Start(s_off + (e as u64) * (s_exp_bytes as u64)))?;
                            f.read_exact(&mut s_buf)?;
                            unpack_int4_i32_matrix(
                                &p_buf,
                                rows_2x,
                                gu_meta.shape[2],
                                s_dt,
                                &s_buf,
                                s_cols,
                            )?
                        } else {
                            decode_float_bytes(&gu_meta.dtype, &p_buf, &gu_float_key)?
                        };
                    let g_slice = &full_gu[..d_ff * lat];
                    let u_slice = &full_gu[d_ff * lat..];
                    let b32_g = active_block32_hessian_for(&gate_name, lat);
                    let b32_u = active_block32_hessian_for(&up_name, lat);
                    for rank in 0..tp {
                        let r0 = rank * shard_rows;
                        let imp_g =
                            imatrix.and_then(|t| t.row_importance(&gate_name, lat, Some(e)));
                        let imp_u = imatrix.and_then(|t| t.row_importance(&up_name, lat, Some(e)));
                        let hg = hessians
                            .and_then(|ha| ha.get_rotated(&gate_name, lat).transpose())
                            .transpose()?;
                        let hu = hessians
                            .and_then(|ha| ha.get_rotated(&up_name, lat).transpose())
                            .transpose()?;
                        let (gp, g_planes) = encode_plane_matrix_with_block32(
                            &g_slice[r0 * lat..(r0 + shard_rows) * lat],
                            shard_rows,
                            lat,
                            g_eff_dt,
                            imp_g.as_deref(),
                            hg.as_ref(),
                            b32_g.as_ref(),
                        )?;
                        let (up, u_planes) = encode_plane_matrix_with_block32(
                            &u_slice[r0 * lat..(r0 + shard_rows) * lat],
                            shard_rows,
                            lat,
                            u_eff_dt,
                            imp_u.as_deref(),
                            hu.as_ref(),
                            b32_u.as_ref(),
                        )?;
                        let gn = append_planes_to_rank(&mut g_bufs, rank, g_planes);
                        let un = append_planes_to_rank(&mut u_bufs, rank, u_planes);
                        if rank == 0 && e == 0 {
                            g_pad = gp;
                            u_pad = up;
                            g_names = gn;
                            u_names = un;
                        }
                    }
                }
                let axis_opt = if tp > 1 { Some(0u8) } else { None };
                for (rank, w) in writers.iter_mut().enumerate() {
                    let g_refs: Vec<(&str, &[u8])> = g_names
                        .iter()
                        .zip(&g_bufs[rank])
                        .map(|(&n, b)| (n, b.as_slice()))
                        .collect();
                    w.add_tensor(
                        &gate_name,
                        g_eff_dt,
                        vec![n_exp, shard_rows, lat],
                        g_pad,
                        axis_opt,
                        &g_refs,
                    )?;
                    let u_refs: Vec<(&str, &[u8])> = u_names
                        .iter()
                        .zip(&u_bufs[rank])
                        .map(|(&n, b)| (n, b.as_slice()))
                        .collect();
                    w.add_tensor(
                        &up_name,
                        u_eff_dt,
                        vec![n_exp, shard_rows, lat],
                        u_pad,
                        axis_opt,
                        &u_refs,
                    )?;
                }
            }

            // down_proj -> ffn_down_exps (shard axis 1).
            {
                let d_key = if is_int4 {
                    format!("{lp}.mlp.experts.down_proj_packed")
                } else {
                    format!("{lp}.mlp.experts.down_proj")
                };
                let (d_path, d_meta, d_off, _) = st.tensor_file_region(&d_key)?;
                if d_meta.shape.len() != 3 {
                    bail!("layer {l} expected 3D down experts, got {:?}", d_meta.shape);
                }
                let n_exp = d_meta.shape[0];
                let lat = d_meta.shape[1];
                let (d_ff, d_scale_opt) = if is_int4 {
                    let ds_key = format!("{lp}.mlp.experts.down_proj_scale");
                    let (sp, sm, soff, _) = st.tensor_file_region(&ds_key)?;
                    if sm.shape.len() != 3 || sm.shape[0] != n_exp || sm.shape[1] != lat {
                        bail!(
                            "layer {l} incompatible down scale shape {:?} vs {:?}",
                            sm.shape,
                            d_meta.shape
                        );
                    }
                    let s_elem = match sm.dtype.as_str() {
                        "F32" => 4usize,
                        "BF16" | "F16" => 2usize,
                        other => bail!("unsupported INT4 scale dtype {other}"),
                    };
                    let s_cols = sm.shape[2];
                    let s_exp_bytes = lat * s_cols * s_elem;
                    (
                        d_meta.shape[2] * 8,
                        Some((sp, sm.dtype, soff, s_cols, s_exp_bytes)),
                    )
                } else {
                    (d_meta.shape[2], None)
                };
                if !d_ff.is_multiple_of(tp) {
                    bail!("layer {l} down expert d_ff {d_ff} not divisible by tp={tp}");
                }
                let shard_cols = d_ff / tp;
                let d_eff_dt = safe_2d_dtype(down_dt, lat, shard_cols);
                let elem_bytes = if is_int4 {
                    4usize
                } else {
                    match d_meta.dtype.as_str() {
                        "F32" => 4usize,
                        "BF16" | "F16" => 2usize,
                        other => bail!("unsupported 3D expert float dtype {other}"),
                    }
                };
                let p_exp_bytes = lat * d_meta.shape[2] * elem_bytes;
                let mut d_bufs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut d_names = Vec::new();
                let mut d_pad = 0usize;

                let mut d_file = File::open(&d_path)?;
                let mut ds_file = d_scale_opt
                    .as_ref()
                    .map(|(sp, _, _, _, _)| File::open(sp))
                    .transpose()?;
                let mut p_buf = vec![0u8; p_exp_bytes];
                let mut s_buf = d_scale_opt
                    .as_ref()
                    .map(|(_, _, _, _, sb)| vec![0u8; *sb])
                    .unwrap_or_default();

                for e in 0..n_exp {
                    d_file.seek(SeekFrom::Start(d_off + (e as u64) * (p_exp_bytes as u64)))?;
                    d_file.read_exact(&mut p_buf)?;
                    let full_d = if let Some((_, ref s_dt, s_off, s_cols, s_exp_bytes)) =
                        d_scale_opt
                    {
                        let f = ds_file.as_mut().unwrap();
                        f.seek(SeekFrom::Start(s_off + (e as u64) * (s_exp_bytes as u64)))?;
                        f.read_exact(&mut s_buf)?;
                        unpack_int4_i32_matrix(&p_buf, lat, d_meta.shape[2], s_dt, &s_buf, s_cols)?
                    } else {
                        decode_float_bytes(&d_meta.dtype, &p_buf, &d_key)?
                    };
                    let b32_d = active_block32_hessian_for(&down_name, d_ff);
                    for rank in 0..tp {
                        let c0 = rank * shard_cols;
                        let sub = slice_cols(&full_d, lat, d_ff, c0, shard_cols);
                        let imp = imatrix.and_then(|t| {
                            t.shard_importance(&down_name, d_ff, c0, shard_cols, Some(e))
                        });
                        let hd = if tp == 1 {
                            hessians
                                .and_then(|ha| ha.get_rotated(&down_name, shard_cols).transpose())
                                .transpose()?
                        } else {
                            None
                        };
                        let b32_sub = if tp == 1 {
                            b32_d.clone()
                        } else {
                            b32_d
                                .as_ref()
                                .and_then(|hb| hb.slice_col_blocks(c0, shard_cols))
                        };
                        let (dp, d_planes) = encode_plane_matrix_with_block32(
                            &sub,
                            lat,
                            shard_cols,
                            d_eff_dt,
                            imp.as_deref(),
                            hd.as_ref(),
                            b32_sub.as_ref(),
                        )?;
                        let dn = append_planes_to_rank(&mut d_bufs, rank, d_planes);
                        if rank == 0 && e == 0 {
                            d_pad = dp;
                            d_names = dn;
                        }
                    }
                }
                let axis_opt = if tp > 1 { Some(1u8) } else { None };
                for (rank, w) in writers.iter_mut().enumerate() {
                    let d_refs: Vec<(&str, &[u8])> = d_names
                        .iter()
                        .zip(&d_bufs[rank])
                        .map(|(&n, b)| (n, b.as_slice()))
                        .collect();
                    w.add_tensor(
                        &down_name,
                        d_eff_dt,
                        vec![n_exp, lat, shard_cols],
                        d_pad,
                        axis_opt,
                        &d_refs,
                    )?;
                }
            }
        }
    }

    // Stream concatenated Engram embedding tables into engram.dubu in 65,536-row chunks.
    if !engram_table_regions.is_empty() {
        let cols = engram_table_regions[0].2.shape.get(1).copied().unwrap_or(0);
        if cols == 0 {
            bail!(
                "invalid Engram embedding shape {:?}",
                engram_table_regions[0].2.shape
            );
        }
        let mut total_rows = 0usize;
        for (name, _, meta, _, _) in &engram_table_regions {
            if meta.shape.len() != 2 || meta.shape[1] != cols {
                bail!(
                    "Engram embedding {name} shape {:?} does not match cols={cols}",
                    meta.shape
                );
            }
            total_rows += meta.shape[0];
        }
        let target_dt = if cols.is_multiple_of(32) {
            DType::Q8_0
        } else {
            DType::BF16
        };
        let eg_path = output_dir.join(crate::core::engram_filename());
        let mut ew = ShardWriter::create(
            &eg_path,
            config.arch.prefix(),
            0,
            1,
            "replicated",
            recipe.name(),
            serde_json::json!({
                "kind": "engram",
                "config": metadata_json.get("config").cloned().unwrap_or(Value::Null),
            }),
        )?;
        println!(
            "streaming {} Hy4.1-flash Engram tables ({total_rows}x{cols}, target={target_dt:?}) -> engram.dubu",
            engram_table_regions.len()
        );
        let _ = std::io::stdout().flush();

        let regions_ref = &engram_table_regions;
        ew.add_tensor_streaming_fn(
            "per_layer_token_embd.weight",
            target_dt,
            vec![total_rows, cols],
            total_rows,
            None,
            "data",
            |out| {
                const CHUNK_ROWS: usize = 65_536;
                for (name, path, meta, off, _len) in regions_ref {
                    let src_elem = match meta.dtype.as_str() {
                        "F32" => 4usize,
                        "BF16" | "F16" => 2usize,
                        other => {
                            return Err(CoreError::CacheError(format!(
                                "unsupported Engram table dtype {other} for {name}"
                            )));
                        }
                    };
                    let rows = meta.shape[0];
                    let row_src_bytes = cols * src_elem;
                    let mut src = File::open(path).map_err(|e| {
                        CoreError::CacheError(format!("open {}: {e}", path.display()))
                    })?;
                    src.seek(SeekFrom::Start(*off)).map_err(|e| {
                        CoreError::CacheError(format!("seek {}: {e}", path.display()))
                    })?;
                    let mut r_done = 0usize;
                    let mut raw_chunk = Vec::new();
                    while r_done < rows {
                        let n_r = (rows - r_done).min(CHUNK_ROWS);
                        raw_chunk.resize(n_r * row_src_bytes, 0u8);
                        src.read_exact(&mut raw_chunk).map_err(|e| {
                            CoreError::CacheError(format!("read {name} rows {r_done}..+{n_r}: {e}"))
                        })?;
                        if target_dt == DType::Q8_0 {
                            let f32_chunk = decode_float_bytes(&meta.dtype, &raw_chunk, name)
                                .map_err(|e| CoreError::CacheError(e.to_string()))?;
                            let q_rows: Vec<Vec<u8>> = f32_chunk
                                .par_chunks_exact(cols)
                                .map(quantize_q8_0_row)
                                .collect::<std::result::Result<Vec<_>, _>>()?;
                            for qr in q_rows {
                                out.write_all(&qr)
                                    .map_err(|e| CoreError::CacheError(e.to_string()))?;
                            }
                        } else if meta.dtype == "BF16" {
                            out.write_all(&raw_chunk)
                                .map_err(|e| CoreError::CacheError(e.to_string()))?;
                        } else {
                            let f32_chunk = decode_float_bytes(&meta.dtype, &raw_chunk, name)
                                .map_err(|e| CoreError::CacheError(e.to_string()))?;
                            let mut bf_bytes = Vec::with_capacity(f32_chunk.len() * 2);
                            for &v in &f32_chunk {
                                bf_bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                            }
                            out.write_all(&bf_bytes)
                                .map_err(|e| CoreError::CacheError(e.to_string()))?;
                        }
                        r_done += n_r;
                    }
                }
                Ok(())
            },
        )?;
        let header = ew.finish()?;
        let disk_bytes = std::fs::metadata(&eg_path)?.len();
        println!(
            "wrote {} ({} tensors, {:.2} GiB on disk)",
            eg_path.display(),
            header.tensors.len(),
            disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    Ok(())
}

/// Quantize an `inclusionAI/Ling-3.3-flash` (`bailing_moe_v3_vl` / `bailing_hybrid`) HF checkpoint
/// (FP8 E4M3 with 128x128 `weight_scale_inv` or BF16/F32) into `.dubu` TP shards.
/// Ignores the vision tower (`model.visual.*`, `linear_proj.*`).
pub(super) fn quantize_hf_ling3(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
    writers: &mut [ShardWriter],
) -> Result<()> {
    let tp = writers.len();
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let l3 = &config.frontier.ling3;
    let h = config.hidden_size;
    let nh = config.n_heads;
    let kv_lora = l3.kv_lora_rank;
    let qk_nope = l3.qk_nope_head_dim;
    let v_dim = l3.v_head_dim;

    if !nh.is_multiple_of(tp) || !l3.kda_num_heads.is_multiple_of(tp) {
        bail!(
            "Ling3 heads ({nh}, kda={}) not divisible by tp={tp}",
            l3.kda_num_heads
        );
    }
    let local_nh = nh / tp;
    let kda_local_nh = l3.kda_num_heads / tp;
    let kda_d = l3.kda_head_dim;
    let kda_ck = l3.kda_conv_kernel;

    // Embeddings (model.word_embeddings), LM head (lm_head), final norm (model.norm).
    {
        let emb_base = st
            .resolve_linear_base(&["model.word_embeddings", "model.embed_tokens"])
            .context("missing Ling3 word_embeddings")?;
        let (r, c, w) = st.load_linear_f32_direct(&emb_base)?;
        if tp > 1 && !r.is_multiple_of(tp) {
            bail!("token_embd rows {r} not divisible by tp={tp}");
        }
        write_sharded_2d(
            writers,
            "token_embd.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("token_embd.weight", None, n_layers, n_dense_lead),
            if tp > 1 { Some(0) } else { None },
            imatrix,
            hessians,
        )?;
    }
    if !config.tie_word_embeddings {
        let head_base = st
            .resolve_linear_base(&["lm_head"])
            .context("missing Ling3 lm_head")?;
        let (r, c, w) = st.load_linear_f32_direct(&head_base)?;
        if tp > 1 && !r.is_multiple_of(tp) {
            bail!("lm_head rows {r} not divisible by tp={tp}");
        }
        write_sharded_2d(
            writers,
            "output.weight",
            r,
            c,
            &w,
            recipe.tensor_dtype("output.weight", None, n_layers, n_dense_lead),
            if tp > 1 { Some(0) } else { None },
            imatrix,
            hessians,
        )?;
    }
    {
        let (_, onorm) = st.load_norm_f32_direct("model.norm.weight")?;
        write_replicated_1d(writers, "output_norm.weight", &onorm)?;
    }

    let write_vec_sharded_f32 =
        |writers: &mut [ShardWriter], name: &str, vals: &[f32]| -> Result<()> {
            let tp = writers.len();
            if tp > 1 && !vals.len().is_multiple_of(tp) {
                bail!("{name} len {} not divisible by tp={tp}", vals.len());
            }
            let chunk = vals.len() / tp;
            let axis_opt = if tp > 1 { Some(0u8) } else { None };
            for (rank, w) in writers.iter_mut().enumerate() {
                let sl = &vals[rank * chunk..(rank + 1) * chunk];
                let bytes = bytemuck::cast_slice::<f32, u8>(sl);
                w.add_tensor(
                    name,
                    DType::F32,
                    vec![chunk],
                    chunk,
                    axis_opt,
                    &[("data", bytes)],
                )?;
            }
            Ok(())
        };

    let write_head_transposed_3d = |writers: &mut [ShardWriter],
                                    src_key: &str,
                                    dst_name: &str,
                                    n_heads_tot: usize,
                                    in_dim: usize,
                                    out_dim: usize,
                                    dt: DType|
     -> Result<()> {
        let (shape, raw) = st.load_f32_direct(src_key)?;
        if shape != [n_heads_tot, in_dim, out_dim] {
            bail!(
                "unexpected shape {shape:?} for {src_key}, expected [{n_heads_tot}, {in_dim}, {out_dim}]"
            );
        }
        let eff_dt = safe_2d_dtype(dt, local_nh * out_dim, in_dim);
        let axis_opt = if tp > 1 { Some(0u8) } else { None };
        let mut head_mat = vec![0.0f32; local_nh * out_dim * in_dim];
        for (rank, w) in writers.iter_mut().enumerate() {
            for lh in 0..local_nh {
                let gh = rank * local_nh + lh;
                let src_base = gh * in_dim * out_dim;
                let dst_base = lh * out_dim * in_dim;
                for i in 0..in_dim {
                    for o in 0..out_dim {
                        head_mat[dst_base + o * in_dim + i] = raw[src_base + i * out_dim + o];
                    }
                }
            }
            let (pad, planes) =
                encode_plane_matrix(&head_mat, local_nh * out_dim, in_dim, eff_dt, None, None)?;
            let refs: Vec<(&str, &[u8])> = planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
            w.add_tensor(
                dst_name,
                eff_dt,
                vec![local_nh * out_dim, in_dim],
                pad,
                axis_opt,
                &refs,
            )?;
        }
        Ok(())
    };

    for l in 0..n_layers {
        println!("quantizing Ling-3.3 layer {}/{}...", l + 1, n_layers);
        let _ = std::io::stdout().flush();
        let lp = format!("model.layers.{l}");
        let (_, an) = st.load_norm_f32_direct(&format!("{lp}.input_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.attn_norm.weight"), &an)?;
        let (_, fnm) = st.load_norm_f32_direct(&format!("{lp}.post_attention_layernorm.weight"))?;
        write_replicated_1d(writers, &format!("blk.{l}.ffn_norm.weight"), &fnm)?;

        if l3.is_csa_layer(l) {
            for (src_s, dst_s, axis) in [
                ("attention.q_a_proj", "attn_q_a", None),
                (
                    "attention.q_b_proj",
                    "attn_q_b",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                ("attention.kv_a_proj_with_mqa", "attn_kv_a_mqa", None),
                (
                    "attention.g_proj",
                    "attn_gate",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.dense",
                    "attn_output",
                    if tp > 1 { Some(1u8) } else { None },
                ),
                ("attention.indexer.wq_b", "indexer.attn_q_b", None),
                ("attention.indexer.wk", "indexer.attn_k", None),
                ("attention.indexer.wk_gate", "indexer.attn_k_gate", None),
                ("attention.indexer.weights_proj", "indexer.proj", None),
            ] {
                let (r, c, w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                let dt = if dst_s == "attn_gate" {
                    DType::F32
                } else {
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead)
                };
                write_sharded_2d(writers, &gname, r, c, &w, dt, axis, imatrix, hessians)?;
            }
            let (_, qan) =
                st.load_norm_f32_direct(&format!("{lp}.attention.q_a_layernorm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_q_a_norm.weight"), &qan)?;
            let (_, kvan) =
                st.load_norm_f32_direct(&format!("{lp}.attention.kv_a_layernorm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_kv_a_norm.weight"), &kvan)?;
            let (_, iknw) = st.load_f32_direct(&format!("{lp}.attention.indexer.k_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.indexer.k_norm.weight"), &iknw)?;
            let (_, iknb) = st.load_f32_direct(&format!("{lp}.attention.indexer.k_norm.bias"))?;
            write_replicated_1d(writers, &format!("blk.{l}.indexer.k_norm.bias"), &iknb)?;
            let (_, ape) = st.load_f32_direct(&format!("{lp}.attention.indexer.wk_gate_ape"))?;
            write_replicated_1d(
                writers,
                &format!("blk.{l}.indexer.attn_k_gate_ape.weight"),
                &ape,
            )?;

            write_head_transposed_3d(
                writers,
                &format!("{lp}.attention.w_kc"),
                &format!("blk.{l}.attn_k_b.weight"),
                nh,
                qk_nope,
                kv_lora,
                DType::Q8_0,
            )?;
            write_head_transposed_3d(
                writers,
                &format!("{lp}.attention.w_vc"),
                &format!("blk.{l}.attn_v_b.weight"),
                nh,
                kv_lora,
                v_dim,
                DType::Q8_0,
            )?;
        } else {
            for (src_s, dst_s, axis) in [
                (
                    "attention.q_proj",
                    "attn_q",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.k_proj",
                    "attn_k",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.v_proj",
                    "attn_v",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.f_proj",
                    "attn_f",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.g_proj",
                    "attn_g",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.b_proj",
                    "attn_b",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "attention.o_proj",
                    "attn_output",
                    if tp > 1 { Some(1u8) } else { None },
                ),
            ] {
                let (r, c, w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    r,
                    c,
                    &w,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                    hessians,
                )?;
            }
            for (src_s, dst_s) in [
                ("attention.q_conv1d.weight", "attn_q_conv1d.weight"),
                ("attention.k_conv1d.weight", "attn_k_conv1d.weight"),
                ("attention.v_conv1d.weight", "attn_v_conv1d.weight"),
            ] {
                let (_, vals) = st.load_f32_direct(&format!("{lp}.{src_s}"))?;
                let expected = l3.kda_num_heads * kda_d * kda_ck;
                if vals.len() != expected {
                    bail!("{lp}.{src_s} len {} != expected {expected}", vals.len());
                }
                let local_ch = kda_local_nh * kda_d;
                let chunk = local_ch * kda_ck;
                let axis_opt = if tp > 1 { Some(0u8) } else { None };
                for (rank, w) in writers.iter_mut().enumerate() {
                    let sl = &vals[rank * chunk..(rank + 1) * chunk];
                    let bytes = bytemuck::cast_slice::<f32, u8>(sl);
                    w.add_tensor(
                        format!("blk.{l}.{dst_s}"),
                        DType::F32,
                        vec![local_ch, kda_ck],
                        local_ch,
                        axis_opt,
                        &[("data", bytes)],
                    )?;
                }
            }
            let (_, alog) = st.load_f32_direct(&format!("{lp}.attention.A_log"))?;
            write_vec_sharded_f32(writers, &format!("blk.{l}.attn_a_log.weight"), &alog)?;
            let (_, dtb) = st.load_f32_direct(&format!("{lp}.attention.dt_bias"))?;
            write_vec_sharded_f32(writers, &format!("blk.{l}.attn_dt_bias.weight"), &dtb)?;
            let (_, onrm) = st.load_f32_direct(&format!("{lp}.attention.o_norm.weight"))?;
            write_replicated_1d(writers, &format!("blk.{l}.attn_o_norm.weight"), &onrm)?;
        }

        if l < n_dense_lead || config.n_experts == 0 {
            for (src_s, dst_s, axis) in [
                (
                    "mlp.gate_proj",
                    "ffn_gate",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.up_proj",
                    "ffn_up",
                    if tp > 1 { Some(0u8) } else { None },
                ),
                (
                    "mlp.down_proj",
                    "ffn_down",
                    if tp > 1 { Some(1u8) } else { None },
                ),
            ] {
                let (r, c, w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                write_sharded_2d(
                    writers,
                    &gname,
                    r,
                    c,
                    &w,
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                    axis,
                    imatrix,
                    hessians,
                )?;
            }
        } else {
            let (rr, rc, rw) = st.load_linear_f32_direct(&format!("{lp}.mlp.gate"))?;
            write_sharded_2d(
                writers,
                &format!("blk.{l}.ffn_gate_inp.weight"),
                rr,
                rc,
                &rw,
                DType::F32,
                None,
                None,
                None,
            )?;
            if st
                .weight_map
                .contains_key(&format!("{lp}.mlp.gate.expert_bias"))
            {
                let (_, eb) = st.load_f32_direct(&format!("{lp}.mlp.gate.expert_bias"))?;
                write_replicated_1d(writers, &format!("blk.{l}.ffn_gate_inp.bias"), &eb)?;
            }

            if st
                .weight_map
                .contains_key(&format!("{lp}.mlp.shared_experts.gate_proj.weight"))
            {
                for (src_s, dst_s, axis) in [
                    (
                        "mlp.shared_experts.gate_proj",
                        "ffn_gate_shexp",
                        if tp > 1 { Some(0u8) } else { None },
                    ),
                    (
                        "mlp.shared_experts.up_proj",
                        "ffn_up_shexp",
                        if tp > 1 { Some(0u8) } else { None },
                    ),
                    (
                        "mlp.shared_experts.down_proj",
                        "ffn_down_shexp",
                        if tp > 1 { Some(1u8) } else { None },
                    ),
                ] {
                    let (r, c, w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                    let gname = format!("blk.{l}.{dst_s}.weight");
                    write_sharded_2d(
                        writers,
                        &gname,
                        r,
                        c,
                        &w,
                        recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead),
                        axis,
                        imatrix,
                        hessians,
                    )?;
                }
            }

            let n_exp = config.n_experts;
            let ex_inter = config.expert_intermediate_size;
            let axis_opt = if tp > 1 { Some(0u8) } else { None };
            for (proj_src, proj_dst, shard_rows_axis) in [
                ("gate_proj", "ffn_gate_exps", true),
                ("up_proj", "ffn_up_exps", true),
                ("down_proj", "ffn_down_exps", false),
            ] {
                let gname = format!("blk.{l}.{proj_dst}.weight");
                let raw_dt = recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead);
                let (full_r, full_c, local_r, local_c) = if shard_rows_axis {
                    if !ex_inter.is_multiple_of(tp) {
                        bail!("layer {l} expert_inter {ex_inter} not divisible by tp={tp}");
                    }
                    (ex_inter, h, ex_inter / tp, h)
                } else {
                    if !ex_inter.is_multiple_of(tp) {
                        bail!("layer {l} expert_inter {ex_inter} not divisible by tp={tp}");
                    }
                    (h, ex_inter, h, ex_inter / tp)
                };
                let eff_dt = safe_2d_dtype(raw_dt, local_r, local_c);
                let mut rank_bufs: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut pnames = Vec::new();
                let mut padded_r = local_r;
                let mut shard_scratch = vec![0.0f32; local_r * local_c];

                let b32_full = active_block32_hessian_for(&gname, full_c);
                for e in 0..n_exp {
                    let base = format!("{lp}.mlp.experts.{e}.{proj_src}");
                    let (r, c, w) = st.load_linear_f32_direct(&base)?;
                    if r != full_r || c != full_c {
                        bail!("{base} shape [{r},{c}] != expected [{full_r},{full_c}]");
                    }
                    for rank in 0..tp {
                        let (mat_slice, b32_sub): (
                            &[f32],
                            Option<crate::quant::Block32RotatedHessian>,
                        ) = if tp == 1 {
                            (&w, b32_full.clone())
                        } else if shard_rows_axis {
                            let r0 = rank * local_r;
                            (&w[r0 * local_c..(r0 + local_r) * local_c], b32_full.clone())
                        } else {
                            let c0 = rank * local_c;
                            for row in 0..local_r {
                                let src = &w[row * full_c + c0..row * full_c + c0 + local_c];
                                let dst = &mut shard_scratch[row * local_c..(row + 1) * local_c];
                                dst.copy_from_slice(src);
                            }
                            (
                                &shard_scratch,
                                b32_full
                                    .as_ref()
                                    .and_then(|hb| hb.slice_col_blocks(c0, local_c)),
                            )
                        };
                        let imp = imatrix.and_then(|t| t.row_importance(&gname, local_c, Some(e)));
                        let hmat = hessians
                            .and_then(|ha| ha.get_rotated(&gname, local_c).transpose())
                            .transpose()?;
                        let (pr, planes) = encode_plane_matrix_with_block32(
                            mat_slice,
                            local_r,
                            local_c,
                            eff_dt,
                            imp.as_deref(),
                            hmat.as_ref(),
                            b32_sub.as_ref(),
                        )?;
                        let ns = append_planes_to_rank(&mut rank_bufs, rank, planes);
                        if rank == 0 && e == 0 {
                            padded_r = pr;
                            pnames = ns;
                        }
                    }
                }
                for (rank, w) in writers.iter_mut().enumerate() {
                    let refs: Vec<(&str, &[u8])> = pnames
                        .iter()
                        .zip(&rank_bufs[rank])
                        .map(|(&n, b)| (n, b.as_slice()))
                        .collect();
                    w.add_tensor(
                        &gname,
                        eff_dt,
                        vec![n_exp, local_r, local_c],
                        padded_r,
                        axis_opt,
                        &refs,
                    )?;
                }
            }
        }
    }
    Ok(())
}
