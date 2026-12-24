use crate::core::{DType, ImatrixTable, ShardStreamingPlane, ShardWriter};
use crate::models::{HostLoraPair, ModelConfig};
use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;

use super::recipe::*;
use super::*;

pub(super) fn quantize_hf_model(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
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
                    for rank in 0..tp {
                        let (sr, sc, sub, imp) = if axis == 0 {
                            let s = erows / tp;
                            let r0 = rank * s;
                            let imp =
                                imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
                            (s, ecols, mat[r0 * ecols..(r0 + s) * ecols].to_vec(), imp)
                        } else {
                            let s = ecols / tp;
                            let c0 = rank * s;
                            let imp = imatrix
                                .and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                            (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp)
                        };
                        let (padded, planes) =
                            encode_plane_matrix(&sub, sr, sc, dt, imp.as_deref())?;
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
                    let (padded, planes) = encode_plane_matrix(sub, o_group_rank, woa_c, dt, None)?;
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
                for rank in 0..tp {
                    let (sr, sc, sub, imp) = if axis == 0 {
                        let s = erows / tp;
                        let r0 = rank * s;
                        let imp = imatrix.and_then(|t| t.row_importance(&gname, ecols, Some(e)));
                        (s, ecols, mat[r0 * ecols..(r0 + s) * ecols].to_vec(), imp)
                    } else {
                        let s = ecols / tp;
                        let c0 = rank * s;
                        let imp =
                            imatrix.and_then(|t| t.shard_importance(&gname, ecols, c0, s, Some(e)));
                        (erows, s, slice_cols(&mat, erows, ecols, c0, s), imp)
                    };
                    let (padded, planes) = encode_plane_matrix(&sub, sr, sc, dt, imp.as_deref())?;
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
