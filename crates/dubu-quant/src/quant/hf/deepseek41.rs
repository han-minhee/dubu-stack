use anyhow::{Context, Result, bail};
use dubu_core::core::{DType, HessianArchive, ImatrixTable, ShardStreamingPlane, ShardWriter};
use dubu_models::models::ModelConfig;
use serde_json::Value;
use std::io::Write;
use std::path::Path;

use super::super::recipe::*;
use super::super::*;

pub(in crate::quant) fn quantize_hf_deepseek41(
    qctx: &QuantContext,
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
            qctx,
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
            qctx,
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
                    let (padded, planes) = encode_plane_matrix(
                        qctx,
                        &gname,
                        sub,
                        o_group_rank,
                        woa_c,
                        dt,
                        None,
                        None,
                    )?;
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
                    qctx,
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
                qctx,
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
                let eg_path = output_dir.join(dubu_core::core::engram_filename());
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
            let writer = engram_writer
                .as_mut()
                .context("engram shard writer not initialized")?;
            writer.add_tensor_streaming(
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
                qctx,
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
            qctx,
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
                    qctx,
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
                let b32_full = qctx.block32_hessian_for(&gname, ecols);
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

    if let Some(ew) = engram_writer {
        let header = ew.finish()?;
        let eg_path = output_dir.join(dubu_core::core::engram_filename());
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
