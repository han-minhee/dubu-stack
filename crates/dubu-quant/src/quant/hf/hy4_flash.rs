use anyhow::{Context, Result, bail};
use dubu_core::core::{
    CoreError, DType, HessianArchive, ImatrixTable, ShardWriter, quantize_q8_0_row,
};
use dubu_models::models::ModelConfig;
use half::bf16;
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use super::super::recipe::*;
use super::super::*;
use super::append_planes_to_rank;

pub(in crate::quant) fn quantize_hf_hy4_flash(
    qctx: &QuantContext,
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    recipe: &ResolvedRecipe,
    imatrix: Option<&ImatrixTable>,
    hessians: Option<&HessianArchive>,
    writers: &mut [ShardWriter],
    output_dir: &Path,
    metadata_json: &Value,
    lora: Option<&BTreeMap<String, HostLoraPair>>,
    lora_matched: &mut BTreeSet<String>,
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
            qctx,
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
            qctx,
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
        qctx,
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
                qctx,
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
        if hy.engram_layers.contains(&l) {
            if !st.weight_map.contains_key(&eg_val_w) {
                bail!("layer {l} missing Engram value_proj weight {eg_val_w}");
            }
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
                if kb.len() != h {
                    bail!(
                        "layer {l} engram key_projs.{s} bias len {} != hidden_size {h}",
                        kb.len()
                    );
                }
                kv_b_cat.extend_from_slice(&kb);
            }
            let vbase = format!("{lp}.engram_layer.value_proj");
            let (vr, vc, vw) = st.load_linear_f32_direct(&vbase)?;
            if vr != h || vc != engram_size {
                bail!("layer {l} engram value_proj shape ({vr},{vc}) != ({h},{engram_size})");
            }
            kv_w_cat.extend_from_slice(&vw);
            let (_, vb) = st.load_f32_direct(&format!("{vbase}.bias"))?;
            if vb.len() != h {
                bail!(
                    "layer {l} engram value_proj bias len {} != hidden_size {h}",
                    vb.len()
                );
            }
            kv_b_cat.extend_from_slice(&vb);
            if kv_w_cat.len() != (hc + 1) * h * engram_size {
                bail!(
                    "layer {l} engram_kv weight concat len {} != {}",
                    kv_w_cat.len(),
                    (hc + 1) * h * engram_size
                );
            }
            if kv_b_cat.len() != (hc + 1) * h {
                bail!(
                    "layer {l} engram_kv bias concat len {} != {}",
                    kv_b_cat.len(),
                    (hc + 1) * h
                );
            }

            let kv_name = format!("{bp}.engram_kv.weight");
            write_sharded_2d(
                qctx,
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
            if gate_cat.len() != hc * h {
                bail!(
                    "layer {l} engram_gate concat len {} != {}",
                    gate_cat.len(),
                    hc * h
                );
            }
            write_replicated_1d(writers, &format!("{bp}.engram_gate.weight"), &gate_cat)?;

            let mut lnorm_cat = Vec::with_capacity(n_eng_cols * hy.engram_ple_dim);
            for c in 0..n_eng_cols {
                let (_, ln) = st.load_norm_f32_direct(&format!(
                    "{lp}.engram_layer.lookup_per_head_norms.{c}.weight"
                ))?;
                if ln.len() != hy.engram_ple_dim {
                    bail!(
                        "layer {l} engram lookup_per_head_norms.{c} len {} != engram_ple_dim {}",
                        ln.len(),
                        hy.engram_ple_dim
                    );
                }
                lnorm_cat.extend_from_slice(&ln);
            }
            if lnorm_cat.len() != n_eng_cols * hy.engram_ple_dim {
                bail!(
                    "layer {l} engram_lookup_norm concat len {} != {}",
                    lnorm_cat.len(),
                    n_eng_cols * hy.engram_ple_dim
                );
            }
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_lookup_norm.weight"),
                &lnorm_cat,
            )?;

            let (_, pre_gamma) =
                st.load_f32_direct(&format!("{lp}.engram_layer.unified_pre_gamma"))?;
            if pre_gamma.len() != h {
                bail!(
                    "layer {l} engram unified_pre_gamma len {} != hidden_size {h}",
                    pre_gamma.len()
                );
            }
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_pre_gamma.weight"),
                &pre_gamma,
            )?;

            let mut hc_scale_cat = Vec::with_capacity(hc * h);
            for s in 0..hc {
                let (_, hs) =
                    st.load_f32_direct(&format!("{lp}.engram_layer.unified_per_hc_scales.{s}"))?;
                if hs.len() != h {
                    bail!(
                        "layer {l} engram unified_per_hc_scales.{s} len {} != hidden_size {h}",
                        hs.len()
                    );
                }
                hc_scale_cat.extend_from_slice(&hs);
            }
            if hc_scale_cat.len() != hc * h {
                bail!(
                    "layer {l} engram_hc_scale concat len {} != {}",
                    hc_scale_cat.len(),
                    hc * h
                );
            }
            write_replicated_1d(
                writers,
                &format!("{bp}.engram_hc_scale.weight"),
                &hc_scale_cat,
            )?;

            let emb_key = format!("{lp}.engram_layer.multi_head_embedding.embedding.weight");
            if !st.weight_map.contains_key(&emb_key) {
                bail!("layer {l} missing Engram embedding weight {emb_key}");
            }
            let (epath, emeta, eoff, elen) = st.tensor_file_region(&emb_key)?;
            engram_table_regions.push((emb_key, epath, emeta, eoff, elen));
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
            let (rows, cols, mut mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
            let gname = format!("{bp}.{gg_s}.weight");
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
                    qctx,
                    &kb_name,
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
                    qctx,
                    &vb_name,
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
                    qctx, writers, &gname, rows, cols, &mat, dt, None, imatrix, hessians,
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
                let (rows, cols, mut mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
                let gname = format!("{bp}.{gg_s}.weight");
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
            let (_, fpost) = st.load_norm_f32_direct(&format!("{lp}.mlp.post_fc2_norm.weight"))?;
            write_replicated_1d(writers, &format!("{bp}.post_ffw_norm.weight"), &fpost)?;
        } else {
            let (rr, rc, gate_w) = st.load_linear_f32_direct(&format!("{lp}.mlp.gate"))?;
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
                let (rows, cols, mut mat) = st.load_linear_f32_direct(&format!("{lp}.{hf_s}"))?;
                let gname = format!("{bp}.{gg_s}.weight");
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
                            let f = gs_file.as_mut().with_context(|| {
                                format!("layer {l} missing gate/up INT4 scale file handle")
                            })?;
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
                    let b32_g = qctx.block32_hessian_for(&gate_name, lat);
                    let b32_u = qctx.block32_hessian_for(&up_name, lat);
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
                            qctx,
                            &gate_name,
                            &g_slice[r0 * lat..(r0 + shard_rows) * lat],
                            shard_rows,
                            lat,
                            g_eff_dt,
                            imp_g.as_deref(),
                            hg.as_ref(),
                            b32_g.as_ref(),
                        )?;
                        let (up, u_planes) = encode_plane_matrix_with_block32(
                            qctx,
                            &up_name,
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
                        let f = ds_file.as_mut().with_context(|| {
                            format!("layer {l} missing down INT4 scale file handle")
                        })?;
                        f.seek(SeekFrom::Start(s_off + (e as u64) * (s_exp_bytes as u64)))?;
                        f.read_exact(&mut s_buf)?;
                        unpack_int4_i32_matrix(&p_buf, lat, d_meta.shape[2], s_dt, &s_buf, s_cols)?
                    } else {
                        decode_float_bytes(&d_meta.dtype, &p_buf, &d_key)?
                    };
                    let b32_d = qctx.block32_hessian_for(&down_name, d_ff);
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
                            qctx,
                            &down_name,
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
        let eg_path = output_dir.join(dubu_core::core::engram_filename());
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
