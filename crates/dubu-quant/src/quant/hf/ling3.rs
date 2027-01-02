use anyhow::{Context, Result, bail};
use dubu_core::core::{DType, HessianArchive, ImatrixTable, ShardWriter};
use dubu_models::models::ModelConfig;
use std::io::Write;

use super::super::recipe::*;
use super::super::*;

/// Quantize an `inclusionAI/Ling-3.3-flash` (`bailing_moe_v3_vl` / `bailing_hybrid`) HF checkpoint
/// (FP8 E4M3 with 128x128 `weight_scale_inv` or BF16/F32) into `.dubu` TP shards.
/// Ignores the vision tower (`model.visual.*`, `linear_proj.*`).
pub(in crate::quant) fn quantize_hf_ling3(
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
            .resolve_linear_base(&["lm_head"])
            .context("missing Ling3 lm_head")?;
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
            let (pad, planes) = encode_plane_matrix(
                qctx,
                dst_name,
                &head_mat,
                local_nh * out_dim,
                in_dim,
                eff_dt,
                None,
                None,
            )?;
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
                let (r, c, mut w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                maybe_fold_lora_2d(&gname, &mut w, r, c, lora, lora_matched)?;
                let dt = if dst_s == "attn_gate" {
                    DType::F32
                } else {
                    recipe.tensor_dtype(&gname, Some(l), n_layers, n_dense_lead)
                };
                write_sharded_2d(qctx, writers, &gname, r, c, &w, dt, axis, imatrix, hessians)?;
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
                let (r, c, mut w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                maybe_fold_lora_2d(&gname, &mut w, r, c, lora, lora_matched)?;
                write_sharded_2d(
                    qctx,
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
                let (r, c, mut w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                let gname = format!("blk.{l}.{dst_s}.weight");
                maybe_fold_lora_2d(&gname, &mut w, r, c, lora, lora_matched)?;
                write_sharded_2d(
                    qctx,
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
                qctx,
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
                    let (r, c, mut w) = st.load_linear_f32_direct(&format!("{lp}.{src_s}"))?;
                    let gname = format!("blk.{l}.{dst_s}.weight");
                    maybe_fold_lora_2d(&gname, &mut w, r, c, lora, lora_matched)?;
                    write_sharded_2d(
                        qctx,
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

                let b32_full = qctx.block32_hessian_for(&gname, full_c);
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
                            qctx,
                            &gname,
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
