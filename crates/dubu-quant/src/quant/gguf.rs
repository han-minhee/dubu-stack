use anyhow::{Result, bail};
use dubu_core::core::{DType, HessianArchive, ImatrixTable, ShardWriter, dequantize_row};
use dubu_core::gguf::{GgmlType, GgufFile};
use dubu_models::models::{HostLoraPair, ModelArch, ModelConfig};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use super::recipe::*;
use super::*;

fn extend_rank_planes(
    dst: &mut Vec<Vec<u8>>,
    planes: &[(&'static str, Vec<u8>)],
    tensor_name: &str,
) -> Result<()> {
    if planes.is_empty() {
        bail!("empty plane list for {tensor_name}");
    }
    if dst.is_empty() {
        dst.resize_with(planes.len(), Vec::new);
    } else if dst.len() != planes.len() {
        bail!(
            "plane count changed for {tensor_name}: expected {}, got {}",
            dst.len(),
            planes.len()
        );
    }
    for (buf, (_, bytes)) in dst.iter_mut().zip(planes.iter()) {
        buf.extend_from_slice(bytes);
    }
    Ok(())
}

fn assemble_plane_refs<'a>(
    names: &[&'static str],
    planes_by_rank: &'a [Vec<Vec<u8>>],
    rank: usize,
) -> Result<Vec<(&'static str, &'a [u8])>> {
    let Some(rank_planes) = planes_by_rank.get(rank) else {
        return Ok(Vec::new());
    };
    if names.len() != rank_planes.len() {
        bail!(
            "plane name/buffer count mismatch for rank {rank}: {} names vs {} buffers",
            names.len(),
            rank_planes.len()
        );
    }
    Ok(names
        .iter()
        .zip(rank_planes.iter())
        .map(|(&name, buf)| (name, buf.as_slice()))
        .collect())
}

pub(super) fn load_gguf_2d_f32(gguf: &GgufFile, name: &str) -> Result<(usize, usize, Vec<f32>)> {
    let info = gguf.tensor_info(name)?;
    let (rows, cols) = info.matrix_shape()?;
    let dtype = info.ggml_type.to_dtype()?;
    let bytes = gguf.tensor_bytes(name)?;
    let row_bytes = dtype.row_bytes(cols)?;
    let mut out = vec![0.0f32; rows * cols];
    out.par_chunks_mut(cols)
        .enumerate()
        .try_for_each(|(r, dst)| {
            dequantize_row(dtype, &bytes[r * row_bytes..(r + 1) * row_bytes], dst)
        })?;
    Ok((rows, cols, out))
}

pub(super) fn quantize_gguf_model(
    qctx: &QuantContext,
    gguf: &GgufFile,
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
    for (name, info) in &gguf.tensors {
        let layer_idx = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        if layer_idx.is_some_and(|l| l >= n_layers) {
            continue;
        }
        if info.dims.len() == 1 {
            if name.contains("_exps.scale") {
                continue;
            }
            let n = info.dims[0];
            let bytes = gguf.tensor_bytes(name)?;
            let dt = info.ggml_type.to_dtype()?;
            let mut vals = vec![0.0f32; n];
            dequantize_row(dt, bytes, &mut vals)?;
            if tp > 1
                && (name.ends_with(".attn_k_conv.weight")
                    || name.ends_with(".attn_v_conv.weight")
                    || (matches!(config.arch, ModelArch::Ernie55 | ModelArch::Hy4Flash)
                        && name.ends_with(".attn_sinks.weight"))
                    || (config.arch == ModelArch::NemoChonk
                        && (name.ends_with(".ssm_a")
                            || name.ends_with(".ssm_a.weight")
                            || name.ends_with(".ssm_dt.bias")
                            || name.ends_with(".ssm_dt_b.weight")
                            || name.ends_with(".ssm_norm.weight"))))
            {
                if !n.is_multiple_of(tp) {
                    bail!("tensor {name} len {n} not divisible by TP={tp}");
                }
                let slice_len = n / tp;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let sub = &vals[rank * slice_len..(rank + 1) * slice_len];
                    let raw_sub = bytemuck::cast_slice(sub);
                    w.add_tensor(
                        name,
                        DType::F32,
                        vec![slice_len],
                        slice_len,
                        Some(0),
                        &[("data", raw_sub)],
                    )?;
                }
            } else {
                write_replicated_1d(writers, name, &vals)?;
            }
            continue;
        }
        if config.arch == ModelArch::Hy4Flash
            && info.dims.len() == 3
            && (name.ends_with(".attn_k_b.weight") || name.ends_with(".attn_v_b.weight"))
        {
            let cols = info.dims[0];
            let rows_per_head = info.dims[1];
            let total_heads = info.dims[2];
            if !total_heads.is_multiple_of(tp) {
                bail!("tensor {name} heads {total_heads} not divisible by TP={tp}");
            }
            let local_nh = total_heads / tp;
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let slice_bytes = rows_per_head * row_bytes;
            let total_rows = local_nh * rows_per_head;
            // hy4_batched_head_proj only supports Q8_0SoA or F32.
            let target_dt = if cols.is_multiple_of(32) {
                DType::Q8_0
            } else {
                DType::F32
            };
            let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
            let h_rot = hessians
                .and_then(|ha| ha.get_rotated(name, cols).transpose())
                .transpose()?;
            for (rank, w) in writers.iter_mut().enumerate() {
                let h_start = rank * local_nh;
                let mut mat = vec![0.0f32; total_rows * cols];
                for h_loc in 0..local_nh {
                    let sraw =
                        &raw[(h_start + h_loc) * slice_bytes..(h_start + h_loc + 1) * slice_bytes];
                    let dst_slice =
                        &mut mat[h_loc * rows_per_head * cols..(h_loc + 1) * rows_per_head * cols];
                    dst_slice
                        .par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &sraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                }
                let (padded, planes) = encode_plane_matrix(
                    qctx,
                    name,
                    &mat,
                    total_rows,
                    cols,
                    target_dt,
                    imp.as_deref(),
                    h_rot.as_ref(),
                )?;
                let refs: Vec<(&str, &[u8])> =
                    planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                w.add_tensor(
                    name,
                    target_dt,
                    vec![total_rows, cols],
                    padded,
                    if tp > 1 { Some(0) } else { None },
                    &refs,
                )?;
            }
            continue;
        }
        if config.arch == ModelArch::Ernie55
            && ((info.dims.len() == 3
                && (name.ends_with(".attn_output_a.weight")
                    || name.ends_with(".attn_k_b.weight")
                    || name.ends_with(".attn_v_b.weight")))
                || (info.dims.len() == 2 && name.ends_with(".attn_output_a.weight")))
        {
            let (cols, erows, slices) = if info.dims.len() == 3 {
                (info.dims[0], info.dims[1], info.dims[2])
            } else {
                let slices = config.frontier.ernie55.o_groups;
                if slices == 0 || !info.dims[1].is_multiple_of(slices) {
                    bail!(
                        "tensor {name} 2D rows {} not divisible by ernie55 o_groups={slices}",
                        info.dims[1]
                    );
                }
                (info.dims[0], info.dims[1] / slices, slices)
            };
            if !slices.is_multiple_of(tp) {
                bail!("tensor {name} slices {slices} not divisible by TP={tp}");
            }
            let local_slices = slices / tp;
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let slice_bytes = erows * row_bytes;
            let target_dt = safe_2d_dtype(
                recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead),
                erows,
                cols,
            );
            let base = name.strip_suffix(".weight").unwrap_or(name);
            for (rank, w) in writers.iter_mut().enumerate() {
                for s_local in 0..local_slices {
                    let s_global = rank * local_slices + s_local;
                    let sraw = &raw[s_global * slice_bytes..(s_global + 1) * slice_bytes];
                    let mut mat = vec![0.0f32; erows * cols];
                    mat.par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &sraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                    let slice_name = format!("{base}.{s_local}.weight");
                    let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                    let h_rot = hessians
                        .and_then(|ha| ha.get_rotated(name, cols).transpose())
                        .transpose()?;
                    let (padded, planes) = encode_plane_matrix(
                        qctx,
                        &slice_name,
                        &mat,
                        erows,
                        cols,
                        target_dt,
                        imp.as_deref(),
                        h_rot.as_ref(),
                    )?;
                    let refs: Vec<(&str, &[u8])> =
                        planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                    w.add_tensor(
                        &slice_name,
                        target_dt,
                        vec![erows, cols],
                        padded,
                        None,
                        &refs,
                    )?;
                }
            }
            continue;
        }
        if info.dims.len() == 2 {
            let cols = info.dims[0];
            let rows = info.dims[1];
            if config.arch == ModelArch::Ernie55 && name.ends_with(".attn_vha.weight") {
                let (vrows, vcols, mat) = load_gguf_2d_f32(gguf, name)?;
                if !vcols.is_multiple_of(tp) {
                    bail!("tensor {name} cols {vcols} not divisible by TP={tp}");
                }
                let sub_cols = vcols / tp;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let sub = slice_cols(&mat, vrows, vcols, rank * sub_cols, sub_cols);
                    let raw_sub = bytemuck::cast_slice(&sub);
                    w.add_tensor(
                        name,
                        DType::F32,
                        vec![vrows * sub_cols],
                        vrows * sub_cols,
                        if tp > 1 { Some(1) } else { None },
                        &[("data", raw_sub)],
                    )?;
                }
                continue;
            }
            if config.arch == ModelArch::Hy4Flash
                && (name.ends_with(".engram_kv_b.weight")
                    || name.ends_with(".engram_gate.weight")
                    || name.ends_with(".engram_lookup_norm.weight")
                    || name.ends_with(".engram_hc_scale.weight")
                    || name.ends_with(".indexer_compressor_ape.weight"))
            {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            if config.arch == ModelArch::NemoChonk
                && (name.ends_with(".hc_attn_mix.weight") || name.ends_with(".hc_ffn_mix.weight"))
            {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            if config.arch == ModelArch::NemoChonk && name.ends_with(".ssm_conv1d.weight") {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                if tp <= 1 {
                    write_replicated_1d(writers, name, &mat)?;
                } else {
                    let nc = &config.frontier.nemochonk;
                    let nh = nc.ssm_n_heads;
                    let dk = nc.ssm_d_k;
                    let dv = nc.ssm_d_v;
                    let r_steps = nc.ssm_r_steps;
                    let ck = nc.ssm_conv_kernel;
                    if !nh.is_multiple_of(tp) {
                        bail!("tensor {name} ssm_n_heads={nh} not divisible by TP={tp}");
                    }
                    let total_ch = nh * (dk + r_steps * (dk + dv));
                    if mat.len() != total_ch * ck {
                        bail!(
                            "tensor {name} expected {} elems, got {}",
                            total_ch * ck,
                            mat.len()
                        );
                    }
                    let h_local = nh / tp;
                    let local_ch = h_local * (dk + r_steps * (dk + dv));
                    let k_base = nh * dk;
                    let v_base = k_base + r_steps * nh * dk;
                    for (rank, w) in writers.iter_mut().enumerate() {
                        let mut sub = Vec::with_capacity(local_ch * ck);
                        let q0 = rank * h_local * dk;
                        sub.extend_from_slice(&mat[q0 * ck..(q0 + h_local * dk) * ck]);
                        for u in 0..r_steps {
                            let r0 = k_base + u * nh * dk + rank * h_local * dk;
                            sub.extend_from_slice(&mat[r0 * ck..(r0 + h_local * dk) * ck]);
                        }
                        for u in 0..r_steps {
                            let r0 = v_base + u * nh * dv + rank * h_local * dv;
                            sub.extend_from_slice(&mat[r0 * ck..(r0 + h_local * dv) * ck]);
                        }
                        let raw_sub = bytemuck::cast_slice(&sub);
                        let sub_len = sub.len();
                        w.add_tensor(
                            name,
                            DType::F32,
                            vec![sub_len],
                            sub_len,
                            Some(0),
                            &[("data", raw_sub)],
                        )?;
                    }
                }
                continue;
            }
            if config.arch == ModelArch::Ernie55 && name.ends_with(".attn_compressor_ape.weight") {
                let (_r, _c, mat) = load_gguf_2d_f32(gguf, name)?;
                write_replicated_1d(writers, name, &mat)?;
                continue;
            }
            let target_dt = recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead);
            if config.arch == ModelArch::NemoChonk
                && tp > 1
                && layer_idx.is_some_and(|l| {
                    config
                        .frontier
                        .nemochonk
                        .is_gdp
                        .get(l)
                        .copied()
                        .unwrap_or(false)
                })
                && (name.ends_with(".attn_k.weight")
                    || name.ends_with(".attn_v.weight")
                    || name.ends_with(".ssm_beta.weight"))
            {
                let nc = &config.frontier.nemochonk;
                let dim_per_head = if name.ends_with(".attn_k.weight") {
                    nc.ssm_d_k
                } else if name.ends_with(".attn_v.weight") {
                    nc.ssm_d_v
                } else {
                    1
                };
                let r_steps = nc.ssm_r_steps;
                let n_heads = nc.ssm_n_heads;
                if !n_heads.is_multiple_of(tp) {
                    bail!("tensor {name} ssm_n_heads={n_heads} not divisible by TP={tp}");
                }
                let expected_rows = r_steps * n_heads * dim_per_head;
                if rows != expected_rows {
                    bail!("tensor {name} expected {expected_rows} rows, got {rows}");
                }
                let (rows, cols, mut mat) = load_gguf_2d_f32(gguf, name)?;
                maybe_fold_lora_2d(name, &mut mat, rows, cols, lora, lora_matched)?;
                let h_local = n_heads / tp;
                let step_rows = n_heads * dim_per_head;
                let local_step_rows = h_local * dim_per_head;
                let out_rows = r_steps * local_step_rows;
                let eff_dt = safe_2d_dtype(target_dt, out_rows, cols);
                let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
                let h_rot = hessians
                    .and_then(|ha| ha.get_rotated(name, cols).transpose())
                    .transpose()?;
                for (rank, w) in writers.iter_mut().enumerate() {
                    let mut sub = Vec::with_capacity(out_rows * cols);
                    for u in 0..r_steps {
                        let r0 = u * step_rows + rank * local_step_rows;
                        sub.extend_from_slice(&mat[r0 * cols..(r0 + local_step_rows) * cols]);
                    }
                    let (padded, planes) = encode_plane_matrix(
                        qctx,
                        name,
                        &sub,
                        out_rows,
                        cols,
                        eff_dt,
                        imp.as_deref(),
                        h_rot.as_ref(),
                    )?;
                    let refs: Vec<(&str, &[u8])> =
                        planes.iter().map(|(n, b)| (*n, b.as_slice())).collect();
                    write_2d_tensor_entry(
                        w,
                        name,
                        eff_dt,
                        vec![out_rows, cols],
                        padded,
                        Some(0),
                        &refs,
                    )?;
                }
                continue;
            }
            let axis = if tp <= 1 {
                None
            } else if config.arch == ModelArch::Ernie55 {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q_b.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ffn_gate.weight")
                    || name.ends_with(".ffn_up.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output_b.weight")
                    || name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if config.arch == ModelArch::NemoChonk {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ssm_alpha.weight")
                    || name.ends_with(".ffn_up.weight")
                    || name.ends_with(".ffn_up_shexp.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                    || name.ends_with(".ffn_down_shexp.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if config.arch == ModelArch::Hy4Flash {
                if name == "token_embd.weight"
                    || name == "output.weight"
                    || name.ends_with(".attn_q_b.weight")
                    || name.ends_with(".attn_gate.weight")
                    || name.ends_with(".ffn_gate.weight")
                    || name.ends_with(".ffn_up.weight")
                    || name.ends_with(".ffn_gate_shexp.weight")
                    || name.ends_with(".ffn_up_shexp.weight")
                {
                    Some(0u8)
                } else if name.ends_with(".attn_output.weight")
                    || name.ends_with(".ffn_down.weight")
                    || name.ends_with(".ffn_down_shexp.weight")
                {
                    Some(1u8)
                } else {
                    None
                }
            } else if name == "token_embd.weight"
                || name == "output.weight"
                || name.ends_with(".attn_q.weight")
                || name.ends_with(".attn_qkv.weight")
                || name.ends_with(".attn_qkv_gate.weight")
                || name.ends_with(".attn_k.weight")
                || name.ends_with(".attn_v.weight")
                || name.ends_with(".attn_gate.weight")
                || name.ends_with(".attn_rel.weight")
                || name.ends_with(".attn_sink_proj.weight")
                || name.ends_with(".attn_k_conv_proj.weight")
                || name.ends_with(".attn_v_conv_proj.weight")
                || name.ends_with(".attn_k_conv.weight")
                || name.ends_with(".attn_v_conv.weight")
                || name.ends_with(".ffn_gate.weight")
                || name.ends_with(".ffn_up.weight")
                || name.ends_with(".ffn_gate_shexp.weight")
                || name.ends_with(".ffn_up_shexp.weight")
            {
                Some(0u8)
            } else if name.ends_with(".attn_output.weight")
                || name.ends_with(".ffn_down.weight")
                || name.ends_with(".ffn_down_shexp.weight")
            {
                Some(1u8)
            } else {
                None
            };
            let has_lora = lora.is_some_and(|m| m.contains_key(name));
            if !has_lora
                && (name == "per_layer_token_embd.weight"
                    || name == "per_layer_tok_embd.weight"
                    || rows * cols > 50_000_000)
            {
                write_streaming_host_2d(
                    qctx, writers, gguf, name, rows, cols, target_dt, axis, imatrix, hessians,
                )?;
                continue;
            }
            let (rows, cols, mut mat) = load_gguf_2d_f32(gguf, name)?;
            maybe_fold_lora_2d(name, &mut mat, rows, cols, lora, lora_matched)?;
            write_sharded_2d(
                qctx, writers, name, rows, cols, &mat, target_dt, axis, imatrix, hessians,
            )?;
            continue;
        }
        if info.dims.len() == 3 && name.ends_with("_exps.weight") {
            let cols = info.dims[0];
            let erows = info.dims[1];
            let n_exp = info.dims[2];
            let src_dt = match info.ggml_type {
                GgmlType::F32 => DType::F32,
                GgmlType::F16 => DType::F16,
                GgmlType::BF16 => DType::BF16,
                other => other.to_dtype()?,
            };
            let exp_scales: Option<Vec<f32>> = {
                let scale_name = name.replace(".weight", ".scale");
                if gguf.tensors.contains_key(&scale_name) {
                    let sinfo = gguf.tensor_info(&scale_name)?;
                    let sdt = sinfo.ggml_type.to_dtype()?;
                    let sbytes = gguf.tensor_bytes(&scale_name)?;
                    let mut sv = vec![0.0f32; n_exp];
                    dequantize_row(sdt, sbytes, &mut sv)?;
                    Some(sv)
                } else {
                    None
                }
            };
            let row_bytes = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let exp_bytes = erows * row_bytes;

            if name.contains("ffn_gate_up_exps") {
                if !erows.is_multiple_of(2) {
                    bail!("tensor {name} erows {erows} is not even");
                }
                let half_rows = erows / 2;
                if !half_rows.is_multiple_of(tp) {
                    bail!("tensor {name} half_rows {half_rows} not divisible by TP={tp}");
                }
                let gate_name = name.replace("ffn_gate_up_exps", "ffn_gate_exps");
                let up_name = name.replace("ffn_gate_up_exps", "ffn_up_exps");
                let gate_dt = recipe.tensor_dtype(&gate_name, layer_idx, n_layers, n_dense_lead);
                let up_dt = recipe.tensor_dtype(&up_name, layer_idx, n_layers, n_dense_lead);
                println!(
                    "quantizing & splitting {name} ({n_exp} experts, {erows}x{cols}, has_scale={}) -> gate={gate_dt:?}, up={up_dt:?}...",
                    exp_scales.is_some()
                );
                let _ = std::io::stdout().flush();

                let mut g_planes_by_rank: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut u_planes_by_rank: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
                let mut g_names: Vec<&'static str> = Vec::new();
                let mut u_names: Vec<&'static str> = Vec::new();
                let (mut g_sr, mut g_pad) = (0usize, 0usize);
                let (mut u_sr, mut u_pad) = (0usize, 0usize);

                let b32_g = qctx.block32_hessian_for(&gate_name, cols);
                let b32_u = qctx.block32_hessian_for(&up_name, cols);
                for e in 0..n_exp {
                    let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                    let mut mat = vec![0.0f32; erows * cols];
                    mat.par_chunks_mut(cols)
                        .enumerate()
                        .try_for_each(|(r, dst)| {
                            dequantize_row(src_dt, &eraw[r * row_bytes..(r + 1) * row_bytes], dst)
                        })?;
                    if let Some(sv) = &exp_scales {
                        let sc = sv[e];
                        if sc != 1.0 {
                            mat.par_iter_mut().for_each(|v| *v *= sc);
                        }
                    }
                    let g_slice = &mat[..half_rows * cols];
                    let u_slice = &mat[half_rows * cols..];
                    for (rank, (g_bufs, u_bufs)) in g_planes_by_rank
                        .iter_mut()
                        .zip(u_planes_by_rank.iter_mut())
                        .enumerate()
                    {
                        let s = half_rows / tp;
                        let r0 = rank * s;
                        let imp_g =
                            imatrix.and_then(|t| t.row_importance(&gate_name, cols, Some(e)));
                        let imp_u = imatrix.and_then(|t| t.row_importance(&up_name, cols, Some(e)));
                        let g_eff_dt = safe_2d_dtype(gate_dt, s, cols);
                        let u_eff_dt = safe_2d_dtype(up_dt, s, cols);
                        let (gp, g_planes) = encode_plane_matrix_with_block32(
                            qctx,
                            &gate_name,
                            &g_slice[r0 * cols..(r0 + s) * cols],
                            s,
                            cols,
                            g_eff_dt,
                            imp_g.as_deref(),
                            None,
                            b32_g.as_ref(),
                        )?;
                        let (up, u_planes) = encode_plane_matrix_with_block32(
                            qctx,
                            &up_name,
                            &u_slice[r0 * cols..(r0 + s) * cols],
                            s,
                            cols,
                            u_eff_dt,
                            imp_u.as_deref(),
                            None,
                            b32_u.as_ref(),
                        )?;
                        if rank == 0 && e == 0 {
                            g_sr = s;
                            g_pad = gp;
                            g_names = g_planes.iter().map(|(n, _)| *n).collect();
                            u_sr = s;
                            u_pad = up;
                            u_names = u_planes.iter().map(|(n, _)| *n).collect();
                        }
                        extend_rank_planes(g_bufs, &g_planes, &gate_name)?;
                        extend_rank_planes(u_bufs, &u_planes, &up_name)?;
                    }
                }
                for (rank, writer) in writers.iter_mut().enumerate() {
                    let g_eff_dt = safe_2d_dtype(gate_dt, g_sr, cols);
                    let u_eff_dt = safe_2d_dtype(up_dt, u_sr, cols);
                    let g_refs = assemble_plane_refs(&g_names, &g_planes_by_rank, rank)?;
                    writer.add_tensor(
                        &gate_name,
                        g_eff_dt,
                        vec![n_exp, g_sr, cols],
                        g_pad,
                        Some(0),
                        &g_refs,
                    )?;
                    let u_refs = assemble_plane_refs(&u_names, &u_planes_by_rank, rank)?;
                    writer.add_tensor(
                        &up_name,
                        u_eff_dt,
                        vec![n_exp, u_sr, cols],
                        u_pad,
                        Some(0),
                        &u_refs,
                    )?;
                }
                continue;
            }

            let axis = if name.contains("ffn_down_exps") {
                1u8
            } else {
                0u8
            };
            if axis == 0 && !erows.is_multiple_of(tp) {
                bail!("tensor {name} erows {erows} not divisible by TP={tp}");
            } else if axis == 1 && !cols.is_multiple_of(tp) {
                bail!("tensor {name} cols {cols} not divisible by TP={tp}");
            }
            let target_dt = recipe.tensor_dtype(name, layer_idx, n_layers, n_dense_lead);
            println!(
                "quantizing {name} ({n_exp} experts, {erows}x{cols}, has_scale={}) -> {target_dt:?}...",
                exp_scales.is_some()
            );
            let _ = std::io::stdout().flush();
            let exp_bytes = erows * row_bytes;
            let mut rank_planes: Vec<Vec<Vec<u8>>> = vec![Vec::new(); tp];
            let mut plane_names: Vec<&'static str> = Vec::new();
            let mut out_rows = 0usize;
            let mut out_cols = 0usize;
            let mut exp_padded = 0usize;

            let b32_full = qctx.block32_hessian_for(name, cols);
            for e in 0..n_exp {
                let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                let mut mat = vec![0.0f32; erows * cols];
                mat.par_chunks_mut(cols)
                    .enumerate()
                    .try_for_each(|(r, dst)| {
                        dequantize_row(src_dt, &eraw[r * row_bytes..(r + 1) * row_bytes], dst)
                    })?;
                if let Some(sv) = &exp_scales {
                    let sc = sv[e];
                    if sc != 1.0 {
                        mat.par_iter_mut().for_each(|v| *v *= sc);
                    }
                }
                for (rank, rank_plane_bufs) in rank_planes.iter_mut().enumerate() {
                    let (sr, sc, sub, imp, b32_sub) = if axis == 0 {
                        let s = erows / tp;
                        let r0 = rank * s;
                        let imp = imatrix.and_then(|t| t.row_importance(name, cols, Some(e)));
                        (
                            s,
                            cols,
                            mat[r0 * cols..(r0 + s) * cols].to_vec(),
                            imp,
                            b32_full.clone(),
                        )
                    } else {
                        let s = cols / tp;
                        let c0 = rank * s;
                        let imp =
                            imatrix.and_then(|t| t.shard_importance(name, cols, c0, s, Some(e)));
                        let b32_s = if tp == 1 {
                            b32_full.clone()
                        } else {
                            b32_full.as_ref().and_then(|hb| hb.slice_col_blocks(c0, s))
                        };
                        (erows, s, slice_cols(&mat, erows, cols, c0, s), imp, b32_s)
                    };
                    let eff_dt = if axis == 0 {
                        safe_2d_dtype(target_dt, sr, cols)
                    } else {
                        safe_2d_dtype(target_dt, erows, sc)
                    };
                    let (padded, planes) = encode_plane_matrix_with_block32(
                        qctx,
                        name,
                        &sub,
                        sr,
                        sc,
                        eff_dt,
                        imp.as_deref(),
                        None,
                        b32_sub.as_ref(),
                    )?;
                    if rank == 0 && e == 0 {
                        out_rows = sr;
                        out_cols = sc;
                        exp_padded = padded;
                        plane_names = planes.iter().map(|(n, _)| *n).collect();
                    }
                    extend_rank_planes(rank_plane_bufs, &planes, name)?;
                }
            }
            let out_eff_dt = safe_2d_dtype(target_dt, out_rows, out_cols);
            for (rank, writer) in writers.iter_mut().enumerate() {
                let p_refs = assemble_plane_refs(&plane_names, &rank_planes, rank)?;
                writer.add_tensor(
                    name,
                    out_eff_dt,
                    vec![n_exp, out_rows, out_cols],
                    exp_padded,
                    Some(axis),
                    &p_refs,
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_plane_assembly_preserves_four_or_more_planes() {
        let names: Vec<&'static str> = vec!["p0", "p1", "p2", "p3"];
        let mut dst: Vec<Vec<u8>> = Vec::new();
        let first: Vec<(&'static str, Vec<u8>)> = vec![
            ("p0", vec![1]),
            ("p1", vec![2, 2]),
            ("p2", vec![3, 3, 3]),
            ("p3", vec![4, 4, 4, 4]),
        ];
        extend_rank_planes(&mut dst, &first, "tensor").unwrap();
        let second: Vec<(&'static str, Vec<u8>)> = vec![
            ("p0", vec![5]),
            ("p1", vec![6, 6]),
            ("p2", vec![7, 7, 7]),
            ("p3", vec![8, 8, 8, 8]),
        ];
        extend_rank_planes(&mut dst, &second, "tensor").unwrap();
        assert_eq!(dst.len(), 4);
        let by_rank = [dst.clone()];
        let refs = assemble_plane_refs(&names, &by_rank, 0).unwrap();
        assert_eq!(refs.len(), 4);
        assert_eq!(refs[0].0, "p0");
        assert_eq!(refs[0].1, &[1u8, 5]);
        assert_eq!(refs[3].0, "p3");
        assert_eq!(refs[3].1, &[4u8, 4, 4, 4, 8, 8, 8, 8]);

        let mismatch = vec![("p0", vec![9]), ("p1", vec![10])];
        assert!(extend_rank_planes(&mut dst, &mismatch, "tensor").is_err());
        let mut empty_dst: Vec<Vec<u8>> = Vec::new();
        assert!(extend_rank_planes(&mut empty_dst, &[], "empty_tensor").is_err());
        assert!(assemble_plane_refs(&["p0", "p1"], &by_rank, 0).is_err());
    }
}
