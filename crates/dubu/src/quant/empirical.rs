//! Empirical distortion profiling and sensitivity profile ingestion for budget-guided quantization.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::core::{
    DType, ImatrixTable, TensorRole, classify_tensor_role, dequantize_row, dequantize_u2_i8_row,
    dequantize_u3_sliced_row, dequantize_uprog24_row, dequantize_uprog45_row,
    dequantize_uprog46_row, dequantize_uspq3_ldlq_row, f16_bits_to_f32, quantize_q8_0_row,
    quantize_u2_i8_with_imatrix, quantize_u3_sliced_with_imatrix, quantize_uprog24_with_imatrix,
    quantize_uprog45_with_imatrix, quantize_uprog46_with_imatrix, quantize_uspq3_ldlq_with_imatrix,
};
use crate::gguf::GgufFile;
use crate::models::ModelConfig;

use super::safetensors::SafeTensorsSource;

/// Measured per-layer/per-tensor sensitivity and format distortion overrides (`--sensitivity`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SensitivityProfile {
    #[serde(default)]
    pub layer_kld_sensitivity: BTreeMap<usize, f64>,
    #[serde(default)]
    pub tensor_kld_sensitivity: BTreeMap<String, f64>,
    #[serde(default)]
    pub empirical_distortions: BTreeMap<String, HashMap<DType, f64>>,
}

impl SensitivityProfile {
    pub fn load_json<P: AsRef<Path>>(path: P) -> Result<Self> {
        let raw = std::fs::read_to_string(path.as_ref()).with_context(|| {
            format!(
                "failed to read sensitivity profile {}",
                path.as_ref().display()
            )
        })?;
        let profile: Self = serde_json::from_str(&raw).with_context(|| {
            format!(
                "failed to parse sensitivity JSON {}",
                path.as_ref().display()
            )
        })?;
        Ok(profile)
    }

    pub fn merge_empirical(&mut self, measured: BTreeMap<String, HashMap<DType, f64>>) {
        for (name, map) in measured {
            self.empirical_distortions
                .entry(name)
                .or_default()
                .extend(map);
        }
    }

    pub fn tensor_kld_multiplier(&self, name: &str, layer_idx: Option<usize>) -> f64 {
        if let Some(&v) = self.tensor_kld_sensitivity.get(name) {
            return v;
        }
        layer_idx
            .and_then(|l| self.layer_kld_sensitivity.get(&l).copied())
            .unwrap_or(1.0)
    }
}

fn candidate_dtypes_for(name: &str, role: TensorRole, is_moe: bool) -> &'static [DType] {
    if is_moe || name.contains("_exps.") {
        match role {
            TensorRole::LockedF32 => &[],
            TensorRole::SharedExpertOrDenseLead
            | TensorRole::SuperWeightDownProj
            | TensorRole::EdgeLayerFfn => &[DType::Q8_0, DType::DQ4, DType::DQ3],
            TensorRole::BulkFfnOrExpert => &[DType::Q8_0, DType::DQ4, DType::DQ3, DType::DQ2],
            _ => &[DType::Q8_0, DType::DQ4],
        }
    } else {
        match role {
            TensorRole::LockedF32 | TensorRole::TokenEmbedding => &[],
            TensorRole::LmHead => &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4],
            TensorRole::Indexer | TensorRole::AttnValueOrOutput => {
                &[DType::Q8_0, DType::DQ6, DType::DQ5, DType::DQ4]
            }
            _ => &[
                DType::Q8_0,
                DType::DQ6,
                DType::DQ5,
                DType::DQ4,
                DType::DQ3X,
                DType::DQ3,
            ],
        }
    }
}

fn dequant_q8_0_row(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len() / 32;
    for b in 0..blocks {
        let off = b * 34;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        for i in 0..32 {
            dst[b * 32 + i] = (src[off + 2 + i] as i8) as f32 * d;
        }
    }
}

fn measure_sample_distortion(
    sample: &[f32],
    rows: usize,
    cols: usize,
    dt: DType,
    imp: Option<&[f32]>,
) -> Result<f64> {
    let mut rec = vec![0.0f32; rows * cols];
    match dt {
        DType::Q8_0 => {
            for r in 0..rows {
                let q = quantize_q8_0_row(&sample[r * cols..(r + 1) * cols])?;
                dequant_q8_0_row(&q, &mut rec[r * cols..(r + 1) * cols]);
            }
        }
        DType::DQ2 => {
            let q = quantize_u2_i8_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_u2_i8_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
        }
        DType::DQ3 => {
            let q = quantize_u3_sliced_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_u3_sliced_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ3X => {
            let q = quantize_uspq3_ldlq_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uspq3_ldlq_row(&q, r, &mut rec[r * cols..(r + 1) * cols])?;
            }
        }
        DType::DQ4 => {
            let q = quantize_uprog24_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog24_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ5 => {
            let q = quantize_uprog45_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog45_row(&q, r, &mut rec[r * cols..(r + 1) * cols], false)?;
            }
        }
        DType::DQ6 => {
            let q = quantize_uprog46_with_imatrix(sample, rows, cols, imp)?;
            for r in 0..rows {
                dequantize_uprog46_row(&q, r, &mut rec[r * cols..(r + 1) * cols], 6)?;
            }
        }
        _ => return Ok(0.0),
    }

    let mut err_sum = 0.0f64;
    let mut ref_sum = 0.0f64;
    for r in 0..rows {
        let wo = &sample[r * cols..(r + 1) * cols];
        let wr = &rec[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let w_c = imp.map_or(1.0f64, |v| (v[c] as f64).max(0.0));
            let diff = (wo[c] - wr[c]) as f64;
            let orig = wo[c] as f64;
            err_sum += w_c * diff * diff;
            ref_sum += w_c * orig * orig;
        }
    }
    Ok((err_sum / (ref_sum + 1e-15)).max(1e-7))
}

fn pick_row_indices(total_rows: usize, max_rows: usize) -> Vec<usize> {
    let target = total_rows.min(max_rows);
    let rounded = (target / 4) * 4;
    if rounded < 4 {
        return Vec::new();
    }
    if total_rows <= rounded {
        return (0..rounded).collect();
    }
    (0..rounded)
        .map(|i| (i * (total_rows - 1)) / (rounded - 1))
        .collect()
}

/// Measure fast sampled-row normalized weighted distortions for GGUF tensors.
pub(super) fn measure_gguf_empirical_distortions(
    gguf: &GgufFile,
    config: &ModelConfig,
    imatrix: Option<&ImatrixTable>,
    max_sample_rows: usize,
) -> Result<BTreeMap<String, HashMap<DType, f64>>> {
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let max_rows = max_sample_rows.max(4);
    let mut out = BTreeMap::new();

    for (name, info) in &gguf.tensors {
        let layer_idx = name
            .strip_prefix("blk.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok());
        if layer_idx.is_some_and(|l| l >= n_layers) {
            continue;
        }
        if info.dims.len() == 2 {
            let cols = info.dims[0];
            let rows = info.dims[1];
            if rows < 4 || !cols.is_multiple_of(32) {
                continue;
            }
            let role = classify_tensor_role(name, layer_idx, n_layers, n_dense_lead);
            let cands = candidate_dtypes_for(name, role, false);
            if cands.is_empty() {
                continue;
            }
            let idxs = pick_row_indices(rows, max_rows);
            if idxs.is_empty() {
                continue;
            }
            let src_dt = info.ggml_type.to_dtype()?;
            let rb = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let mut sample = vec![0.0f32; idxs.len() * cols];
            for (si, &ri) in idxs.iter().enumerate() {
                dequantize_row(
                    src_dt,
                    &raw[ri * rb..(ri + 1) * rb],
                    &mut sample[si * cols..(si + 1) * cols],
                )?;
            }
            let imp = imatrix.and_then(|t| t.row_importance(name, cols, None));
            let mut map = HashMap::with_capacity(cands.len());
            for &dt in cands {
                if dt == DType::DQ3X && cols > 65535 {
                    continue;
                }
                let d = measure_sample_distortion(&sample, idxs.len(), cols, dt, imp.as_deref())?;
                map.insert(dt, d);
            }
            if !map.is_empty() {
                out.insert(name.clone(), map);
            }
        } else if info.dims.len() == 3 && name.ends_with("_exps.weight") {
            let cols = info.dims[0];
            let erows = info.dims[1];
            let n_exp = info.dims[2];
            if erows < 4 || !cols.is_multiple_of(32) || n_exp == 0 {
                continue;
            }
            let src_dt = info.ggml_type.to_dtype()?;
            let rb = src_dt.row_bytes(cols)?;
            let raw = gguf.tensor_bytes(name)?;
            let exp_bytes = erows * rb;

            let targets: Vec<(String, usize, usize)> = if name.contains("ffn_gate_up_exps") {
                let half = erows / 2;
                vec![
                    (name.replace("ffn_gate_up_exps", "ffn_gate_exps"), 0, half),
                    (name.replace("ffn_gate_up_exps", "ffn_up_exps"), half, half),
                ]
            } else {
                vec![(name.clone(), 0, erows)]
            };

            let sample_exps: Vec<usize> = if n_exp <= 4 {
                (0..n_exp).collect()
            } else {
                (0..4).map(|i| (i * (n_exp - 1)) / 3).collect()
            };

            for (tname, row_off, span_rows) in targets {
                let role = classify_tensor_role(&tname, layer_idx, n_layers, n_dense_lead);
                let cands = candidate_dtypes_for(&tname, role, true);
                if cands.is_empty() || span_rows < 4 {
                    continue;
                }
                let rows_per_exp = (max_rows / sample_exps.len()).max(4);
                let idxs = pick_row_indices(span_rows, rows_per_exp);
                if idxs.is_empty() {
                    continue;
                }
                let mut map: HashMap<DType, f64> = HashMap::new();
                for &e in &sample_exps {
                    let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
                    let mut sample = vec![0.0f32; idxs.len() * cols];
                    for (si, &ri) in idxs.iter().enumerate() {
                        let rr = row_off + ri;
                        dequantize_row(
                            src_dt,
                            &eraw[rr * rb..(rr + 1) * rb],
                            &mut sample[si * cols..(si + 1) * cols],
                        )?;
                    }
                    let imp = imatrix.and_then(|t| t.row_importance(&tname, cols, Some(e)));
                    for &dt in cands {
                        let d = measure_sample_distortion(
                            &sample,
                            idxs.len(),
                            cols,
                            dt,
                            imp.as_deref(),
                        )?;
                        *map.entry(dt).or_insert(0.0) += d / (sample_exps.len() as f64);
                    }
                }
                if !map.is_empty() {
                    out.insert(tname, map);
                }
            }
        }
    }
    Ok(out)
}

/// Measure fast sampled-row normalized weighted distortions for HF SafeTensors linear layers.
pub(super) fn measure_hf_empirical_distortions(
    st: &mut SafeTensorsSource,
    config: &ModelConfig,
    imatrix: Option<&ImatrixTable>,
    max_sample_rows: usize,
) -> Result<BTreeMap<String, HashMap<DType, f64>>> {
    let n_layers = config.n_layers;
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let max_rows = max_sample_rows.max(4);
    let prefix = if st
        .weight_map
        .keys()
        .any(|k| k.starts_with("language_model.model."))
    {
        "language_model.model"
    } else {
        "model"
    };
    let mut out = BTreeMap::new();

    for l in 0..n_layers {
        let lp = format!("{prefix}.layers.{l}");
        let mut pairs: Vec<(String, String)> = vec![
            (
                format!("{lp}.self_attn.q_proj"),
                format!("blk.{l}.attn_q.weight"),
            ),
            (
                format!("{lp}.self_attn.k_proj"),
                format!("blk.{l}.attn_k.weight"),
            ),
            (
                format!("{lp}.self_attn.v_proj"),
                format!("blk.{l}.attn_v.weight"),
            ),
            (
                format!("{lp}.self_attn.o_proj"),
                format!("blk.{l}.attn_output.weight"),
            ),
        ];
        if l < n_dense_lead || config.n_experts == 0 {
            pairs.push((
                format!("{lp}.mlp.gate_proj"),
                format!("blk.{l}.ffn_gate.weight"),
            ));
            pairs.push((
                format!("{lp}.mlp.up_proj"),
                format!("blk.{l}.ffn_up.weight"),
            ));
            pairs.push((
                format!("{lp}.mlp.down_proj"),
                format!("blk.{l}.ffn_down.weight"),
            ));
        }
        for (st_base, gname) in pairs {
            if !st.weight_map.contains_key(&format!("{st_base}.weight")) {
                continue;
            }
            let (rows, cols, mat) = st.load_linear_f32(&st_base)?;
            if rows < 4 || !cols.is_multiple_of(32) {
                continue;
            }
            let role = classify_tensor_role(&gname, Some(l), n_layers, n_dense_lead);
            let cands = candidate_dtypes_for(&gname, role, false);
            let idxs = pick_row_indices(rows, max_rows);
            if cands.is_empty() || idxs.is_empty() {
                continue;
            }
            let mut sample = vec![0.0f32; idxs.len() * cols];
            for (si, &ri) in idxs.iter().enumerate() {
                sample[si * cols..(si + 1) * cols]
                    .copy_from_slice(&mat[ri * cols..(ri + 1) * cols]);
            }
            let imp = imatrix.and_then(|t| t.row_importance(&gname, cols, None));
            let mut map = HashMap::with_capacity(cands.len());
            for &dt in cands {
                if dt == DType::DQ3X && cols > 65535 {
                    continue;
                }
                let d = measure_sample_distortion(&sample, idxs.len(), cols, dt, imp.as_deref())?;
                map.insert(dt, d);
            }
            if !map.is_empty() {
                out.insert(gname, map);
            }
        }
    }
    Ok(out)
}
