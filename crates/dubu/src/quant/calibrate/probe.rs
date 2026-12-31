use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn run_kld_perturbation_probe(
    nat: &NativeEngineTarget,
    gguf_opt: Option<&GgufFile>,
    config: &ModelConfig,
    n_layers: usize,
    workload: WorkloadClass,
    imatrix_accums: &BTreeMap<String, ImatrixAccum>,
    module_samples: &BTreeMap<String, Vec<(Vec<f32>, Vec<f32>)>>,
    layer_hidden_samples: &BTreeMap<usize, Vec<Vec<f32>>>,
    layer_res_stats: &BTreeMap<usize, (f64, f64, usize)>,
    final_hidden_norms: &[f64],
    ref_anchors: &[RefLogitAnchor],
    lm_head_rows: Option<&HashMap<usize, Vec<f32>>>,
    mut super_weights: BTreeSet<String>,
) -> Result<SensitivityProfile> {
    let mut profile = SensitivityProfile::default();
    let n_dense_lead = config.frontier.n_layer_dense_lead;
    let workload_scale = if workload.is_precision_sensitive() {
        1.15
    } else {
        1.0
    };

    // Collect candidate tensor names from captured module_io + GGUF 2D/3D layer tensors.
    let mut tensor_names: BTreeSet<String> = module_samples.keys().cloned().collect();
    if let Some(gguf) = gguf_opt {
        for (name, info) in &gguf.tensors {
            let layer_idx = parse_layer_idx(name);
            if layer_idx.is_some_and(|l| l >= n_layers) {
                continue;
            }
            if info.dims.len() == 2 && info.dims[0].is_multiple_of(32) {
                tensor_names.insert(name.clone());
            } else if info.dims.len() == 3
                && name.ends_with("_exps.weight")
                && info.dims[0].is_multiple_of(32)
            {
                if name.contains("ffn_gate_up_exps") {
                    tensor_names.insert(name.replace("ffn_gate_up_exps", "ffn_gate_exps"));
                    tensor_names.insert(name.replace("ffn_gate_up_exps", "ffn_up_exps"));
                } else {
                    tensor_names.insert(name.clone());
                }
            }
        }
    } else {
        for l in 0..n_layers {
            for s in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                tensor_names.insert(format!("blk.{l}.{s}"));
            }
        }
    }

    let mean_final_norm = if final_hidden_norms.is_empty() {
        1.0
    } else {
        (final_hidden_norms.iter().sum::<f64>() / final_hidden_norms.len() as f64).max(1e-4)
    };

    let mut raw_tensor_scores: BTreeMap<String, f64> = BTreeMap::new();
    let mut layer_score_lists: BTreeMap<usize, Vec<f64>> = BTreeMap::new();

    for name in &tensor_names {
        let layer_idx = parse_layer_idx(name);
        let role = classify_tensor_role(name, layer_idx, n_layers, n_dense_lead);
        let is_moe = name.contains("_exps.");
        let cands = probe_candidate_dtypes(role, is_moe);
        if cands.is_empty() {
            continue;
        }

        let base = normalize_base_name(name);
        let imp = imatrix_accums.get(&base).map(ImatrixAccum::importance_f32);

        // Compute layer residual amplification factor from captured forward activations.
        let layer_delta_ratio = layer_idx
            .and_then(|l| layer_res_stats.get(&l))
            .map(|&(sum_delta, _max_peak, cnt)| {
                let avg_delta = sum_delta / cnt.max(1) as f64;
                (avg_delta / mean_final_norm).clamp(0.05, 4.0)
            })
            .unwrap_or(0.35);

        // Sample weight rows from GGUF or Heretic target when available to measure exact distortion
        // and output-side weight peak-to-RMS super-weight signature.
        let sampled_weights = load_sampled_weights(nat, gguf_opt, name, PROBE_SAMPLE_ROWS);
        if is_super_weight_candidate_name(name)
            && let Some((_, _, ref w_sample)) = sampled_weights
        {
            let w_peak = peak_to_rms_f32(w_sample);
            if w_peak >= SUPER_WEIGHT_PEAK_TO_RMS_THRESHOLD {
                super_weights.insert(name.clone());
            }
        }

        let is_sw = super_weights.contains(name);
        let role_gain = role_logit_gain(role, is_sw) * workload_scale;
        let mod_io = module_samples.get(name);
        let lay_h = layer_idx.and_then(|l| layer_hidden_samples.get(&l));
        let probe_gain = 0.20 * layer_delta_ratio * role_gain;
        let probe_dirs = build_tensor_probe_directions(
            ref_anchors,
            lm_head_rows,
            mod_io.map(Vec::as_slice),
            lay_h.map(Vec::as_slice),
            config.hidden_size,
        );

        let mut dt_kld_map = HashMap::with_capacity(cands.len());
        let mut dt_dist_map = HashMap::with_capacity(cands.len());

        for &dt in cands {
            let rel_dist = if let Some((rows_s, cols_s, ref w_sample)) = sampled_weights {
                if dt == DType::DQ3X && cols_s > 65535 {
                    continue;
                }
                let imp_slice = imp.as_deref().filter(|v| v.len() == cols_s);
                measure_weight_distortion(w_sample, rows_s, cols_s, dt, imp_slice)?
            } else {
                fallback_dtype_distortion(dt)
            };
            dt_dist_map.insert(dt, rel_dist);

            let metrics =
                compute_perturbed_kld_metrics(ref_anchors, &probe_dirs, rel_dist, probe_gain);
            dt_kld_map.insert(dt, metrics);
        }

        // Use DQ4 (or lowest-precision evaluated candidate) composite KLD as tensor sensitivity score.
        let ref_kld_score = dt_kld_map
            .get(&DType::DQ4)
            .or_else(|| dt_kld_map.values().next())
            .map(|m| m.kld_mean + 0.25 * m.kld_p99 + 0.10 * m.kld_max)
            .unwrap_or(0.0);
        if ref_kld_score > 0.0 {
            raw_tensor_scores.insert(name.clone(), ref_kld_score);
            if let Some(l) = layer_idx {
                layer_score_lists.entry(l).or_default().push(ref_kld_score);
            }
        }
        if !dt_dist_map.is_empty() {
            profile
                .empirical_distortions
                .insert(name.clone(), dt_dist_map);
        }
        if !dt_kld_map.is_empty() {
            profile.empirical_kld.insert(name.clone(), dt_kld_map);
        }
    }

    // Normalize tensor_kld_sensitivity and layer_kld_sensitivity around median (= 1.0), clamped >= 0.5.
    if !raw_tensor_scores.is_empty() {
        let mut vals: Vec<f64> = raw_tensor_scores.values().copied().collect();
        vals.sort_by(f64::total_cmp);
        let median = vals[vals.len() / 2].max(1e-9);
        for (name, score) in &raw_tensor_scores {
            let mult = (score / median).clamp(0.5, 64.0);
            profile.tensor_kld_sensitivity.insert(name.clone(), mult);
        }
    }
    if !layer_score_lists.is_empty() {
        let mut layer_avgs: BTreeMap<usize, f64> = BTreeMap::new();
        for (l, scores) in &layer_score_lists {
            let avg = scores.iter().sum::<f64>() / scores.len().max(1) as f64;
            layer_avgs.insert(*l, avg);
        }
        let mut vals: Vec<f64> = layer_avgs.values().copied().collect();
        vals.sort_by(f64::total_cmp);
        let median = vals[vals.len() / 2].max(1e-9);
        for (l, avg) in layer_avgs {
            let mult = (avg / median).clamp(0.5, 64.0);
            profile.layer_kld_sensitivity.insert(l, mult);
        }
    }

    profile.merge_super_weights(super_weights);
    Ok(profile)
}

#[derive(Debug, Clone)]
pub(super) struct ProbeDirection {
    /// Zero-mean, unit-RMS direction in top-K logit space (fixed across dtypes so KLD is
    /// strictly monotonic with `rel_dist`).
    unit_dir: Vec<f64>,
    /// Normalized activation energy ratio (`||act_t|| / mean(||act||)`, clamped to `[0.5, 3.0]`),
    /// ensuring `module_io` (e.g. un-normalized GeGLU intermediates) and non-`module_io` tensors
    /// share the exact same physical KLD scale.
    energy_ratio: f64,
}

pub(super) fn build_tensor_probe_directions(
    anchors: &[RefLogitAnchor],
    lm_head_rows: Option<&HashMap<usize, Vec<f32>>>,
    module_io: Option<&[(Vec<f32>, Vec<f32>)]>,
    layer_hidden: Option<&[Vec<f32>]>,
    hidden_size: usize,
) -> Vec<ProbeDirection> {
    // Compute normalized per-token activation energy ratios (mean = 1.0) so un-normalized
    // GeGLU/SwiGLU intermediates never create 1,000x scale mismatches vs post-RMSNorm tensors.
    let raw_norms: Vec<f64> = (0..anchors.len())
        .map(|t| {
            if let Some(s) = module_io.and_then(|v| v.get(t)) {
                l2_norm_f32(&s.1).max(1e-6)
            } else if let Some(h) = layer_hidden.and_then(|v| v.get(t)) {
                l2_norm_f32(h).max(1e-6)
            } else {
                1.0
            }
        })
        .collect();
    let mean_norm = if raw_norms.is_empty() {
        1.0
    } else {
        (raw_norms.iter().sum::<f64>() / raw_norms.len() as f64).max(1e-6)
    };

    let mut dirs = Vec::with_capacity(anchors.len());
    for (t, anchor) in anchors.iter().enumerate() {
        let k = anchor.top_ids.len();
        let energy_ratio = (raw_norms[t] / mean_norm).clamp(0.5, 3.0);
        if k == 0 {
            dirs.push(ProbeDirection {
                unit_dir: Vec::new(),
                energy_ratio,
            });
            continue;
        }

        let mut dir = vec![0.0f64; k];
        let mut used_lm = false;
        if let Some(lm_rows) = lm_head_rows
            && hidden_size > 0
        {
            // Prefer the residual-space vector (`y_out` when `out_dim == hidden_size`, else
            // `layer_hidden[t]`) to orient the top-K logit perturbation along real LM-head rows.
            let h_opt = module_io
                .and_then(|v| v.get(t).map(|(_, y)| y.as_slice()))
                .filter(|y| y.len() == hidden_size)
                .or_else(|| {
                    layer_hidden
                        .and_then(|v| v.get(t).map(Vec::as_slice))
                        .filter(|h| h.len() == hidden_size)
                });
            if let Some(h_vec) = h_opt {
                let mut any_row = false;
                for (slot, &tok_id) in anchor.top_ids.iter().enumerate() {
                    if let Some(w_lm) = lm_rows.get(&tok_id)
                        && w_lm.len() == hidden_size
                    {
                        any_row = true;
                        let mut dot = 0.0f64;
                        for c in 0..hidden_size {
                            dot += (w_lm[c] as f64) * (h_vec[c] as f64);
                        }
                        dir[slot] = dot;
                    }
                }
                if any_row {
                    used_lm = normalize_zero_mean_unit_rms(&mut dir);
                }
            }
        }

        if !used_lm {
            for (slot, d) in dir.iter_mut().enumerate() {
                let phase = (((t * 31 + slot * 17) & 3) as f64) - 1.5;
                *d = phase / 1.118_033_988_7;
            }
            let _ = normalize_zero_mean_unit_rms(&mut dir);
        }

        dirs.push(ProbeDirection {
            unit_dir: dir,
            energy_ratio,
        });
    }
    dirs
}

pub(super) fn normalize_zero_mean_unit_rms(v: &mut [f64]) -> bool {
    if v.is_empty() {
        return false;
    }
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let mut sq = 0.0f64;
    for x in v.iter_mut() {
        *x -= mean;
        sq += (*x) * (*x);
    }
    let rms = (sq / n).sqrt();
    if !rms.is_finite() || rms <= 1e-12 {
        return false;
    }
    let inv = 1.0 / rms;
    for x in v.iter_mut() {
        *x *= inv;
    }
    true
}

pub(super) fn compute_perturbed_kld_metrics(
    anchors: &[RefLogitAnchor],
    probe_dirs: &[ProbeDirection],
    rel_dist: f64,
    gain: f64,
) -> TensorKldMetrics {
    if anchors.is_empty() || rel_dist <= 0.0 || gain <= 0.0 {
        return TensorKldMetrics::default();
    }

    let mut step_klds = Vec::with_capacity(anchors.len());
    let mut flips = 0usize;
    let base_amp = rel_dist.max(0.0).sqrt() * gain;

    for (t, anchor) in anchors.iter().enumerate() {
        let k = anchor.top_ids.len();
        let Some(pdir) = probe_dirs.get(t) else {
            continue;
        };
        if k == 0 || pdir.unit_dir.len() != k {
            continue;
        }
        // Physical logit-space noise amplitude: strictly proportional to sqrt(rel_dist) along a
        // dtype-invariant unit-RMS direction `pdir.unit_dir`. Since KL(p_ref || softmax(z + s*u))
        // is convex with minimum 0 at s=0, kld_mean / kld_p99 / kld_max are mathematically
        // guaranteed non-decreasing in `rel_dist`.
        let sigma = base_amp * pdir.energy_ratio * anchor.logit_rms;
        let delta_z: Vec<f64> = pdir.unit_dir.iter().map(|&u| sigma * u).collect();

        let (kld, flipped) = exact_topk_kld_and_flip(anchor, &delta_z);
        step_klds.push(kld);
        if flipped {
            flips += 1;
        }
    }

    if step_klds.is_empty() {
        return TensorKldMetrics::default();
    }
    let n = step_klds.len() as f64;
    let kld_mean = step_klds.iter().sum::<f64>() / n;
    let mut sorted = step_klds;
    sorted.sort_by(f64::total_cmp);
    let kld_p99 = percentile_sorted(&sorted, 0.99);
    let kld_max = *sorted.last().unwrap_or(&0.0);
    let top1_flip_rate = (flips as f64) / n;

    TensorKldMetrics {
        kld_mean: kld_mean.max(0.0),
        kld_p99: kld_p99.max(0.0),
        kld_max: kld_max.max(0.0),
        top1_flip_rate: top1_flip_rate.clamp(0.0, 1.0),
    }
}

pub(super) fn exact_topk_kld_and_flip(anchor: &RefLogitAnchor, delta_z: &[f64]) -> (f64, bool) {
    let k = anchor.top_logits.len();
    let mut cand_logits = Vec::with_capacity(k);
    let mut max_c = f64::NEG_INFINITY;
    let mut best_slot = 0usize;
    for i in 0..k {
        let v = anchor.top_logits[i] + delta_z[i];
        if v > max_c {
            max_c = v;
            best_slot = i;
        }
        cand_logits.push(v);
    }
    let sum_exp: f64 = cand_logits.iter().map(|&v| (v - max_c).exp()).sum();
    let log_norm = max_c + sum_exp.max(1e-30).ln();

    let mut kld = 0.0f64;
    for i in 0..k {
        let r_p = anchor.ref_probs[i];
        if r_p > 1e-18 {
            let c_lp = (cand_logits[i] - log_norm).max(-45.0);
            kld += r_p * (anchor.ref_log_probs[i] - c_lp);
        }
    }
    (kld.max(0.0), best_slot != anchor.top1_slot)
}

pub(super) fn load_sampled_weights(
    nat: &NativeEngineTarget,
    gguf_opt: Option<&GgufFile>,
    name: &str,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    if let Some(gguf) = gguf_opt
        && let Some(sampled) = load_sampled_gguf_weights(gguf, name, max_rows)
    {
        return Some(sampled);
    }

    // Fallback for `.dubu` models: sample modifiable Heretic targets directly from the engine.
    if let Ok((rows, cols, full)) = nat.engine.dequantize_heretic_target(name)
        && rows >= 4
        && cols.is_multiple_of(32)
    {
        let idxs = pick_row_indices(rows, max_rows);
        if !idxs.is_empty() {
            let mut sample = vec![0.0f32; idxs.len() * cols];
            for (si, &ri) in idxs.iter().enumerate() {
                sample[si * cols..(si + 1) * cols]
                    .copy_from_slice(&full[ri * cols..(ri + 1) * cols]);
            }
            return Some((idxs.len(), cols, sample));
        }
    }
    None
}

/// Sample rows from a 2D linear or 3D MoE expert (`*_exps.weight`, including split halves of
/// fused `ffn_gate_up_exps.weight`) tensor inside a GGUF checkpoint.
pub(crate) fn load_sampled_gguf_weights(
    gguf: &GgufFile,
    name: &str,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    if let Ok(info) = gguf.tensor_info(name) {
        if info.dims.len() == 2 {
            let cols = info.dims[0];
            let rows = info.dims[1];
            if rows >= 4 && cols.is_multiple_of(32) {
                let idxs = pick_row_indices(rows, max_rows);
                if !idxs.is_empty()
                    && let Ok(src_dt) = info.ggml_type.to_dtype()
                    && let Ok(rb) = src_dt.row_bytes(cols)
                    && let Ok(raw) = gguf.tensor_bytes(name)
                {
                    let mut sample = vec![0.0f32; idxs.len() * cols];
                    for (si, &ri) in idxs.iter().enumerate() {
                        if dequantize_row(
                            src_dt,
                            &raw[ri * rb..(ri + 1) * rb],
                            &mut sample[si * cols..(si + 1) * cols],
                        )
                        .is_err()
                        {
                            return None;
                        }
                    }
                    return Some((idxs.len(), cols, sample));
                }
            }
            return None;
        }
        if info.dims.len() == 3 && name.ends_with("_exps.weight") {
            return sample_gguf_3d_experts(gguf, name, 0, info.dims[1], max_rows);
        }
    }

    // Handle virtual split names (`ffn_gate_exps.weight` / `ffn_up_exps.weight`) backed by a
    // fused 3D `ffn_gate_up_exps.weight` tensor.
    if name.contains("ffn_gate_exps.weight") || name.contains("ffn_up_exps.weight") {
        let is_up = name.contains("ffn_up_exps.weight");
        let fused_name = if is_up {
            name.replace("ffn_up_exps.weight", "ffn_gate_up_exps.weight")
        } else {
            name.replace("ffn_gate_exps.weight", "ffn_gate_up_exps.weight")
        };
        if let Ok(info) = gguf.tensor_info(&fused_name)
            && info.dims.len() == 3
            && info.dims[1] >= 8
        {
            let half = info.dims[1] / 2;
            let row_off = if is_up { half } else { 0 };
            return sample_gguf_3d_experts(gguf, &fused_name, row_off, half, max_rows);
        }
    }
    None
}

pub(super) fn sample_gguf_3d_experts(
    gguf: &GgufFile,
    tensor_name: &str,
    row_off: usize,
    span_rows: usize,
    max_rows: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    let info = gguf.tensor_info(tensor_name).ok()?;
    if info.dims.len() != 3 {
        return None;
    }
    let cols = info.dims[0];
    let erows = info.dims[1];
    let n_exp = info.dims[2];
    if span_rows < 4 || row_off + span_rows > erows || !cols.is_multiple_of(32) || n_exp == 0 {
        return None;
    }
    let src_dt = info.ggml_type.to_dtype().ok()?;
    let rb = src_dt.row_bytes(cols).ok()?;
    let raw = gguf.tensor_bytes(tensor_name).ok()?;
    let exp_bytes = erows * rb;

    let exp_scales: Option<Vec<f32>> = {
        let scale_name = tensor_name.replace(".weight", ".scale");
        if gguf.tensors.contains_key(&scale_name) {
            let sinfo = gguf.tensor_info(&scale_name).ok()?;
            let sdt = sinfo.ggml_type.to_dtype().ok()?;
            let sbytes = gguf.tensor_bytes(&scale_name).ok()?;
            let mut sv = vec![0.0f32; n_exp];
            dequantize_row(sdt, sbytes, &mut sv).ok()?;
            Some(sv)
        } else {
            None
        }
    };

    let sample_exps: Vec<usize> = if n_exp <= 4 {
        (0..n_exp).collect()
    } else {
        (0..4).map(|i| (i * (n_exp - 1)) / 3).collect()
    };
    let rows_per_exp = (max_rows / sample_exps.len().max(1)).max(4);
    let idxs = pick_row_indices(span_rows, rows_per_exp);
    if idxs.is_empty() {
        return None;
    }

    let total_rows = sample_exps.len() * idxs.len();
    let mut sample = vec![0.0f32; total_rows * cols];
    let mut dst_row = 0usize;
    for &e in &sample_exps {
        let eraw = &raw[e * exp_bytes..(e + 1) * exp_bytes];
        let scale = exp_scales.as_ref().map_or(1.0f32, |sv| sv[e]);
        for &ri in &idxs {
            let r_abs = row_off + ri;
            let dst = &mut sample[dst_row * cols..(dst_row + 1) * cols];
            dequantize_row(src_dt, &eraw[r_abs * rb..(r_abs + 1) * rb], dst).ok()?;
            if scale != 1.0 {
                for v in dst.iter_mut() {
                    *v *= scale;
                }
            }
            dst_row += 1;
        }
    }
    Some((total_rows, cols, sample))
}

pub(super) fn measure_weight_distortion(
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
        _ => return Ok(fallback_dtype_distortion(dt)),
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

pub(super) fn dequant_q8_0_row(src: &[u8], dst: &mut [f32]) {
    let blocks = dst.len() / 32;
    for b in 0..blocks {
        let off = b * 34;
        let d = f16_bits_to_f32(u16::from_le_bytes([src[off], src[off + 1]]));
        for i in 0..32 {
            dst[b * 32 + i] = (src[off + 2 + i] as i8) as f32 * d;
        }
    }
}

pub(super) fn probe_candidate_dtypes(role: TensorRole, is_moe: bool) -> &'static [DType] {
    if is_moe {
        match role {
            TensorRole::LockedF32 => &[],
            TensorRole::SharedExpertOrDenseLead
            | TensorRole::SuperWeightDownProj
            | TensorRole::EdgeLayerFfn => &[DType::Q8_0, DType::DQ4, DType::DQ3],
            _ => &[DType::Q8_0, DType::DQ4, DType::DQ3, DType::DQ2],
        }
    } else {
        match role {
            TensorRole::LockedF32 | TensorRole::TokenEmbedding => &[],
            TensorRole::LmHead | TensorRole::Indexer | TensorRole::AttnValueOrOutput => {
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

pub(super) fn role_logit_gain(role: TensorRole, is_super_weight: bool) -> f64 {
    let base = match role {
        TensorRole::LmHead | TensorRole::Indexer => 2.0,
        TensorRole::AttnValueOrOutput => 1.6,
        TensorRole::SuperWeightDownProj => 1.5,
        TensorRole::SharedExpertOrDenseLead => 1.3,
        TensorRole::AttnQuery | TensorRole::EdgeLayerFfn => 1.1,
        _ => 0.85,
    };
    if is_super_weight { base * 1.5 } else { base }
}

pub(super) fn fallback_dtype_distortion(dt: DType) -> f64 {
    match dt {
        DType::Q8_0 => 0.0005,
        DType::DQ6 => 0.0018,
        DType::DQ5 => 0.0045,
        DType::DQ4 => 0.011,
        DType::DQ3X => 0.022,
        DType::DQ3 => 0.036,
        DType::DQ2 => 0.095,
        _ => 0.001,
    }
}

pub(super) fn pick_row_indices(total_rows: usize, max_rows: usize) -> Vec<usize> {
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
