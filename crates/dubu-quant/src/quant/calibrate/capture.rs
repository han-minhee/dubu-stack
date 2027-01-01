use super::*;

pub(super) fn build_local_calib_kv_scratch(
    engine: &Engine,
    max_seq_len: usize,
) -> Option<(PagedKvCache, ExecutionScratch)> {
    if engine.model.dist.is_some() {
        return None;
    }
    let ctx_len = max_seq_len.max(64);
    let kv_cfg = engine
        .model
        .config
        .kv_cache_config_dist(&engine.dev.profile, ctx_len, KvDType::Q8, None)
        .or_else(|_| {
            engine.model.config.kv_cache_config_dist(
                &engine.dev.profile,
                ctx_len,
                KvDType::F16,
                None,
            )
        })
        .ok()?;
    let kv = PagedKvCache::new(&engine.dev, kv_cfg).ok()?;
    let step_batch = 32usize.min(ctx_len).max(1);
    let scratch = ExecutionScratch::new(&engine.dev, &engine.model.config, step_batch);
    Some((kv, scratch))
}

/// Walk `tokens` incrementally while reusing a single KV sequence, capturing post-layer hidden
/// states and modifiable `module_io` at `max_steps` evenly-spaced positions and running the LM
/// head directly on `max_anchors` anchor positions (avoiding redundant prompt prefills).
pub(super) fn capture_chunk_multitoken(
    engine: &Engine,
    kv: &mut PagedKvCache,
    scratch: &mut ExecutionScratch,
    tokens: &[u32],
    max_steps: usize,
    max_anchors: usize,
) -> Result<Vec<(ScopedForwardOutput, Option<Vec<f32>>)>> {
    if tokens.is_empty() {
        return Ok(Vec::new());
    }
    let n_tok = tokens.len();
    let n_steps = n_tok.min(max_steps.max(1));
    let mut boundaries = Vec::with_capacity(n_steps);
    let mut prev_b = 0usize;
    for s in 0..n_steps {
        let mut b = ((s + 1) * n_tok).div_ceil(n_steps).min(n_tok);
        if b <= prev_b {
            b = (prev_b + 1).min(n_tok);
        }
        if b > prev_b {
            boundaries.push(b);
            prev_b = b;
        }
        if prev_b == n_tok {
            break;
        }
    }
    let actual_steps = boundaries.len();
    let n_anchors = actual_steps.min(max_anchors.max(1));
    let mut anchor_steps = vec![false; actual_steps];
    for a in 0..n_anchors {
        let idx = ((a + 1) * actual_steps) / n_anchors;
        anchor_steps[idx.saturating_sub(1).min(actual_steps - 1)] = true;
    }
    anchor_steps[actual_steps - 1] = true;

    let vocab_size = engine.model.config.vocab_size;
    let step_batch = scratch.max_batch.max(1);
    let mut seq = kv.new_sequence(&engine.dev);
    let res = (|| -> Result<Vec<(ScopedForwardOutput, Option<Vec<f32>>)>> {
        kv.ensure_capacity(&engine.dev, &mut seq, n_tok)?;
        let mut out = Vec::with_capacity(actual_steps);
        let mut pos = 0usize;
        for (step_idx, &end) in boundaries.iter().enumerate() {
            while end.saturating_sub(pos) > step_batch {
                let mid = pos + step_batch;
                engine.model.forward_tokens_gpu_with_lora(
                    &tokens[pos..mid],
                    kv,
                    &mut seq,
                    pos,
                    scratch,
                    false,
                    None,
                )?;
                pos = mid;
            }
            let is_anchor = anchor_steps[step_idx];
            let opts = ScopedForwardOptions {
                layer_indices: None,
                run_embed: true,
                run_lm_head: is_anchor,
                sync_profile: false,
                capture_layer_hidden: true,
                capture_embed_hidden: true,
                capture_module_io: true,
            };
            let io = engine.model.forward_scoped(
                &tokens[pos..end],
                kv,
                &mut seq,
                pos,
                scratch,
                &opts,
            )?;
            pos = end;
            let logits_opt = if is_anchor {
                let mut logits = engine.model.read_logits(scratch)?;
                if vocab_size > 0 && logits.len() > vocab_size {
                    logits.truncate(vocab_size);
                }
                Some(logits)
            } else {
                None
            };
            out.push((io, logits_opt));
        }
        Ok(out)
    })();
    kv.free_sequence(&mut seq);
    res
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ingest_capture_step(
    io: ScopedForwardOutput,
    logits_opt: Option<&[f32]>,
    config: &ModelConfig,
    gguf_opt: Option<&GgufFile>,
    norm_weights: &HashMap<String, Vec<f32>>,
    rms_eps: f32,
    collect_hessians: bool,
    imatrix_accums: &mut BTreeMap<String, ImatrixAccum>,
    block32_accums: &mut BTreeMap<String, Block32HessianAccum>,
    hessian_samples: &mut BTreeMap<String, (usize, Vec<f32>)>,
    module_samples: &mut BTreeMap<String, Vec<(Vec<f32>, Vec<f32>)>>,
    layer_res_stats: &mut BTreeMap<usize, (f64, f64, usize)>,
    final_hidden_norms: &mut Vec<f64>,
    ref_anchors: &mut Vec<RefLogitAnchor>,
    module_out_peaks: &mut BTreeMap<String, Vec<f64>>,
    layer_hidden_samples: &mut BTreeMap<usize, Vec<Vec<f32>>>,
) {
    let is_anchor = logits_opt.is_some();
    if let Some(logits) = logits_opt {
        ref_anchors.push(build_ref_anchor(logits, TOP_K_REF_LOGITS));
    }

    // Track layer-to-layer residual delta magnitude & peak-to-RMS outlier spikes.
    let mut prev_hidden = io.embed_hidden.as_deref();
    let mut last_hidden_norm = 1.0f64;
    for (layer_idx, hidden) in &io.layer_hidden {
        let h_norm = l2_norm_f32(hidden);
        last_hidden_norm = h_norm.max(1e-6);
        let layer_input = prev_hidden
            .filter(|p| p.len() == hidden.len())
            .or(Some(hidden.as_slice()));
        if let Some(prev) = prev_hidden
            && prev.len() == hidden.len()
        {
            let (delta_norm, delta_peak_rms) = delta_norm_and_peak_rms(prev, hidden);
            let entry = layer_res_stats.entry(*layer_idx).or_insert((0.0, 0.0, 0));
            entry.0 += delta_norm;
            entry.1 = entry.1.max(delta_peak_rms);
            entry.2 += 1;
        }
        if let Some(h_in) = layer_input {
            // Record post-RMSNorm input variance & block-32 rotated Hessians for layer entry
            // projections (attn_q/k/v, ffn_gate/up). Falls back to `hidden` on layer 0 for
            // architectures that do not populate `embed_hidden`.
            record_layer_input_imatrix(
                imatrix_accums,
                if collect_hessians {
                    Some(block32_accums)
                } else {
                    None
                },
                *layer_idx,
                h_in,
                config,
                gguf_opt,
                norm_weights,
                rms_eps,
            );
            if is_anchor {
                layer_hidden_samples
                    .entry(*layer_idx)
                    .or_default()
                    .push(h_in.to_vec());
            }
        }
        prev_hidden = Some(hidden.as_slice());
    }
    if is_anchor {
        final_hidden_norms.push(last_hidden_norm);
    }

    // Record LM head (`output`) imatrix & block-32 rotated Hessian from post-output_norm hidden.
    if let Some(final_h) = prev_hidden {
        let normed_final = apply_rms_norm(
            final_h,
            norm_weights.get("output_norm.weight").map(Vec::as_slice),
            rms_eps,
        );
        let entry = imatrix_accums
            .entry("output".to_owned())
            .or_insert_with(|| ImatrixAccum::new(normed_final.len(), 1));
        entry.add_dense(&normed_final);
        if collect_hessians && !normed_final.is_empty() && normed_final.len().is_multiple_of(32) {
            let h_acc = block32_accums
                .entry("output".to_owned())
                .or_insert_with(|| Block32HessianAccum::new(normed_final.len()));
            h_acc.accumulate_vector_spatial(&normed_final);
        }
    }

    // Record exact captured module_io `(x_in, y_out)` for modifiable linear targets
    // (`attn_output`, `ffn_down`, `ssm_out`, etc.).
    for (target_name, x_in, y_out) in io.module_io {
        let base = normalize_base_name(&target_name);
        let entry = imatrix_accums
            .entry(base.clone())
            .or_insert_with(|| ImatrixAccum::new(x_in.len(), 1));
        entry.add_dense(&x_in);

        let y_peak_rms = peak_to_rms_f32(&y_out);
        if is_super_weight_candidate_name(&target_name) && y_peak_rms.is_finite() {
            module_out_peaks
                .entry(target_name.clone())
                .or_default()
                .push(y_peak_rms);
        }

        if collect_hessians && !x_in.is_empty() && x_in.len().is_multiple_of(32) {
            let b32 = block32_accums
                .entry(base.clone())
                .or_insert_with(|| Block32HessianAccum::new(x_in.len()));
            b32.accumulate_vector_spatial(&x_in);

            if x_in.len() <= MAX_DENSE_HESSIAN_COLS {
                let hs = hessian_samples
                    .entry(target_name.clone())
                    .or_insert_with(|| (x_in.len(), Vec::new()));
                if hs.0 == x_in.len() {
                    hs.1.extend_from_slice(&x_in);
                }
            }
        }

        if is_anchor {
            module_samples
                .entry(target_name)
                .or_default()
                .push((x_in, y_out));
        }
    }
}

/// Select persistent activation super-weight projections whose per-token median output
/// peak-to-RMS exceeds `median_threshold`, capped to the strongest `max_count` tensors so rare
/// single-token spikes cannot over-flag dozens of layers and starve bulk FFN budget.
pub(super) fn select_persistent_super_weights(
    module_out_peaks: &BTreeMap<String, Vec<f64>>,
    median_threshold: f64,
    max_count: usize,
) -> BTreeSet<String> {
    if max_count == 0 {
        return BTreeSet::new();
    }
    let mut ranked: Vec<(f64, &String)> = Vec::new();
    for (name, peaks) in module_out_peaks {
        if peaks.is_empty() {
            continue;
        }
        let mut sorted: Vec<f64> = peaks.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            continue;
        }
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        if median >= median_threshold {
            ranked.push((median, name));
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    ranked
        .into_iter()
        .take(max_count)
        .map(|(_, name)| name.clone())
        .collect()
}

pub(super) fn build_calibration_probe_slices(
    nat: &NativeEngineTarget,
    corpora: &[EvalCorpus],
    n_chunks: usize,
) -> Vec<Vec<u32>> {
    let max_ctx = nat.engine.max_context_len().max(16);
    let chunk_size = max_ctx.clamp(16, CALIBRATE_CHUNK_TOKENS);
    let mut encoded_domains: Vec<Vec<u32>> = Vec::new();
    for corpus in corpora {
        let prepared = prepare_corpus_text(corpus, |msgs| nat.format_chat(msgs));
        let ids = nat.encode(&prepared);
        if ids.len() >= 4 {
            encoded_domains.push(ids);
        }
    }
    if encoded_domains.is_empty() {
        return Vec::new();
    }

    // Round-robin across all domains so every chunk count (2, 6, 12, ...) stays domain-balanced.
    let stride = (chunk_size / 2).max(8);
    let mut cursors = vec![0usize; encoded_domains.len()];
    let mut exhausted = vec![false; encoded_domains.len()];
    let mut slices = Vec::with_capacity(n_chunks);
    while slices.len() < n_chunks && exhausted.iter().any(|&e| !e) {
        for (d_idx, ids) in encoded_domains.iter().enumerate() {
            if slices.len() >= n_chunks {
                break;
            }
            if exhausted[d_idx] {
                continue;
            }
            let start = cursors[d_idx];
            let end = (start + chunk_size).min(ids.len());
            if end.saturating_sub(start) >= 4 {
                slices.push(ids[start..end].to_vec());
            }
            if end == ids.len() {
                exhausted[d_idx] = true;
            } else {
                cursors[d_idx] = start + stride;
            }
        }
    }
    slices
}

pub(super) fn build_ref_anchor(logits: &[f32], top_k: usize) -> RefLogitAnchor {
    let (max_l, _, lse) = compute_max_top1_lse(logits);
    let log_norm = (max_l as f64) + (lse as f64);
    let k = top_k.min(logits.len()).max(1);

    let mut pairs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, if v.is_finite() { v as f64 } else { -1e9 }))
        .collect();
    if k < pairs.len() {
        pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut top_ids = Vec::with_capacity(k);
    let mut top_logits = Vec::with_capacity(k);
    let mut ref_log_probs = Vec::with_capacity(k);
    let mut ref_probs = Vec::with_capacity(k);
    let mut prob_sum = 0.0f64;
    for &(id, val) in &pairs {
        let lp = (val - log_norm).max(-45.0);
        let p = lp.exp();
        top_ids.push(id);
        top_logits.push(val);
        ref_log_probs.push(lp);
        ref_probs.push(p);
        prob_sum += p;
    }
    if prob_sum > 0.0 {
        let inv = 1.0 / prob_sum;
        for (p, lp) in ref_probs.iter_mut().zip(ref_log_probs.iter_mut()) {
            *p *= inv;
            *lp = (*p).max(1e-18).ln();
        }
    }

    let mut sq_sum = 0.0f64;
    let mut n_fin = 0usize;
    for &v in logits {
        if v.is_finite() {
            let vf = v as f64;
            sq_sum += vf * vf;
            n_fin += 1;
        }
    }
    let logit_rms = (sq_sum / n_fin.max(1) as f64).sqrt().max(1e-3);

    RefLogitAnchor {
        top_ids,
        top_logits,
        ref_probs,
        ref_log_probs,
        top1_slot: 0,
        logit_rms,
    }
}

pub(super) fn load_rms_norm_weights(
    gguf_opt: Option<&GgufFile>,
    n_layers: usize,
    hidden_size: usize,
) -> HashMap<String, Vec<f32>> {
    let mut out = HashMap::new();
    let Some(gguf) = gguf_opt else {
        return out;
    };
    let mut names = Vec::with_capacity(n_layers * 2 + 1);
    names.push("output_norm.weight".to_owned());
    for l in 0..n_layers {
        names.push(format!("blk.{l}.attn_norm.weight"));
        names.push(format!("blk.{l}.ffn_norm.weight"));
    }
    for name in names {
        if let Ok(info) = gguf.tensor_info(&name)
            && info.dims.len() == 1
            && info.dims[0] == hidden_size
            && let Ok(src_dt) = info.ggml_type.to_dtype()
            && let Ok(raw) = gguf.tensor_bytes(&name)
        {
            let mut w = vec![0.0f32; hidden_size];
            if dequantize_row(src_dt, raw, &mut w).is_ok() {
                out.insert(name, w);
            }
        }
    }
    out
}

pub(super) fn apply_rms_norm(x: &[f32], weight: Option<&[f32]>, eps: f32) -> Vec<f32> {
    if x.is_empty() {
        return Vec::new();
    }
    let mut sq = 0.0f64;
    for &v in x {
        let vf = v as f64;
        if vf.is_finite() {
            sq += vf * vf;
        }
    }
    let mean_sq = sq / (x.len() as f64);
    let inv_rms = 1.0 / (mean_sq + (eps as f64).max(1e-12)).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for (i, &v) in x.iter().enumerate() {
        let w = weight
            .and_then(|ws| ws.get(i).copied())
            .filter(|wf| wf.is_finite())
            .unwrap_or(1.0);
        let val = (v as f64) * inv_rms * (w as f64);
        out.push(if val.is_finite() { val as f32 } else { 0.0 });
    }
    out
}

/// Clamp extreme per-channel `in_sum2` outliers to `[0.05 * median, 64.0 * median]` so short
/// calibration runs never produce singular `10^8` diagonal ratios in block-32 FWHT Hessians.
pub(super) fn sanitize_in_sum2_slice(slice: &mut [f32]) {
    let mut pos: Vec<f32> = slice
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if pos.is_empty() {
        return;
    }
    pos.sort_by(f32::total_cmp);
    let median = pos[pos.len() / 2];
    if !median.is_finite() || median <= 0.0 {
        return;
    }
    let lo = median * 0.05;
    let hi = median * 64.0;
    for v in slice.iter_mut() {
        if !v.is_finite() || *v <= 0.0 {
            *v = lo;
        } else {
            *v = v.clamp(lo, hi);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_layer_input_imatrix(
    accums: &mut BTreeMap<String, ImatrixAccum>,
    block32_accums: Option<&mut BTreeMap<String, Block32HessianAccum>>,
    layer_idx: usize,
    h_in: &[f32],
    config: &ModelConfig,
    gguf_opt: Option<&GgufFile>,
    norm_weights: &HashMap<String, Vec<f32>>,
    rms_eps: f32,
) {
    let cols = h_in.len();
    let attn_norm_key = format!("blk.{layer_idx}.attn_norm.weight");
    let ffn_norm_key = format!("blk.{layer_idx}.ffn_norm.weight");
    let h_attn = apply_rms_norm(
        h_in,
        norm_weights.get(&attn_norm_key).map(Vec::as_slice),
        rms_eps,
    );
    let h_ffn = apply_rms_norm(
        h_in,
        norm_weights.get(&ffn_norm_key).map(Vec::as_slice),
        rms_eps,
    );

    if let Some(b32) = block32_accums
        && cols >= 32
        && cols.is_multiple_of(32)
    {
        b32.entry(format!("blk.{layer_idx}.attn_in"))
            .or_insert_with(|| Block32HessianAccum::new(cols))
            .accumulate_vector_spatial(&h_attn);
        b32.entry(format!("blk.{layer_idx}.ffn_in"))
            .or_insert_with(|| Block32HessianAccum::new(cols))
            .accumulate_vector_spatial(&h_ffn);
    }

    for suffix in ["attn_q", "attn_k", "attn_v"] {
        let key = format!("blk.{layer_idx}.{suffix}");
        let entry = accums
            .entry(key)
            .or_insert_with(|| ImatrixAccum::new(cols, 1));
        entry.add_dense(&h_attn);
    }
    for suffix in ["ffn_gate", "ffn_up"] {
        let key = format!("blk.{layer_idx}.{suffix}");
        let entry = accums
            .entry(key)
            .or_insert_with(|| ImatrixAccum::new(cols, 1));
        entry.add_dense(&h_ffn);
    }

    // For MoE architectures, accumulate routed per-expert counts & weighted activation variance.
    let n_experts = config.n_experts;
    if n_experts > 1 {
        let top_k = config.n_experts_used.clamp(1, n_experts);
        let active_routes = compute_moe_router_topk(gguf_opt, layer_idx, &h_ffn, n_experts, top_k);
        for suffix in ["ffn_gate_exps", "ffn_up_exps"] {
            let key = format!("blk.{layer_idx}.{suffix}");
            let entry = accums
                .entry(key)
                .or_insert_with(|| ImatrixAccum::new(cols, n_experts));
            for &(exp_idx, prob) in &active_routes {
                entry.add_expert(exp_idx, prob, &h_ffn);
            }
        }
    }
}

pub(super) fn compute_moe_router_topk(
    gguf_opt: Option<&GgufFile>,
    layer_idx: usize,
    h_in: &[f32],
    n_experts: usize,
    top_k: usize,
) -> Vec<(usize, f64)> {
    let gate_name = format!("blk.{layer_idx}.ffn_gate_inp.weight");
    if let Some(gguf) = gguf_opt
        && let Ok(info) = gguf.tensor_info(&gate_name)
        && info.dims.len() == 2
        && info.dims[0] == h_in.len()
        && info.dims[1] == n_experts
        && let Ok(src_dt) = info.ggml_type.to_dtype()
        && let Ok(rb) = src_dt.row_bytes(h_in.len())
        && let Ok(raw) = gguf.tensor_bytes(&gate_name)
    {
        let mut row = vec![0.0f32; h_in.len()];
        let mut scores = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            if dequantize_row(src_dt, &raw[e * rb..(e + 1) * rb], &mut row).is_ok() {
                let dot: f64 = row
                    .iter()
                    .zip(h_in.iter())
                    .map(|(&w, &x)| (w as f64) * (x as f64))
                    .sum();
                scores.push((e, dot));
            }
        }
        if scores.len() == n_experts {
            let max_s = scores
                .iter()
                .map(|&(_, s)| s)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut exps: Vec<(usize, f64)> = scores
                .into_iter()
                .map(|(e, s)| (e, (s - max_s).exp()))
                .collect();
            let sum: f64 = exps.iter().map(|&(_, v)| v).sum();
            if sum > 0.0 {
                for (_, v) in &mut exps {
                    *v /= sum;
                }
            }
            exps.sort_by(|a, b| b.1.total_cmp(&a.1));
            exps.truncate(top_k);
            return exps;
        }
    }

    // Fallback when gate weights are not in a GGUF file: uniform fractional routing across experts.
    let w = (top_k as f64) / (n_experts.max(1) as f64);
    (0..n_experts).map(|e| (e, w)).collect()
}

/// Write accumulated activation `in_sum2` and `counts` into a GGUF v3 imatrix file
/// loadable via [`dubu_core::gguf::ImatrixFile::load`].
pub(super) fn write_imatrix_gguf(
    path: &Path,
    accums: &BTreeMap<String, ImatrixAccum>,
) -> Result<()> {
    let mut buffers: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(accums.len() * 2);
    for (base, acc) in accums {
        if acc.cols == 0 || acc.counts.is_empty() {
            continue;
        }
        let mut sum2_f32: Vec<f32> = acc.in_sum2.iter().map(|&v| v as f32).collect();
        for e in 0..acc.n_experts {
            let off = e * acc.cols;
            sanitize_in_sum2_slice(&mut sum2_f32[off..off + acc.cols]);
        }
        let counts_f32: Vec<f32> = acc.counts.iter().map(|&v| v.max(1e-6) as f32).collect();

        let sum2_dims = if acc.n_experts > 1 {
            vec![acc.cols, acc.n_experts]
        } else {
            vec![acc.cols]
        };
        let counts_dims = vec![acc.n_experts];

        let mut sum2_bytes = Vec::with_capacity(sum2_f32.len() * 4);
        for v in sum2_f32 {
            sum2_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut counts_bytes = Vec::with_capacity(counts_f32.len() * 4);
        for v in counts_f32 {
            counts_bytes.extend_from_slice(&v.to_le_bytes());
        }
        buffers.push((format!("{base}.in_sum2"), sum2_dims, sum2_bytes));
        buffers.push((format!("{base}.counts"), counts_dims, counts_bytes));
    }

    let mut writer = GgufWriter::new();
    writer.add_str("general.type", "imatrix");
    writer.add_str("general.architecture", "dubu-imatrix");
    writer.add_u32("imatrix.version", 1);
    for (name, dims, data) in &buffers {
        writer.add_tensor(name.clone(), dims.clone(), GgmlType::F32, data);
    }
    writer
        .write_to(path)
        .with_context(|| format!("failed to write imatrix GGUF {}", path.display()))?;
    Ok(())
}

/// Extract the union of top-K LM head rows referenced across all calibration anchors so we can
/// project hidden-state quantization error `Δh` directly into logit space in microseconds.
pub(super) fn extract_lm_head_topk_rows(
    gguf_opt: Option<&GgufFile>,
    anchors: &[RefLogitAnchor],
    config: &ModelConfig,
) -> Option<HashMap<usize, Vec<f32>>> {
    let gguf = gguf_opt?;
    let head_name = if gguf.tensors.contains_key("output.weight") {
        "output.weight"
    } else if gguf.tensors.contains_key("token_embd.weight") {
        "token_embd.weight"
    } else {
        return None;
    };
    let info = gguf.tensor_info(head_name).ok()?;
    if info.dims.len() != 2 || info.dims[0] != config.hidden_size {
        return None;
    }
    let cols = info.dims[0];
    let rows = info.dims[1];
    let src_dt = info.ggml_type.to_dtype().ok()?;
    let rb = src_dt.row_bytes(cols).ok()?;
    let raw = gguf.tensor_bytes(head_name).ok()?;

    let mut needed = BTreeSet::new();
    for a in anchors {
        for &id in &a.top_ids {
            if id < rows {
                needed.insert(id);
            }
        }
    }
    let mut out = HashMap::with_capacity(needed.len());
    for id in needed {
        let mut buf = vec![0.0f32; cols];
        if dequantize_row(src_dt, &raw[id * rb..(id + 1) * rb], &mut buf).is_ok() {
            out.insert(id, buf);
        }
    }
    (!out.is_empty()).then_some(out)
}
