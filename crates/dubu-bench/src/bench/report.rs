use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::bench::gate::ComparisonReport;
use crate::bench::pareto::FrontierReport;
use crate::bench::schema::BenchmarkRun;

pub fn save_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(value)?;
    std::fs::write(path, body)
        .with_context(|| format!("failed to write JSON {}", path.display()))?;
    Ok(())
}

pub fn load_json<T: DeserializeOwned>(path: &Path) -> Result<T> {
    let raw =
        std::fs::read(path).with_context(|| format!("failed to read JSON {}", path.display()))?;
    let val = serde_json::from_slice(&raw)
        .with_context(|| format!("failed to parse JSON {}", path.display()))?;
    Ok(val)
}

pub fn write_markdown(path: &Path, markdown: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, markdown)
        .with_context(|| format!("failed to write Markdown {}", path.display()))?;
    Ok(())
}

pub fn render_run_markdown(run: &BenchmarkRun) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Benchmark Report: {}", run.label);
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "- **Run ID:** `{}` | **UTC:** `{}` | **Schema:** `v{}`",
        run.run_id, run.created_utc, run.schema_version
    );
    let _ = writeln!(
        md,
        "- **Engine:** `{}` ({}) | **Device:** `{}` (`{}`)",
        run.provenance.engine_kind,
        run.provenance.engine_version,
        run.provenance.device_name,
        run.provenance.backend
    );
    let _ = writeln!(
        md,
        "- **Model:** `{}` | **KV:** `{}` | **Max Ctx:** `{}`",
        run.provenance.model_id,
        run.provenance.kv_dtype.as_deref().unwrap_or("unknown"),
        run.provenance
            .max_context_len
            .map_or_else(|| "unknown".to_owned(), |c| c.to_string())
    );
    if let Some(ref mem) = run.memory {
        let _ = writeln!(
            md,
            "- **Memory:** weights {:.2} MiB, KV {:.2} MiB, scratch {:.2} MiB ({:.2} bpw est.)",
            mem.gpu_weight_bytes as f64 / (1024.0 * 1024.0),
            mem.kv_cache_bytes as f64 / (1024.0 * 1024.0),
            mem.scratch_bytes as f64 / (1024.0 * 1024.0),
            mem.estimated_bpw.unwrap_or(0.0)
        );
    }
    if let Some(ref sc) = run.scope {
        let _ = writeln!(
            md,
            "- **Execution Scope:** `{}` (`{}/{}` layers loaded, `{}` selected)",
            sc.scope.as_str(),
            sc.loaded_n_layers,
            sc.original_n_layers,
            sc.selected_layers.len()
        );
    }

    if let Some(ref perf) = run.perf {
        let _ = writeln!(md, "\n## Tier 1 — Performance & Latency Distributions\n");
        let _ = writeln!(
            md,
            "SLO target: `TTFT <= {:.0} ms`, `ITL P95 <= {:.0} ms`, `TPOT <= {:.0} ms`.\n",
            perf.slo.ttft_ms, perf.slo.itl_p95_ms, perf.slo.tpot_ms
        );
        let _ = writeln!(
            md,
            "| Prompt | Decode | Conc | TTFT P50 / P99 (ms) | TPOT P50 (ms) | ITL P95 / P99 (ms) | Prefill tok/s | Decode tok/s | Goodput req/s | SLO % | BW % |"
        );
        let _ = writeln!(
            md,
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for c in &perf.cells {
            let bw = c
                .peak_bandwidth_pct_median
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}%"));
            let _ = writeln!(
                md,
                "| {} | {} | {} | {:.1} / {:.1} | {:.2} | {:.2} / {:.2} | {:.1} | {:.2} | {:.2} | {:.1}% | {} |",
                c.prompt_tokens,
                c.decode_tokens,
                c.concurrency,
                c.ttft_ms.p50,
                c.ttft_ms.p99,
                c.tpot_ms.p50,
                c.itl_ms.p95,
                c.itl_ms.p99,
                c.prefill_tok_s_median,
                c.aggregate_decode_tok_s,
                c.goodput_req_s,
                c.slo_attainment_pct,
                bw
            );
        }
    }

    if let Some(ref q) = run.quant {
        let _ = writeln!(
            md,
            "\n## Tier 2 — Quantization Fidelity & Distribution Drift\n"
        );
        let _ = writeln!(
            md,
            "- **Scored Tokens:** {} | **Overall PPL:** `{:.4} ± {:.4}` | **Entropy:** `{:.3} nats`",
            q.total_tokens_scored, q.overall_ppl, q.overall_ppl_se, q.overall_entropy_nats
        );
        if let Some(ref rc) = q.overall_ref_cmp {
            let _ = writeln!(
                md,
                "- **Vs Reference (`{}`):** KLD mean `{:.6}` (P95 `{:.5}`, P99 `{:.5}`, Max `{:.5}`), JSD `{:.6}`, TVD `{:.5}`, Top-1 Flip Rate `{:.2}%`, Top-5 Recall `{:.2}%`",
                q.ref_model_id.as_deref().unwrap_or("ref"),
                rc.kld_mean,
                rc.kld_p95,
                rc.kld_p99,
                rc.kld_max,
                rc.jsd_mean,
                rc.tvd_mean,
                rc.top1_flip_rate * 100.0,
                rc.top5_rank_overlap * 100.0
            );
        }
        let _ = writeln!(
            md,
            "\n| Domain | Tokens | PPL | Mean NLL | KLD Mean | KLD P99 | KLD Max | Top-1 Flip % |"
        );
        let _ = writeln!(
            md,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        );
        for dm in q.domains.values() {
            let (km, kp, kmax, fl) = match &dm.ref_cmp {
                Some(r) => (
                    format!("{:.6}", r.kld_mean),
                    format!("{:.5}", r.kld_p99),
                    format!("{:.5}", r.kld_max),
                    format!("{:.2}%", r.top1_flip_rate * 100.0),
                ),
                None => (
                    "-".to_owned(),
                    "-".to_owned(),
                    "-".to_owned(),
                    "-".to_owned(),
                ),
            };
            let _ = writeln!(
                md,
                "| {} | {} | {:.4} | {:.5} | {} | {} | {} | {} |",
                dm.domain, dm.tokens_scored, dm.ppl, dm.mean_nll, km, kp, kmax, fl
            );
        }
    }

    if let Some(ref b) = run.behavioral {
        let _ = writeln!(
            md,
            "\n## Tier 3 — Behavioral Canaries & RULER Long Context\n"
        );
        let _ = writeln!(
            md,
            "- **Overall Accuracy:** `{:.1}%` ({}/{}) | **Degeneracy Rate:** `{:.2}%` ({}/{})",
            b.overall_accuracy_pct,
            b.passed_tasks,
            b.total_tasks,
            b.degeneracy_rate * 100.0,
            b.degeneracy_count,
            b.total_tasks
        );
        if let Some(ref rs) = b.reasoning_summary {
            let _ = writeln!(
                md,
                "- **Reasoning (`<think>`) Telemetry:** think_tokens `{}` | answer_tokens `{}` | unterminated `{}`",
                rs.think_tokens, rs.answer_tokens, rs.unterminated_think
            );
        }
        let _ = writeln!(md, "\n| Category | Passed | Total | Accuracy |");
        let _ = writeln!(md, "| --- | ---: | ---: | ---: |");
        for (cat, sc) in &b.categories {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {:.1}% |",
                cat, sc.passed, sc.total, sc.accuracy_pct
            );
        }
        if let Some(ref r) = b.ruler
            && !r.heatmap.is_empty()
        {
            let _ = writeln!(md, "\n### RULER Length × Depth Heatmap (%)\n");
            let mut depths: Vec<usize> = r.by_depth_pct.keys().copied().collect();
            depths.sort_unstable();
            let _ = write!(md, "| Context Len |");
            for d in &depths {
                let _ = write!(md, " {d}% Depth |");
            }
            let _ = writeln!(md, " All Tasks |");
            let _ = write!(md, "| ---: |");
            for _ in &depths {
                let _ = write!(md, " ---: |");
            }
            let _ = writeln!(md, " ---: |");
            for (len, row) in &r.heatmap {
                let _ = write!(md, "| {len} |");
                for d in &depths {
                    let cell = row
                        .get(d)
                        .map_or_else(|| "-".to_owned(), |v| format!("{v:.0}%"));
                    let _ = write!(md, " {cell} |");
                }
                let all_len = r
                    .by_length_pct
                    .get(len)
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.0}%"));
                let _ = writeln!(md, " {all_len} |");
            }
        }
    }

    if let Some(ref ls) = run.layers {
        let _ = writeln!(
            md,
            "\n## Scoped Layer & Operator Benchmarks (`{}`)\n",
            ls.scope.as_str()
        );
        let _ = writeln!(
            md,
            "- **Loaded Layers:** `{}/{}` | **Selected Layers:** `{}`",
            ls.loaded_n_layers,
            ls.original_n_layers,
            ls.selected_layers
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        );
        if !ls.cells.is_empty() {
            let _ = writeln!(
                md,
                "\n| Mode | Layers | B | KV Pos | P50 (ms) | P95 (ms) | tok/s | Active (MiB) | Eff GB/s | Peak BW % | Launches |"
            );
            let _ = writeln!(
                md,
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for c in &ls.cells {
                let layer_label = if c.target_layers.len() == 1 {
                    format!("L{}", c.target_layers[0])
                } else if c.target_layers.len() >= 2 {
                    let first = c.target_layers[0];
                    let last = c.target_layers[c.target_layers.len() - 1];
                    if last + 1 - first == c.target_layers.len() {
                        format!("L{}..={} ({})", first, last, c.target_layers.len())
                    } else {
                        format!("{} layers", c.target_layers.len())
                    }
                } else {
                    "-".to_owned()
                };
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {:.3} | {:.3} | {:.1} | {:.2} | {:.1} | {:.1}% | {} |",
                    c.mode,
                    layer_label,
                    c.batch_size,
                    c.kv_pos,
                    c.latency_ms.p50,
                    c.latency_ms.p95,
                    c.tok_s,
                    c.active_bytes as f64 / (1024.0 * 1024.0),
                    c.effective_bandwidth_gbs,
                    c.peak_bandwidth_pct,
                    c.total_kernel_launches
                );
            }
        }

        let synced_rows: Vec<(usize, usize, &dubu_models::models::LayerOpBreakdown)> = ls
            .cells
            .iter()
            .filter_map(|c| {
                c.synced_profile
                    .as_ref()
                    .map(|p| p.layers.iter().map(move |lb| (c.batch_size, c.kv_pos, lb)))
            })
            .flatten()
            .collect();
        if !synced_rows.is_empty() {
            let _ = writeln!(md, "\n### Per-Operator Breakdown (Synced Profile)\n");
            let _ = writeln!(
                md,
                "| B | KV | Layer | Kind | Total ms | Attn+QKV | RoPE+KV | Indexer | Attn | O-Proj | FFN Norm | FFN/MoE | Comm | Other |"
            );
            let _ = writeln!(
                md,
                "| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for (b, kv, lb) in synced_rows {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
                    b,
                    kv,
                    lb.layer_idx,
                    lb.layer_kind,
                    lb.total_ms,
                    lb.attn_norm_qkv_ms,
                    lb.rope_kv_ms,
                    lb.indexer_ms,
                    lb.attn_ms,
                    lb.o_proj_ms,
                    lb.ffn_norm_ms,
                    lb.ffn_or_moe_ms,
                    lb.comm_ms,
                    lb.other_ms
                );
            }
        }

        if !ls.projected_full_model.is_empty() {
            let _ = writeln!(md, "\n### Projected Full-Model Extrapolation\n");
            let _ = writeln!(
                md,
                "| Orig Layers | Measured | B | KV Pos | Est Step ms | Est tok/s | Method |"
            );
            let _ = writeln!(md, "| ---: | ---: | ---: | ---: | ---: | ---: | --- |");
            for p in &ls.projected_full_model {
                let _ = writeln!(
                    md,
                    "| {} | {} | {} | {} | {:.2} | {:.1} | `{}` |",
                    p.original_n_layers,
                    p.measured_n_layers,
                    p.batch_size,
                    p.kv_pos,
                    p.estimated_step_ms,
                    p.estimated_tok_s,
                    p.method
                );
            }
        }

        if !ls.layer_drift.is_empty() {
            let _ = writeln!(md, "\n### Per-Layer Activation Drift (`.dubu-act`)\n");
            let _ = writeln!(
                md,
                "| Layer | Kind | Cosine Sim | Rel L2 | SQNR (dB) | Max Abs Err | RMS Ratio |"
            );
            let _ = writeln!(md, "| ---: | --- | ---: | ---: | ---: | ---: | ---: |");
            for d in &ls.layer_drift {
                let _ = writeln!(
                    md,
                    "| {} | {} | {:.6} | {:.5} | {:.2} | {:.5} | {:.4} |",
                    d.layer_idx,
                    d.layer_kind,
                    d.cosine_similarity,
                    d.rel_l2_error,
                    d.sqnr_db,
                    d.max_abs_err,
                    d.rms_ratio
                );
            }
        }
    }

    if !run.external.is_empty() {
        let _ = writeln!(md, "\n## Tier 4 — Ingested External Harness Results\n");
        for ext in &run.external {
            let _ = writeln!(
                md,
                "### `{}` (`{}`)\n",
                ext.suite_name,
                &ext.source_sha256[..12.min(ext.source_sha256.len())]
            );
            for (k, v) in &ext.headline_metrics {
                let _ = writeln!(md, "- `{k}`: `{v:.4}`");
            }
        }
    }
    md
}

pub fn render_comparison_markdown(cmp: &ComparisonReport) -> String {
    let mut md = String::new();
    let badge = if cmp.passed { "PASS" } else { "FAIL" };
    let _ = writeln!(
        md,
        "# Promotion Gate Comparison: `{}` vs `{}` — **{}**",
        cmp.baseline_label, cmp.candidate_label, badge
    );
    let _ = writeln!(md);
    let _ = writeln!(
        md,
        "- **Policy:** `{}` | **Provenance Check:** `{}`",
        cmp.policy_name,
        if cmp.provenance_ok { "OK" } else { "FAILED" }
    );
    if !cmp.provenance_issues.is_empty() {
        for iss in &cmp.provenance_issues {
            let _ = writeln!(md, "  - Provenance issue: {iss}");
        }
    }

    if let Some(ref pd) = cmp.perf_delta {
        let _ = writeln!(md, "\n## Performance & Memory Deltas\n");
        let _ = writeln!(
            md,
            "- **Decode Speedup:** `{:.2}x` | **Prefill Speedup:** `{:.2}x` | **Goodput Ratio:** `{:.2}x`",
            pd.decode_speedup, pd.prefill_speedup, pd.goodput_ratio
        );
        let _ = writeln!(
            md,
            "- **TTFT P50 Ratio:** `{:.2}x` | **ITL P95 Ratio:** `{:.2}x` | **Min SLO Attainment:** `{:.1}%`",
            pd.ttft_p50_ratio, pd.itl_p95_ratio, pd.candidate_min_slo_attainment_pct
        );
        if let Some(mr) = pd.memory_ratio {
            let _ = writeln!(md, "- **Weight Memory Footprint Ratio:** `{mr:.3}x`");
        }
    }

    if let Some(ref qd) = cmp.quant_delta {
        let _ = writeln!(md, "\n## Quantization Fidelity Deltas\n");
        let _ = writeln!(
            md,
            "- **Overall PPL:** `{:.4}` -> `{:.4}` (`{:+.3}%`)",
            qd.baseline_ppl,
            qd.candidate_ppl,
            qd.ppl_rel_increase * 100.0
        );
        if let Some(ref ci) = qd.nll_bootstrap_ci {
            let _ = writeln!(
                md,
                "- **Paired Chunk NLL Delta 95% CI:** `{:+.5}` `[{:+.5}, {:+.5}]` (n={})",
                ci.mean_diff, ci.ci_low, ci.ci_high, ci.n_pairs
            );
        }
        if let Some(ref rc) = qd.worst_domain_ppl_rel {
            let _ = writeln!(
                md,
                "- **Worst Domain PPL Delta:** `{}` (`{:+.3}%`)",
                rc.0,
                rc.1 * 100.0
            );
        }
        if let Some(kld) = qd.kld_mean {
            let _ = writeln!(
                md,
                "- **KLD Mean / P95 / P99 / Max:** `{:.6}` / `{}` / `{:.5}` / `{}` | **JSD Mean:** `{:.6}` | **Top-1 Flip Rate:** `{:.2}%`",
                kld,
                qd.kld_p95
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.5}")),
                qd.kld_p99.unwrap_or(0.0),
                qd.kld_max
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.5}")),
                qd.jsd_mean.unwrap_or(0.0),
                qd.top1_flip_rate.unwrap_or(0.0) * 100.0
            );
        }
        if let Some(ref ga) = qd.greedy_agreement {
            let _ = writeln!(
                md,
                "- **32-Token Greedy Agreement:** exact `{:.1}%`, mean prefix `{:.1}` tok, token match `{:.1}%` (`token_ids={}`)",
                ga.exact_match_rate * 100.0,
                ga.mean_prefix_match_tokens,
                ga.token_level_agreement * 100.0,
                ga.used_token_ids
            );
        }
    }

    if let Some(ref bd) = cmp.behavioral_delta {
        let _ = writeln!(md, "\n## Behavioral Flip Matrix (McNemar Exact)\n");
        let _ = writeln!(
            md,
            "| Category | Both Pass | Pass->Fail | Fail->Pass | Flip Rate | Net Delta | Exact p |"
        );
        let _ = writeln!(md, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
        let _ = writeln!(
            md,
            "| **overall** | {} | {} | {} | {:.2}% | {:+.2} pp | {:.4} |",
            bd.overall.both_pass,
            bd.overall.pass_to_fail,
            bd.overall.fail_to_pass,
            bd.overall.flip_rate * 100.0,
            bd.overall.net_delta_pp,
            bd.overall.exact_p_value
        );
        for (cat, mc) in &bd.per_category {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {:.2}% | {:+.2} pp | {:.4} |",
                cat,
                mc.both_pass,
                mc.pass_to_fail,
                mc.fail_to_pass,
                mc.flip_rate * 100.0,
                mc.net_delta_pp,
                mc.exact_p_value
            );
        }
        if !bd.regressed_task_ids.is_empty() {
            let _ = writeln!(
                md,
                "\n- **Regressed Tasks (`pass -> fail`):** `{}`",
                bd.regressed_task_ids.join("`, `")
            );
        }
    }

    if let Some(ref rd) = cmp.reasoning_delta {
        let _ = writeln!(
            md,
            "\n## Reasoning-Length Telemetry (`<think>...</think>`)\n"
        );
        let _ = writeln!(
            md,
            "- **Prompts:** `{}` | **Mean Think Tokens:** `{:.1}` -> `{:.1}` (ratio `{}`) | **Unterminated `<think>`:** `{}` -> `{}` | **Answer Preserved:** `{}`",
            rd.n_reasoning_prompts,
            rd.baseline_mean_think_tokens,
            rd.candidate_mean_think_tokens,
            rd.think_length_ratio_vs_baseline
                .map_or_else(|| "-".to_owned(), |r| format!("{r:.2}x")),
            rd.baseline_unterminated_count,
            rd.candidate_unterminated_count,
            rd.answer_preserved_rate
                .map_or_else(|| "-".to_owned(), |p| format!("{:.1}%", p * 100.0))
        );
    }

    if let Some(ref ld) = cmp.layer_delta {
        let _ = writeln!(md, "\n## Scoped Layer & Operator Deltas\n");
        let _ = writeln!(
            md,
            "- **Geomean Cell Speedup:** `{}` | **Projected Full-Model Speedup:** `{}`",
            ld.geomean_speedup
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}x")),
            ld.projected_speedup
                .map_or_else(|| "-".to_owned(), |v| format!("{v:.3}x")),
        );
        if ld.worst_layer_rel_l2.is_some() || ld.min_layer_sqnr_db.is_some() {
            let _ = writeln!(
                md,
                "- **Candidate Activation Drift:** worst Rel L2 `{}`, min SQNR `{}`",
                ld.worst_layer_rel_l2
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.5}")),
                ld.min_layer_sqnr_db
                    .map_or_else(|| "-".to_owned(), |v| format!("{v:.2} dB")),
            );
        }
        if !ld.cells.is_empty() {
            let _ = writeln!(
                md,
                "\n| Mode | Layers | B | KV Pos | Base P50 ms | Cand P50 ms | Speedup | Base GB/s | Cand GB/s |"
            );
            let _ = writeln!(
                md,
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for c in &ld.cells {
                let _ = writeln!(
                    md,
                    "| {} | {:?} | {} | {} | {:.3} | {:.3} | {:.3}x | {:.1} | {:.1} |",
                    c.mode,
                    c.target_layers,
                    c.batch_size,
                    c.kv_pos,
                    c.base_p50_ms,
                    c.cand_p50_ms,
                    c.speedup,
                    c.base_bw_gbs,
                    c.cand_bw_gbs
                );
            }
        }
        if !ld.operator_deltas.is_empty() {
            let _ = writeln!(md, "\n### Operator Speedups\n");
            let _ = writeln!(md, "| Operator | Base ms | Cand ms | Speedup |");
            let _ = writeln!(md, "| --- | ---: | ---: | ---: |");
            for op in &ld.operator_deltas {
                let _ = writeln!(
                    md,
                    "| `{}` | {:.3} | {:.3} | {:.3}x |",
                    op.operator, op.base_ms, op.cand_ms, op.speedup
                );
            }
        }
    }

    let _ = writeln!(md, "\n## Gate Checklist\n");
    let _ = writeln!(md, "| Check | Measured | Threshold | Status | Detail |");
    let _ = writeln!(md, "| --- | --- | --- | :---: | --- |");
    for gc in &cmp.gate_checks {
        let st = if gc.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            md,
            "| `{}` | {} | {} | **{}** | {} |",
            gc.name, gc.measured, gc.threshold, st, gc.detail
        );
    }
    if !cmp.remediations.is_empty() {
        let _ = writeln!(md, "\n## Symptom-Guided Remediation Triage\n");
        let _ = writeln!(md, "| Symptom | Root Cause | Targeted Fix |");
        let _ = writeln!(md, "| --- | --- | --- |");
        for rem in &cmp.remediations {
            let _ = writeln!(
                md,
                "| {} | {} | {} |",
                rem.symptom, rem.root_cause, rem.targeted_fix
            );
        }
    }
    md
}

pub fn render_frontier_markdown(f: &FrontierReport) -> String {
    let mut md = String::new();
    let _ = writeln!(md, "# Multi-Objective Pareto Frontier\n");
    let _ = writeln!(
        md,
        "- **Pareto-Optimal Set:** `{}`",
        if f.pareto_optimal_labels.is_empty() {
            "none".to_owned()
        } else {
            f.pareto_optimal_labels.join("`, `")
        }
    );
    let _ = writeln!(
        md,
        "- **Leaders:** Fastest=`{}`, Smallest=`{}`, Highest Fidelity=`{}`, Best Behavioral=`{}`\n",
        f.fastest_label.as_deref().unwrap_or("-"),
        f.smallest_label.as_deref().unwrap_or("-"),
        f.highest_fidelity_label.as_deref().unwrap_or("-"),
        f.best_behavioral_label.as_deref().unwrap_or("-")
    );
    let show_total = f
        .points
        .iter()
        .any(|p| p.total_resident_bytes.is_some() || p.kv_cache_bytes.is_some());
    if show_total {
        let _ = writeln!(
            md,
            "| Candidate | Weight (GiB) | Total Mem (GiB) | Est. bpw | Decode tok/s | Goodput req/s | KLD Mean | KLD P99 | PPL | Behavioral % | Frontier |"
        );
        let _ = writeln!(
            md,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
    } else {
        let _ = writeln!(
            md,
            "| Candidate | Size (GiB) | Est. bpw | Decode tok/s | Goodput req/s | KLD Mean | KLD P99 | PPL | Behavioral % | Frontier |"
        );
        let _ = writeln!(
            md,
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
        );
    }
    for p in &f.points {
        let sz = p.model_bytes.map_or_else(
            || "-".to_owned(),
            |b| format!("{:.2}", b as f64 / (1024.0 * 1024.0 * 1024.0)),
        );
        let total_sz = p
            .total_resident_bytes
            .filter(|&b| b > 0)
            .or_else(|| p.model_bytes.map(|m| m + p.kv_cache_bytes.unwrap_or(0)))
            .map_or_else(
                || "-".to_owned(),
                |b| format!("{:.2}", b as f64 / (1024.0 * 1024.0 * 1024.0)),
            );
        let bpw = p
            .effective_bpw
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
        let dec = p
            .decode_tok_s
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
        let gp = p
            .goodput_req_s
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
        let kld = p
            .kld_mean
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.5}"));
        let kld99 = p
            .kld_p99
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.4}"));
        let ppl = p.ppl.map_or_else(|| "-".to_owned(), |v| format!("{v:.3}"));
        let beh = p
            .behavioral_score_pct
            .map_or_else(|| "-".to_owned(), |v| format!("{v:.1}%"));
        let status = if p.is_pareto_optimal {
            "**PARETO**"
        } else {
            "dominated"
        };
        if show_total {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                p.label, sz, total_sz, bpw, dec, gp, kld, kld99, ppl, beh, status
            );
        } else {
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                p.label, sz, bpw, dec, gp, kld, kld99, ppl, beh, status
            );
        }
    }
    md
}
