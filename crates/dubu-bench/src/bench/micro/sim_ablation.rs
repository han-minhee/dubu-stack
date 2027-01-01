//! Quarantined discrete-event topology simulation ablations (RFC Section G).

use anyhow::{Result, bail};
use dubu_core::sim::{
    AblationReport, CachePolicyAblationReport, run_all_six_ablations, run_cache_policy_ablation,
};

/// Run all 6 RFC Section G controlled ablations in the quarantined simulator.
pub fn run_sim_ablations(seed: u64, json: bool) -> Result<AblationReport> {
    let report = run_all_six_ablations(seed);
    if !report.provenance.is_simulated() {
        bail!("simulation report lost ProvenanceTag::Simulated quarantine marker");
    }

    if json {
        let cache_policy = run_cache_policy_ablation(seed);
        if !cache_policy.provenance.is_simulated() {
            bail!("cache-policy report lost ProvenanceTag::Simulated quarantine marker");
        }
        let payload = serde_json::json!({
            "seed": report.seed,
            "provenance": report.provenance,
            "results": report.results,
            "cache_policy": cache_policy,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
    } else {
        println!(
            "[SIMULATED seed={} — quarantined from physical planner]",
            report.seed
        );
        println!(
            "{:<4} {:<44} {:>12} {:>12} {:<24} {:<6}",
            "ID", "ABLATION", "BASELINE", "TREATMENT", "UNIT", "STATUS"
        );
        for r in &report.results {
            println!(
                "{:<4} {:<44} {:>12.3} {:>12.3} {:<24} {:<6}",
                r.id,
                r.name,
                r.baseline_metric,
                r.treatment_metric,
                r.unit,
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        print_cache_policy_table(&run_cache_policy_ablation(seed));
    }

    let failed: Vec<&str> = report
        .results
        .iter()
        .filter(|r| !r.passed)
        .map(|r| r.name.as_str())
        .collect();
    if !failed.is_empty() {
        bail!("simulation ablation(s) failed: {}", failed.join(", "));
    }
    Ok(report)
}

/// Run the deterministic 5-policy cache-policy ablation (LRU, Clock-LFU, S3-FIFO,
/// S3-FIFO+Ghost, Belady MIN) on the Zipfian scan-burst MoE trace for `seed`.
pub fn run_sim_cache_policy_ablation(seed: u64, json: bool) -> Result<CachePolicyAblationReport> {
    let report = run_cache_policy_ablation(seed);
    if !report.provenance.is_simulated() {
        bail!("cache-policy report lost ProvenanceTag::Simulated quarantine marker");
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_cache_policy_table(&report);
    }
    Ok(report)
}

fn print_cache_policy_table(report: &CachePolicyAblationReport) {
    println!(
        "[SIMULATED cache-policy seed={} experts={} slots={} alpha={:.2} trace={} scan_bursts={}x{}]",
        report.seed,
        report.n_experts,
        report.cache_slots,
        report.zipf_alpha,
        report.trace_len,
        report.scan_bursts,
        report.scan_burst_len
    );
    println!(
        "{:<16} {:>10} {:>10} {:>10} {:>16} {:>10}",
        "POLICY", "HITS", "MISSES", "HIT_RATE", "MIGRATED_BYTES", "GAP_CLOSED"
    );
    for p in &report.policies {
        println!(
            "{:<16} {:>10} {:>10} {:>9.2}% {:>16} {:>9.2}%",
            p.policy,
            p.hits,
            p.misses,
            p.hit_rate * 100.0,
            p.migration_bytes,
            p.gap_closed_pct
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sim_ablation_suite_passes_all_six_and_tags_simulated() {
        let report = run_sim_ablations(42, false).expect("all six ablations should pass");
        assert_eq!(report.seed, 42);
        assert!(report.provenance.is_simulated());
        assert_eq!(report.results.len(), 6);
        assert!(report.results.iter().all(|r| r.passed));
        assert!(report.results.iter().all(|r| r.provenance.is_simulated()));
    }

    #[test]
    fn sim_cache_policy_ablation_tags_simulated_and_compares_five_policies() {
        let report = run_sim_cache_policy_ablation(42, false).unwrap();
        assert!(report.provenance.is_simulated());
        assert_eq!(report.policies.len(), 5);
        assert!(report.policies.iter().all(|p| p.provenance.is_simulated()));
        assert!(report.policy("S3-FIFO+Ghost").unwrap().gap_closed_pct >= 40.0);
    }
}
