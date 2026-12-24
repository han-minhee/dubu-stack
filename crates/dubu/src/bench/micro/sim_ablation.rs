//! Quarantined discrete-event topology simulation ablations (RFC Section G).

use crate::sim::{AblationReport, run_all_six_ablations};
use anyhow::{Result, bail};

/// Run all 6 RFC Section G controlled ablations in the quarantined simulator.
pub fn run_sim_ablations(seed: u64, json: bool) -> Result<AblationReport> {
    let report = run_all_six_ablations(seed);
    if !report.provenance.is_simulated() {
        bail!("simulation report lost ProvenanceTag::Simulated quarantine marker");
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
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
}
