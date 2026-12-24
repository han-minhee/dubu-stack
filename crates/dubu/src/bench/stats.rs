use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bench::schema::finite_or_zero;

/// Deterministic SplitMix64 PRNG for reproducible sampling, bootstrap CIs, and RULER haystacks.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() % (bound as u64)) as usize
    }

    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        if slice.len() <= 1 {
            return;
        }
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencySummary {
    pub count: usize,
    pub min: f64,
    pub mean: f64,
    pub std_dev: f64,
    pub p50: f64,
    pub p90: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
    pub jitter_p99_p50: f64,
}

impl Default for LatencySummary {
    fn default() -> Self {
        Self {
            count: 0,
            min: 0.0,
            mean: 0.0,
            std_dev: 0.0,
            p50: 0.0,
            p90: 0.0,
            p95: 0.0,
            p99: 0.0,
            max: 0.0,
            jitter_p99_p50: 0.0,
        }
    }
}

impl LatencySummary {
    /// Compute percentile and tail-jitter summary using linear interpolation on finite samples.
    pub fn from_samples(samples: &[f64]) -> Self {
        let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted.is_empty() {
            return Self::default();
        }
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let sum: f64 = sorted.iter().sum();
        let mean = sum / n as f64;
        let var = if n > 1 {
            sorted
                .iter()
                .map(|&x| {
                    let d = x - mean;
                    d * d
                })
                .sum::<f64>()
                / (n as f64 - 1.0)
        } else {
            0.0
        };
        let p50 = percentile_sorted(&sorted, 0.50);
        let p90 = percentile_sorted(&sorted, 0.90);
        let p95 = percentile_sorted(&sorted, 0.95);
        let p99 = percentile_sorted(&sorted, 0.99);
        Self {
            count: n,
            min: finite_or_zero(sorted[0]),
            mean: finite_or_zero(mean),
            std_dev: finite_or_zero(var.sqrt()),
            p50: finite_or_zero(p50),
            p90: finite_or_zero(p90),
            p95: finite_or_zero(p95),
            p99: finite_or_zero(p99),
            max: finite_or_zero(sorted[n - 1]),
            jitter_p99_p50: finite_or_zero((p99 - p50).max(0.0)),
        }
    }
}

pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let q = q.clamp(0.0, 1.0);
    let idx = q * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedBootstrapCi {
    pub mean_diff: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub n_pairs: usize,
    pub resamples: usize,
    pub confidence: f64,
}

/// Paired bootstrap 95% CI on `candidate[i] - baseline[i]`.
pub fn paired_bootstrap_ci(
    baseline: &[f64],
    candidate: &[f64],
    resamples: usize,
    seed: u64,
) -> Option<PairedBootstrapCi> {
    let n = baseline.len().min(candidate.len());
    if n == 0 || resamples == 0 {
        return None;
    }
    let diffs: Vec<f64> = baseline[..n]
        .iter()
        .zip(&candidate[..n])
        .map(|(b, c)| c - b)
        .filter(|d| d.is_finite())
        .collect();
    if diffs.is_empty() {
        return None;
    }
    let m = diffs.len();
    let mean_diff = diffs.iter().sum::<f64>() / m as f64;
    let mut rng = SplitMix64::new(seed);
    let mut boot = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut s = 0.0;
        for _ in 0..m {
            s += diffs[rng.next_usize(m)];
        }
        boot.push(s / m as f64);
    }
    boot.sort_by(f64::total_cmp);
    Some(PairedBootstrapCi {
        mean_diff: finite_or_zero(mean_diff),
        ci_low: finite_or_zero(percentile_sorted(&boot, 0.025)),
        ci_high: finite_or_zero(percentile_sorted(&boot, 0.975)),
        n_pairs: m,
        resamples,
        confidence: 0.95,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McNemarResult {
    pub both_pass: usize,
    pub pass_to_fail: usize,
    pub fail_to_pass: usize,
    pub both_fail: usize,
    pub flip_rate: f64,
    pub net_delta_pp: f64,
    pub exact_p_value: f64,
}

/// Exact two-sided McNemar binomial test over paired pass/fail outcomes.
pub fn mcnemar_exact(outcomes: &[(bool, bool)]) -> McNemarResult {
    let mut both_pass = 0usize;
    let mut pass_to_fail = 0usize;
    let mut fail_to_pass = 0usize;
    let mut both_fail = 0usize;
    for &(base_ok, cand_ok) in outcomes {
        match (base_ok, cand_ok) {
            (true, true) => both_pass += 1,
            (true, false) => pass_to_fail += 1,
            (false, true) => fail_to_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let total = outcomes.len();
    let discordant = pass_to_fail + fail_to_pass;
    let flip_rate = if total > 0 {
        discordant as f64 / total as f64
    } else {
        0.0
    };
    let net_delta_pp = if total > 0 {
        ((fail_to_pass as f64) - (pass_to_fail as f64)) * 100.0 / (total as f64)
    } else {
        0.0
    };
    let exact_p_value = exact_binomial_two_sided(pass_to_fail.min(fail_to_pass), discordant);
    McNemarResult {
        both_pass,
        pass_to_fail,
        fail_to_pass,
        both_fail,
        flip_rate: finite_or_zero(flip_rate),
        net_delta_pp: finite_or_zero(net_delta_pp),
        exact_p_value: finite_or_zero(exact_p_value.clamp(0.0, 1.0)),
    }
}

fn exact_binomial_two_sided(k: usize, n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let ln2 = std::f64::consts::LN_2;
    let log_denom = (n as f64) * ln2;
    let mut tail = 0.0f64;
    for i in 0..=k {
        let log_comb = ln_factorial(n) - ln_factorial(i) - ln_factorial(n - i);
        tail += (log_comb - log_denom).exp();
    }
    (2.0 * tail).min(1.0)
}

fn ln_factorial(n: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    (2..=n).map(|k| (k as f64).ln()).sum()
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_lower(&hasher.finalize())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let file = File::open(path)
        .with_context(|| format!("failed to open {} for hashing", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub fn standard_error(samples: &[f64]) -> f64 {
    let finite: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() <= 1 {
        return 0.0;
    }
    let mean = finite.iter().sum::<f64>() / finite.len() as f64;
    let var = finite
        .iter()
        .map(|x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / (finite.len() as f64 - 1.0);
    finite_or_zero((var / finite.len() as f64).sqrt())
}
