//! Arbitrary K-engine heterogeneous M-dimension token-split planner.
//!
//! Uses water-filling equilibrium over per-engine roofline + dispatch + handoff models,
//! respects per-engine alignment / min / max chunk constraints, and enforces a strict
//! no-regression fallback to the single fastest engine.

use serde::{Deserialize, Serialize};

use crate::core::NpuPowerProfile;
use crate::topo::{ComputeKind, ComputeNodeId, ContentionGroupId};

/// Specification of one compute engine participating in heterogeneous M-split scheduling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeteroEngineSpec {
    pub node_id: ComputeNodeId,
    pub name: String,
    pub kind: ComputeKind,
    pub eff_tflops: f64,
    pub eff_bw_bytes_per_sec: f64,
    pub dispatch_overhead_us: f64,
    pub handoff_us_per_mb: f64,
    pub min_chunk_m: usize,
    pub align_m: usize,
    /// Upper bound on chunk rows assigned to this engine (`0` means unbounded).
    pub max_chunk_m: usize,
    pub contention_group: Option<ContentionGroupId>,
    /// Active power draw under load (Watts; `0.0` = unknown).
    #[serde(default)]
    pub active_power_watts: f64,
    /// Idle power draw while waiting on peers (Watts; `0.0` = negligible).
    #[serde(default)]
    pub idle_power_watts: f64,
    /// Optional shared SoC package TDP / PPT contention group (STAPM/PPT coupling).
    #[serde(default)]
    pub package_tdp_group: Option<ContentionGroupId>,
}

/// Power-performance Pareto objective passed to [`solve_hetero_m_split_pareto`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PowerParetoObjective {
    pub profile: NpuPowerProfile,
    pub power_budget_watts: Option<f64>,
    pub package_tdp_watts: Option<f64>,
    pub alpha_energy: f64,
}

impl Default for PowerParetoObjective {
    fn default() -> Self {
        Self {
            profile: NpuPowerProfile::Balanced,
            power_budget_watts: None,
            package_tdp_watts: None,
            alpha_energy: 0.0,
        }
    }
}

/// Resulting token allocation plan across `engines`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeteroSplitPlan {
    pub counts: Vec<usize>,
    pub should_split: bool,
    pub predicted_makespan_us: f64,
    pub fastest_single_us: f64,
    pub predicted_speedup: f64,
    #[serde(default)]
    pub predicted_energy_mj: f64,
    #[serde(default)]
    pub predicted_avg_watts: f64,
    #[serde(default)]
    pub baseline_energy_mj: f64,
    #[serde(default)]
    pub predicted_edp_ratio: f64,
    #[serde(default)]
    pub pareto_optimal: bool,
}

#[inline]
fn engine_cap(engine: &HeteroEngineSpec, m: usize) -> usize {
    if engine.max_chunk_m == 0 {
        m
    } else {
        engine.max_chunk_m.min(m)
    }
}

#[inline]
fn engine_eta(contention_eta: &[f64], idx: usize) -> f64 {
    contention_eta
        .get(idx)
        .copied()
        .unwrap_or(1.0)
        .clamp(1e-6, 1.0)
}

/// Exact per-engine execution time model (microseconds) for an `(m_i, k) x (k, n)` FP16 GEMM slice:
/// `T_i(m_i) = dispatch_us + handoff_us(m_i, k, n) + max(compute_us(m_i, n, k, eta_i), mem_us(m_i, n, k, eta_i))`.
#[inline]
fn engine_time_us(engine: &HeteroEngineSpec, m_i: usize, n: usize, k: usize, eta_i: f64) -> f64 {
    if m_i == 0 {
        return 0.0;
    }
    let eta = eta_i.clamp(1e-6, 1.0);
    let m_f = m_i as f64;
    let n_f = n as f64;
    let k_f = k as f64;

    let bytes_per_elem = 2.0;
    let flops = 2.0 * m_f * n_f * k_f;
    let eff_flops_per_sec = (engine.eff_tflops.max(0.0) * 1.0e12 * eta).max(1.0);
    let compute_us = (flops / eff_flops_per_sec) * 1.0e6;

    let total_bytes = (m_f * k_f + k_f * n_f + m_f * n_f) * bytes_per_elem;
    let eff_bw = (engine.eff_bw_bytes_per_sec.max(0.0) * eta).max(1.0);
    let mem_us = (total_bytes / eff_bw) * 1.0e6;

    let handoff_bytes = m_f * (k_f + n_f) * bytes_per_elem;
    let handoff_us = (handoff_bytes / 1.0e6) * engine.handoff_us_per_mb.max(0.0);

    engine.dispatch_overhead_us.max(0.0) + handoff_us + compute_us.max(mem_us)
}

fn plan_makespan_us(
    engines: &[HeteroEngineSpec],
    counts: &[usize],
    n: usize,
    k: usize,
    contention_eta: &[f64],
) -> f64 {
    let mut makespan = 0.0f64;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            let t = engine_time_us(&engines[i], c, n, k, engine_eta(contention_eta, i));
            if t > makespan {
                makespan = t;
            }
        }
    }
    makespan
}

/// Largest integer `m_i` in `[0, cap]` such that `engine_time_us(engine, m_i, n, k, eta_i) <= target_us`.
fn max_m_for_budget(
    engine: &HeteroEngineSpec,
    cap: usize,
    n: usize,
    k: usize,
    eta_i: f64,
    target_us: f64,
) -> usize {
    if cap == 0 || target_us <= 0.0 {
        return 0;
    }
    if engine_time_us(engine, 1, n, k, eta_i) > target_us {
        return 0;
    }
    if engine_time_us(engine, cap, n, k, eta_i) <= target_us {
        return cap;
    }
    let mut lo = 1usize;
    let mut hi = cap;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if engine_time_us(engine, mid, n, k, eta_i) <= target_us {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

fn snap_and_refine(
    engines: &[HeteroEngineSpec],
    subset: &[usize],
    m: usize,
    n: usize,
    k: usize,
    contention_eta: &[f64],
) -> Option<(Vec<usize>, f64)> {
    if subset.is_empty() {
        return None;
    }
    let total_cap: usize = subset
        .iter()
        .map(|&i| engine_cap(&engines[i], m))
        .fold(0usize, usize::saturating_add);
    if total_cap < m {
        return None;
    }

    // Continuous binary search for minimum makespan covering all `m` tokens.
    let mut hi = subset
        .iter()
        .map(|&i| {
            let cap = engine_cap(&engines[i], m);
            engine_time_us(&engines[i], cap, n, k, engine_eta(contention_eta, i))
        })
        .fold(0.0f64, f64::max)
        .max(1.0);
    let mut lo = 0.0f64;
    for _ in 0..52 {
        let mid = 0.5 * (lo + hi);
        let covered: usize = subset
            .iter()
            .map(|&i| {
                max_m_for_budget(
                    &engines[i],
                    engine_cap(&engines[i], m),
                    n,
                    k,
                    engine_eta(contention_eta, i),
                    mid,
                )
            })
            .fold(0usize, usize::saturating_add);
        if covered >= m {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut counts = vec![0usize; engines.len()];
    let mut assigned = 0usize;
    for &i in subset {
        let e = &engines[i];
        let cap = engine_cap(e, m);
        let align = e.align_m.max(1);
        let raw = max_m_for_budget(e, cap, n, k, engine_eta(contention_eta, i), hi);
        let mut c = (raw / align) * align;
        if c < e.min_chunk_m {
            c = 0;
        }
        c = c.min(cap);
        counts[i] = c;
        assigned += c;
    }

    // Trim excess if rounding/coverage exceeded `m`.
    while assigned > m {
        let excess = assigned - m;
        let mut best: Option<(usize, usize, f64)> = None;
        for &i in subset {
            let c = counts[i];
            if c == 0 {
                continue;
            }
            let e = &engines[i];
            let align = e.align_m.max(1);
            let step = if excess < align { excess } else { align.min(c) };
            let next_c = c - step;
            if next_c > 0 && next_c < e.min_chunk_m {
                continue;
            }
            if c.is_multiple_of(align) && step == align && excess >= align {
                let t_cur = engine_time_us(e, c, n, k, engine_eta(contention_eta, i));
                if best.is_none_or(|b| t_cur > b.2) {
                    best = Some((i, step, t_cur));
                }
            }
        }
        if best.is_none() {
            // Fallback trim without alignment restriction when `m` is odd.
            for &i in subset {
                let c = counts[i];
                if c == 0 {
                    continue;
                }
                let e = &engines[i];
                let step = excess.min(c);
                let next_c = c - step;
                if next_c > 0 && next_c < e.min_chunk_m {
                    continue;
                }
                let t_cur = engine_time_us(e, c, n, k, engine_eta(contention_eta, i));
                if best.is_none_or(|b| t_cur > b.2) {
                    best = Some((i, step, t_cur));
                }
            }
        }
        if let Some((idx, step, _)) = best {
            counts[idx] -= step;
            assigned -= step;
        } else {
            // Force exact sum by reducing the largest allocation.
            let idx = *subset.iter().max_by_key(|&&i| counts[i])?;
            let step = excess.min(counts[idx]);
            counts[idx] -= step;
            assigned -= step;
        }
    }

    // Fill deficit in aligned chunks first, then place odd remainder on flexible engine.
    while assigned < m {
        let rem = m - assigned;
        let mut best_aligned: Option<(usize, usize, f64)> = None;
        for &i in subset {
            let e = &engines[i];
            let cap = engine_cap(e, m);
            let align = e.align_m.max(1);
            if counts[i] >= cap || rem < align {
                continue;
            }
            let min_add = if counts[i] == 0 && e.min_chunk_m > 0 {
                e.min_chunk_m.div_ceil(align) * align
            } else {
                align
            };
            if min_add > rem || counts[i] + min_add > cap {
                continue;
            }
            let next_t =
                engine_time_us(e, counts[i] + min_add, n, k, engine_eta(contention_eta, i));
            if best_aligned.is_none_or(|b| next_t < b.2) {
                best_aligned = Some((i, min_add, next_t));
            }
        }

        if let Some((idx, add, _)) = best_aligned {
            counts[idx] += add;
            assigned += add;
            continue;
        }

        // Odd remainder `< align` for all aligned engines: prefer `align_m == 1` engines first
        // so strictly aligned accelerators stay aligned whenever possible.
        let mut best_tail: Option<(usize, usize, f64)> = None;
        for prefer_unaligned_engine in [true, false] {
            for &i in subset {
                let e = &engines[i];
                let cap = engine_cap(e, m);
                if prefer_unaligned_engine && e.align_m.max(1) != 1 {
                    continue;
                }
                if counts[i] >= cap {
                    continue;
                }
                let add = rem.min(cap - counts[i]);
                let next_c = counts[i] + add;
                let next_t = engine_time_us(e, next_c, n, k, engine_eta(contention_eta, i));
                if best_tail.is_none_or(|b| next_t < b.2) {
                    best_tail = Some((i, add, next_t));
                }
            }
            if best_tail.is_some() {
                break;
            }
        }

        if let Some((idx, add, _)) = best_tail {
            counts[idx] += add;
            assigned += add;
        } else {
            return None;
        }
    }

    // Local pairwise aligned-chunk transfer refinement to eliminate rounding skew.
    let mut cur_makespan = plan_makespan_us(engines, &counts, n, k, contention_eta);
    for _ in 0..64 {
        let Some(&hi_idx) = subset
            .iter()
            .filter(|&&i| counts[i] > 0)
            .max_by(|&&a, &&b| {
                let ta =
                    engine_time_us(&engines[a], counts[a], n, k, engine_eta(contention_eta, a));
                let tb =
                    engine_time_us(&engines[b], counts[b], n, k, engine_eta(contention_eta, b));
                ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
            })
        else {
            break;
        };

        let mut improved = false;
        let hi_align = engines[hi_idx].align_m.max(1);
        for &lo_idx in subset {
            if lo_idx == hi_idx {
                continue;
            }
            let lo_align = engines[lo_idx].align_m.max(1);
            let step = lcm(hi_align, lo_align);
            if counts[hi_idx] < step {
                continue;
            }
            let next_hi = counts[hi_idx] - step;
            let next_lo = counts[lo_idx] + step;
            if next_hi > 0 && next_hi < engines[hi_idx].min_chunk_m {
                continue;
            }
            if next_lo < engines[lo_idx].min_chunk_m || next_lo > engine_cap(&engines[lo_idx], m) {
                continue;
            }
            // Keep both engines aligned when they were already aligned.
            if !counts[hi_idx].is_multiple_of(hi_align) || !counts[lo_idx].is_multiple_of(lo_align)
            {
                continue;
            }
            let prev_hi = counts[hi_idx];
            let prev_lo = counts[lo_idx];
            counts[hi_idx] = next_hi;
            counts[lo_idx] = next_lo;
            let cand_makespan = plan_makespan_us(engines, &counts, n, k, contention_eta);
            if cand_makespan + 1e-6 < cur_makespan {
                cur_makespan = cand_makespan;
                improved = true;
                break;
            } else {
                counts[hi_idx] = prev_hi;
                counts[lo_idx] = prev_lo;
            }
        }
        if !improved {
            break;
        }
    }

    Some((counts, cur_makespan))
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a.max(1)
}

fn lcm(a: usize, b: usize) -> usize {
    (a / gcd(a, b)).saturating_mul(b).max(1)
}

/// Solve optimal multi-engine token allocation `(m_0, ..., m_{K-1})` across arbitrary `K >= 1`
/// heterogeneous engines with a strict no-regression fallback to the single fastest engine.
pub fn solve_hetero_m_split(
    engines: &[HeteroEngineSpec],
    m: usize,
    n: usize,
    k: usize,
    contention_eta: &[f64],
    min_speedup_ratio: f64,
) -> HeteroSplitPlan {
    if engines.is_empty() {
        return HeteroSplitPlan {
            counts: Vec::new(),
            should_split: false,
            predicted_makespan_us: 0.0,
            fastest_single_us: 0.0,
            predicted_speedup: 1.0,
            predicted_energy_mj: 0.0,
            predicted_avg_watts: 0.0,
            baseline_energy_mj: 0.0,
            predicted_edp_ratio: 1.0,
            pareto_optimal: true,
        };
    }
    if m == 0 {
        return HeteroSplitPlan {
            counts: vec![0; engines.len()],
            should_split: false,
            predicted_makespan_us: 0.0,
            fastest_single_us: 0.0,
            predicted_speedup: 1.0,
            predicted_energy_mj: 0.0,
            predicted_avg_watts: 0.0,
            baseline_energy_mj: 0.0,
            predicted_edp_ratio: 1.0,
            pareto_optimal: true,
        };
    }

    // Best single-engine baseline. Prefer engines whose `max_chunk_m` can hold all `m`.
    let mut best_single_idx = 0usize;
    let mut fastest_single_us = f64::INFINITY;
    let mut best_single_fits = false;
    for (i, e) in engines.iter().enumerate() {
        let fits = engine_cap(e, m) >= m;
        let t = engine_time_us(e, m, n, k, engine_eta(contention_eta, i));
        let better = match (fits, best_single_fits) {
            (true, false) => true,
            (false, true) => false,
            _ => t + 1e-12 < fastest_single_us,
        };
        if better {
            best_single_idx = i;
            fastest_single_us = t;
            best_single_fits = fits;
        }
    }

    if engines.len() == 1 {
        let mut counts = vec![0usize; 1];
        counts[0] = m;
        let e_mj = (engines[0].active_power_watts.max(0.0) * fastest_single_us) * 1.0e-3;
        return HeteroSplitPlan {
            counts,
            should_split: false,
            predicted_makespan_us: fastest_single_us,
            fastest_single_us,
            predicted_speedup: 1.0,
            predicted_energy_mj: e_mj,
            predicted_avg_watts: engines[0].active_power_watts.max(0.0),
            baseline_energy_mj: e_mj,
            predicted_edp_ratio: 1.0,
            pareto_optimal: true,
        };
    }

    let mut best_counts = vec![0usize; engines.len()];
    best_counts[best_single_idx] = m;
    let mut best_makespan = fastest_single_us;
    let mut best_active = 1usize;

    // Evaluate all subsets when K <= 6 for exact global active-set selection;
    // for larger K, use the full set plus greedy worst-engine elimination.
    let mut consider = |counts: Vec<usize>, makespan: f64| {
        let active = counts.iter().filter(|&&c| c > 0).count();
        let strictly_better = makespan + 1e-9 < best_makespan;
        let tie_fewer = (makespan - best_makespan).abs() <= 1e-9 && active < best_active;
        if strictly_better || tie_fewer || !best_single_fits {
            best_counts = counts;
            best_makespan = makespan;
            best_active = active;
            best_single_fits = true;
        }
    };

    let n_eng = engines.len();
    if n_eng <= 6 {
        let total_masks = 1usize << n_eng;
        let mut subset = Vec::with_capacity(n_eng);
        for mask in 1..total_masks {
            subset.clear();
            for i in 0..n_eng {
                if (mask & (1 << i)) != 0 {
                    subset.push(i);
                }
            }
            if subset.len() < 2 {
                continue;
            }
            if let Some((counts, ms)) = snap_and_refine(engines, &subset, m, n, k, contention_eta) {
                consider(counts, ms);
            }
        }
    } else {
        let mut subset: Vec<usize> = (0..n_eng).collect();
        while subset.len() >= 2 {
            if let Some((counts, ms)) = snap_and_refine(engines, &subset, m, n, k, contention_eta) {
                consider(counts, ms);
            }
            // Drop the engine with the highest dispatch+handoff penalty ratio.
            let drop_pos = subset
                .iter()
                .enumerate()
                .max_by(|&(_, &a), &(_, &b)| {
                    let ta = engine_time_us(&engines[a], m, n, k, engine_eta(contention_eta, a));
                    let tb = engine_time_us(&engines[b], m, n, k, engine_eta(contention_eta, b));
                    ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(p, _)| p);
            if let Some(pos) = drop_pos {
                subset.remove(pos);
            } else {
                break;
            }
        }
    }

    let threshold = if min_speedup_ratio.is_finite() && min_speedup_ratio > 0.0 {
        min_speedup_ratio
    } else {
        1.0
    };
    let predicted_speedup = if best_makespan > 0.0 {
        fastest_single_us / best_makespan
    } else {
        1.0
    };
    let active_count = best_counts.iter().filter(|&&c| c > 0).count();
    let single_actually_fits = engine_cap(&engines[best_single_idx], m) >= m;

    if active_count <= 1 || (single_actually_fits && predicted_speedup + 1e-12 < threshold) {
        let mut counts = vec![0usize; n_eng];
        counts[best_single_idx] = m;
        let e_mj =
            (engines[best_single_idx].active_power_watts.max(0.0) * fastest_single_us) * 1.0e-3;
        return HeteroSplitPlan {
            counts,
            should_split: false,
            predicted_makespan_us: fastest_single_us,
            fastest_single_us,
            predicted_speedup: 1.0,
            predicted_energy_mj: e_mj,
            predicted_avg_watts: engines[best_single_idx].active_power_watts.max(0.0),
            baseline_energy_mj: e_mj,
            predicted_edp_ratio: 1.0,
            pareto_optimal: true,
        };
    }

    let (e_mj, avg_w) =
        estimate_plan_energy(engines, &best_counts, n, k, contention_eta, best_makespan);
    let base_e =
        (engines[best_single_idx].active_power_watts.max(0.0) * fastest_single_us) * 1.0e-3;
    let edp_ratio = if base_e > 0.0 && fastest_single_us > 0.0 {
        (best_makespan * e_mj) / (fastest_single_us * base_e)
    } else {
        1.0
    };
    HeteroSplitPlan {
        counts: best_counts,
        should_split: true,
        predicted_makespan_us: best_makespan,
        fastest_single_us,
        predicted_speedup,
        predicted_energy_mj: e_mj,
        predicted_avg_watts: avg_w,
        baseline_energy_mj: base_e,
        predicted_edp_ratio: edp_ratio,
        pareto_optimal: true,
    }
}

fn estimate_plan_energy(
    engines: &[HeteroEngineSpec],
    counts: &[usize],
    n: usize,
    k: usize,
    contention_eta: &[f64],
    makespan_us: f64,
) -> (f64, f64) {
    let mut energy_mj = 0.0f64;
    for (i, &c) in counts.iter().enumerate() {
        let active_w = engines[i].active_power_watts.max(0.0);
        let idle_w = engines[i].idle_power_watts.max(0.0);
        if c > 0 {
            let t_i = engine_time_us(&engines[i], c, n, k, engine_eta(contention_eta, i))
                .min(makespan_us);
            let idle_t = (makespan_us - t_i).max(0.0);
            energy_mj += (active_w * t_i + idle_w * idle_t) * 1.0e-3;
        } else {
            energy_mj += (idle_w * makespan_us) * 1.0e-3;
        }
    }
    let avg_watts = if makespan_us > 0.0 {
        energy_mj / (makespan_us * 1.0e-3)
    } else {
        0.0
    };
    (energy_mj, avg_watts)
}

/// Apply shared SoC `PackageTdp` (STAPM/PPT) DVFS derating to engines in `subset` when combined
/// active power exceeds `package_tdp_watts`.
fn apply_package_tdp_derating(
    engines: &[HeteroEngineSpec],
    subset: &[usize],
    base_eta: &[f64],
    package_tdp_watts: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let mut eff_eta: Vec<f64> = (0..engines.len())
        .map(|i| engine_eta(base_eta, i))
        .collect();
    let mut eff_power: Vec<f64> = engines
        .iter()
        .map(|e| e.active_power_watts.max(0.0))
        .collect();

    let Some(tdp) = package_tdp_watts.filter(|t| t.is_finite() && *t > 0.0) else {
        return (eff_eta, eff_power);
    };

    // Group active engines sharing a `package_tdp_group`.
    let mut seen_groups: Vec<ContentionGroupId> = Vec::new();
    for &i in subset {
        if let Some(g) = engines[i].package_tdp_group
            && !seen_groups.contains(&g)
        {
            seen_groups.push(g);
        }
    }
    for g in seen_groups {
        let mut p_sum = 0.0f64;
        for (i, e) in engines.iter().enumerate() {
            if e.package_tdp_group == Some(g) {
                if subset.contains(&i) {
                    p_sum += e.active_power_watts.max(0.0);
                } else {
                    p_sum += e.idle_power_watts.max(0.0);
                }
            }
        }
        if p_sum > tdp {
            // DVFS cube-root/0.65 power-frequency scaling under shared package TDP clamp.
            let ratio = (tdp / p_sum).clamp(0.1, 1.0);
            let eta_tdp = ratio.powf(0.65).clamp(0.35, 1.0);
            for &i in subset {
                if engines[i].package_tdp_group == Some(g) {
                    eff_eta[i] = (eff_eta[i] * eta_tdp).clamp(1e-6, 1.0);
                    eff_power[i] *= ratio;
                }
            }
        }
    }
    (eff_eta, eff_power)
}

#[derive(Clone)]
struct ParetoCandidate {
    counts: Vec<usize>,
    active_count: usize,
    makespan_us: f64,
    energy_mj: f64,
    avg_watts: f64,
    peak_power_watts: f64,
    is_pareto: bool,
}

/// Power-performance Pareto multi-engine token-split solver with shared `PackageTdp` (STAPM/PPT)
/// DVFS coupling and explicit power-profile selection (`MaxPerf`, `Balanced`, `MaxEfficiency`, `Eco`).
pub fn solve_hetero_m_split_pareto(
    engines: &[HeteroEngineSpec],
    m: usize,
    n: usize,
    k: usize,
    contention_eta: &[f64],
    min_speedup_ratio: f64,
    objective: PowerParetoObjective,
) -> HeteroSplitPlan {
    if engines.is_empty() || m == 0 {
        return solve_hetero_m_split(engines, m, n, k, contention_eta, min_speedup_ratio);
    }

    let n_eng = engines.len();
    let mut candidates: Vec<ParetoCandidate> = Vec::new();
    let mut push_candidate = |subset: &[usize], counts: Vec<usize>| {
        let (eff_eta, eff_power) = apply_package_tdp_derating(
            engines,
            subset,
            contention_eta,
            objective.package_tdp_watts,
        );
        let makespan_us = plan_makespan_us(engines, &counts, n, k, &eff_eta);
        let mut energy_mj = 0.0f64;
        let mut peak_w = 0.0f64;
        for (i, &c) in counts.iter().enumerate() {
            let idle_w = engines[i].idle_power_watts.max(0.0);
            if c > 0 {
                let t_i = engine_time_us(&engines[i], c, n, k, eff_eta[i]).min(makespan_us);
                let idle_t = (makespan_us - t_i).max(0.0);
                energy_mj += (eff_power[i] * t_i + idle_w * idle_t) * 1.0e-3;
                peak_w += eff_power[i];
            } else {
                energy_mj += (idle_w * makespan_us) * 1.0e-3;
                peak_w += idle_w;
            }
        }
        if let Some(tdp) = objective.package_tdp_watts.filter(|t| *t > 0.0) {
            peak_w = peak_w.min(tdp);
        }
        let avg_watts = if makespan_us > 0.0 {
            energy_mj / (makespan_us * 1.0e-3)
        } else {
            peak_w
        };
        let active_count = counts.iter().filter(|&&c| c > 0).count();
        candidates.push(ParetoCandidate {
            counts,
            active_count,
            makespan_us,
            energy_mj,
            avg_watts,
            peak_power_watts: peak_w,
            is_pareto: true,
        });
    };

    // Single-engine baselines (every engine that can fit `m` alone).
    let mut best_single_idx = 0usize;
    let mut fastest_single_us = f64::INFINITY;
    let mut best_single_fits = false;
    for (i, e) in engines.iter().enumerate() {
        let fits = engine_cap(e, m) >= m;
        let t = engine_time_us(e, m, n, k, engine_eta(contention_eta, i));
        let better = match (fits, best_single_fits) {
            (true, false) => true,
            (false, true) => false,
            _ => t + 1e-12 < fastest_single_us,
        };
        if better {
            best_single_idx = i;
            fastest_single_us = t;
            best_single_fits = fits;
        }
        if fits {
            let mut c = vec![0usize; n_eng];
            c[i] = m;
            push_candidate(&[i], c);
        }
    }

    // Multi-engine subsets using TDP-derated water-filling.
    if n_eng >= 2 {
        let eval_subset = |subset: &[usize]| -> Option<Vec<usize>> {
            let (eff_eta, _) = apply_package_tdp_derating(
                engines,
                subset,
                contention_eta,
                objective.package_tdp_watts,
            );
            snap_and_refine(engines, subset, m, n, k, &eff_eta).map(|(c, _)| c)
        };
        if n_eng <= 6 {
            let total_masks = 1usize << n_eng;
            let mut subset = Vec::with_capacity(n_eng);
            for mask in 1..total_masks {
                subset.clear();
                for i in 0..n_eng {
                    if (mask & (1 << i)) != 0 {
                        subset.push(i);
                    }
                }
                if subset.len() < 2 {
                    continue;
                }
                if let Some(counts) = eval_subset(&subset) {
                    push_candidate(&subset, counts);
                }
            }
        } else {
            let mut subset: Vec<usize> = (0..n_eng).collect();
            while subset.len() >= 2 {
                if let Some(counts) = eval_subset(&subset) {
                    push_candidate(&subset, counts);
                }
                let drop_pos = subset
                    .iter()
                    .enumerate()
                    .max_by(|&(_, &a), &(_, &b)| {
                        let ta =
                            engine_time_us(&engines[a], m, n, k, engine_eta(contention_eta, a));
                        let tb =
                            engine_time_us(&engines[b], m, n, k, engine_eta(contention_eta, b));
                        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .map(|(p, _)| p);
                if let Some(pos) = drop_pos {
                    subset.remove(pos);
                } else {
                    break;
                }
            }
        }
    }

    if candidates.is_empty() {
        return solve_hetero_m_split(engines, m, n, k, contention_eta, min_speedup_ratio);
    }

    let baseline_energy_mj = candidates
        .iter()
        .find(|c| c.active_count == 1 && c.counts[best_single_idx] == m)
        .map_or(
            (engines[best_single_idx].active_power_watts.max(0.0) * fastest_single_us) * 1.0e-3,
            |c| c.energy_mj,
        );

    // Filter by explicit power budget if any candidate satisfies it.
    let pool: Vec<usize> = if let Some(cap_w) = objective
        .power_budget_watts
        .filter(|w| w.is_finite() && *w > 0.0)
    {
        let within: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| c.peak_power_watts <= cap_w + 1e-6 || c.avg_watts <= cap_w + 1e-6)
            .map(|(i, _)| i)
            .collect();
        if within.is_empty() {
            // None fits under cap: pick lowest-power candidate.
            let min_p_idx = candidates
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    a.avg_watts
                        .partial_cmp(&b.avg_watts)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            a.makespan_us
                                .partial_cmp(&b.makespan_us)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
                .map(|(i, _)| i)
                .unwrap_or(0);
            vec![min_p_idx]
        } else {
            within
        }
    } else {
        (0..candidates.len()).collect()
    };

    // Identify non-dominated Pareto front over (makespan_us, energy_mj).
    for &i in &pool {
        let mut dominated = false;
        for &j in &pool {
            if i == j {
                continue;
            }
            let a = &candidates[j];
            let b = &candidates[i];
            let no_worse =
                a.makespan_us <= b.makespan_us + 1e-9 && a.energy_mj <= b.energy_mj + 1e-9;
            let strictly_better =
                a.makespan_us + 1e-9 < b.makespan_us || a.energy_mj + 1e-9 < b.energy_mj;
            if no_worse && strictly_better {
                dominated = true;
                break;
            }
        }
        candidates[i].is_pareto = !dominated;
    }

    let pareto: Vec<usize> = pool
        .iter()
        .copied()
        .filter(|&i| candidates[i].is_pareto)
        .collect();
    let fastest_in_pool = pool
        .iter()
        .map(|&i| candidates[i].makespan_us)
        .fold(f64::INFINITY, f64::min);

    let threshold = if min_speedup_ratio.is_finite() && min_speedup_ratio > 0.0 {
        min_speedup_ratio
    } else {
        1.0
    };

    let chosen_idx = match objective.profile {
        NpuPowerProfile::MaxPerf => {
            let best = *pareto
                .iter()
                .min_by(|&&a, &&b| {
                    candidates[a]
                        .makespan_us
                        .partial_cmp(&candidates[b].makespan_us)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| candidates[a].active_count.cmp(&candidates[b].active_count))
                })
                .unwrap_or(&pool[0]);
            let c = &candidates[best];
            if c.active_count > 1
                && best_single_fits
                && (fastest_single_us / c.makespan_us.max(1e-9)) + 1e-12 < threshold
            {
                pool.iter()
                    .copied()
                    .find(|&i| {
                        candidates[i].active_count == 1
                            && candidates[i].counts[best_single_idx] == m
                    })
                    .unwrap_or(best)
            } else {
                best
            }
        }
        NpuPowerProfile::Balanced => {
            // Minimize Energy-Delay Product (`makespan_us * energy_mj`) with optional alpha weight.
            let alpha = objective.alpha_energy.clamp(0.0, 10.0);
            let score = |c: &ParetoCandidate| -> f64 {
                if c.energy_mj > 0.0 && baseline_energy_mj > 0.0 {
                    let norm_t = c.makespan_us / fastest_single_us.max(1e-9);
                    let norm_e = c.energy_mj / baseline_energy_mj.max(1e-9);
                    norm_t * norm_e.powf(1.0 + alpha * 0.25)
                } else {
                    c.makespan_us
                }
            };
            let best = *pareto
                .iter()
                .min_by(|&&a, &&b| {
                    score(&candidates[a])
                        .partial_cmp(&score(&candidates[b]))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| candidates[a].active_count.cmp(&candidates[b].active_count))
                })
                .unwrap_or(&pool[0]);
            let c = &candidates[best];
            let base_idx = pool.iter().copied().find(|&i| {
                candidates[i].active_count == 1 && candidates[i].counts[best_single_idx] == m
            });
            if let Some(bi) = base_idx
                && c.active_count > 1
                && best_single_fits
                && score(&candidates[bi]) <= score(c) * 1.03
            {
                bi
            } else {
                best
            }
        }
        NpuPowerProfile::MaxEfficiency => {
            // Minimum energy among Pareto points within 1.35x of fastest makespan.
            let lat_cap = fastest_in_pool * 1.35;
            let eff_set: Vec<usize> = pareto
                .iter()
                .copied()
                .filter(|&i| candidates[i].makespan_us <= lat_cap + 1e-9)
                .collect();
            let search = if eff_set.is_empty() {
                &pareto
            } else {
                &eff_set
            };
            *search
                .iter()
                .min_by(|&&a, &&b| {
                    candidates[a]
                        .energy_mj
                        .partial_cmp(&candidates[b].energy_mj)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            candidates[a]
                                .makespan_us
                                .partial_cmp(&candidates[b].makespan_us)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
                .unwrap_or(&pool[0])
        }
        NpuPowerProfile::Eco => {
            // Strictly minimize average watts (ties broken by energy then makespan).
            *pareto
                .iter()
                .min_by(|&&a, &&b| {
                    candidates[a]
                        .avg_watts
                        .partial_cmp(&candidates[b].avg_watts)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| {
                            candidates[a]
                                .energy_mj
                                .partial_cmp(&candidates[b].energy_mj)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                        .then_with(|| {
                            candidates[a]
                                .makespan_us
                                .partial_cmp(&candidates[b].makespan_us)
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                })
                .unwrap_or(&pool[0])
        }
    };

    let chosen = &candidates[chosen_idx];
    let predicted_speedup = if chosen.makespan_us > 0.0 {
        fastest_single_us / chosen.makespan_us
    } else {
        1.0
    };
    let edp_ratio = if baseline_energy_mj > 0.0 && fastest_single_us > 0.0 {
        (chosen.makespan_us * chosen.energy_mj) / (fastest_single_us * baseline_energy_mj)
    } else {
        1.0
    };
    HeteroSplitPlan {
        counts: chosen.counts.clone(),
        should_split: chosen.active_count > 1,
        predicted_makespan_us: chosen.makespan_us,
        fastest_single_us,
        predicted_speedup,
        predicted_energy_mj: chosen.energy_mj,
        predicted_avg_watts: chosen.avg_watts,
        baseline_energy_mj,
        predicted_edp_ratio: edp_ratio,
        pareto_optimal: chosen.is_pareto,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(
        id: u32,
        name: &str,
        kind: ComputeKind,
        eff_tflops: f64,
        eff_bw_gbps: f64,
        dispatch_us: f64,
        handoff_us_per_mb: f64,
        min_chunk_m: usize,
        align_m: usize,
    ) -> HeteroEngineSpec {
        HeteroEngineSpec {
            node_id: ComputeNodeId(id),
            name: name.to_owned(),
            kind,
            eff_tflops,
            eff_bw_bytes_per_sec: eff_bw_gbps * 1.0e9,
            dispatch_overhead_us: dispatch_us,
            handoff_us_per_mb,
            min_chunk_m,
            align_m,
            max_chunk_m: 0,
            contention_group: None,
            active_power_watts: 0.0,
            idle_power_watts: 0.0,
            package_tdp_group: None,
        }
    }

    #[test]
    fn pareto_solver_handles_tdp_coupling_eco_and_power_budget() {
        let tdp_grp = ContentionGroupId(7);
        let mut gpu = spec(
            0,
            "m4_metal",
            ComputeKind::IntegratedGpu,
            2.2,
            120.0,
            20.0,
            0.0,
            1,
            1,
        );
        gpu.active_power_watts = 22.0;
        gpu.idle_power_watts = 1.0;
        gpu.package_tdp_group = Some(tdp_grp);
        let mut npu = spec(
            1,
            "m4_ane",
            ComputeKind::Npu,
            3.7,
            120.0,
            300.0,
            10.0,
            16,
            16,
        );
        npu.active_power_watts = 4.5;
        npu.idle_power_watts = 0.5;
        npu.package_tdp_group = Some(tdp_grp);
        let engines = vec![gpu, npu];

        // Eco selects NPU-only because 4.5W << 22W.
        let eco = solve_hetero_m_split_pareto(
            &engines,
            256,
            4096,
            4096,
            &[1.0, 1.0],
            1.04,
            PowerParetoObjective {
                profile: NpuPowerProfile::Eco,
                power_budget_watts: None,
                package_tdp_watts: Some(28.0),
                alpha_energy: 0.0,
            },
        );
        assert_eq!(eco.counts, vec![0, 256]);
        assert!(!eco.should_split);
        assert!(eco.pareto_optimal);
        assert!(eco.predicted_avg_watts < 10.0);

        // MaxPerf splits across GPU+NPU for highest throughput.
        let perf = solve_hetero_m_split_pareto(
            &engines,
            256,
            4096,
            4096,
            &[1.0, 1.0],
            1.04,
            PowerParetoObjective {
                profile: NpuPowerProfile::MaxPerf,
                power_budget_watts: None,
                package_tdp_watts: Some(28.0),
                alpha_energy: 0.0,
            },
        );
        assert!(perf.should_split);
        assert!(perf.predicted_makespan_us < eco.predicted_makespan_us);

        // Explicit 10W power budget forces NPU-only even under MaxPerf.
        let capped = solve_hetero_m_split_pareto(
            &engines,
            256,
            4096,
            4096,
            &[1.0, 1.0],
            1.04,
            PowerParetoObjective {
                profile: NpuPowerProfile::MaxPerf,
                power_budget_watts: Some(10.0),
                package_tdp_watts: Some(28.0),
                alpha_energy: 0.0,
            },
        );
        assert_eq!(capped.counts, vec![0, 256]);
        assert!(capped.predicted_avg_watts <= 10.0);
    }

    #[test]
    fn strix_halo_gpu_plus_xdna2_achieves_balanced_split() {
        let engines = vec![
            spec(
                0,
                "radeon_8060s",
                ComputeKind::IntegratedGpu,
                16.6,
                215.0,
                30.0,
                0.0,
                1,
                1,
            ),
            spec(
                1,
                "xdna2_npu",
                ComputeKind::Npu,
                15.0,
                215.0,
                80.0,
                2.0,
                16,
                16,
            ),
        ];
        let plan = solve_hetero_m_split(&engines, 512, 4096, 4096, &[1.0, 1.0], 1.04);
        assert!(plan.should_split);
        assert_eq!(plan.counts.iter().sum::<usize>(), 512);
        assert!(plan.counts[0] > 0 && plan.counts[1] > 0);
        assert_eq!(plan.counts[1] % 16, 0);
        assert!(
            plan.predicted_speedup > 1.5,
            "expected > 1.5x speedup, got {}",
            plan.predicted_speedup
        );
    }

    #[test]
    fn apple_m4_splits_at_m256_and_collapses_at_m32() {
        let engines = vec![
            spec(
                0,
                "m4_metal",
                ComputeKind::IntegratedGpu,
                2.2,
                120.0,
                20.0,
                0.0,
                1,
                1,
            ),
            spec(
                1,
                "m4_ane",
                ComputeKind::Npu,
                3.7,
                120.0,
                500.0,
                30.0,
                16,
                16,
            ),
        ];

        let large = solve_hetero_m_split(&engines, 256, 4096, 4096, &[1.0, 1.0], 1.04);
        assert!(large.should_split);
        assert_eq!(large.counts.iter().sum::<usize>(), 256);
        assert!(large.counts[0] > 0 && large.counts[1] > 0);
        assert!(large.predicted_speedup > 1.5);

        let small = solve_hetero_m_split(&engines, 32, 4096, 4096, &[1.0, 1.0], 1.04);
        assert!(!small.should_split);
        assert_eq!(small.counts, vec![32, 0]);
        assert!((small.predicted_speedup - 1.0).abs() < 1e-12);
    }

    #[test]
    fn synthetic_future_three_engine_host_splits_three_way() {
        let engines = vec![
            spec(
                0,
                "future_gpu",
                ComputeKind::DiscreteGpu,
                20.0,
                500.0,
                25.0,
                0.0,
                1,
                1,
            ),
            spec(
                1,
                "custom_xpu",
                ComputeKind::CustomAccelerator,
                18.0,
                500.0,
                40.0,
                2.0,
                16,
                16,
            ),
            spec(
                2,
                "amx_sme_cpu",
                ComputeKind::Cpu,
                12.0,
                400.0,
                15.0,
                1.0,
                8,
                8,
            ),
        ];
        let plan = solve_hetero_m_split(&engines, 512, 4096, 4096, &[1.0, 1.0, 1.0], 1.04);
        assert!(plan.should_split);
        assert_eq!(plan.counts.iter().sum::<usize>(), 512);
        assert!(
            plan.counts.iter().all(|&c| c > 0),
            "expected 3-way split, got {:?}",
            plan.counts
        );
        assert_eq!(plan.counts[1] % 16, 0);
        assert_eq!(plan.counts[2] % 8, 0);
        assert!(plan.predicted_speedup > 2.0);
    }

    #[test]
    fn high_contention_collapses_safely_to_single_best_engine() {
        let engines = vec![
            spec(
                0,
                "radeon_8060s",
                ComputeKind::IntegratedGpu,
                16.6,
                215.0,
                30.0,
                0.0,
                1,
                1,
            ),
            spec(
                1,
                "xdna2_npu",
                ComputeKind::Npu,
                15.0,
                215.0,
                80.0,
                5.0,
                16,
                16,
            ),
        ];
        let plan = solve_hetero_m_split(&engines, 128, 4096, 4096, &[1.0, 0.35], 1.04);
        assert!(!plan.should_split, "expected collapse, got {:?}", plan);
        assert_eq!(plan.counts, vec![128, 0]);
        assert!((plan.predicted_speedup - 1.0).abs() < 1e-12);
    }

    #[test]
    fn odd_m_sizes_preserve_exact_sum_and_accelerator_alignment() {
        let engines = vec![
            spec(
                0,
                "gpu",
                ComputeKind::IntegratedGpu,
                16.6,
                215.0,
                20.0,
                0.0,
                1,
                1,
            ),
            spec(1, "npu", ComputeKind::Npu, 15.0, 215.0, 40.0, 1.0, 16, 16),
        ];
        for m in [1usize, 17, 55, 140, 256, 513] {
            let plan = solve_hetero_m_split(&engines, m, 4096, 4096, &[1.0, 1.0], 1.04);
            assert_eq!(plan.counts.len(), engines.len());
            assert_eq!(
                plan.counts.iter().sum::<usize>(),
                m,
                "sum mismatch for m={m}"
            );
            assert_eq!(plan.counts[1] % 16, 0, "npu alignment violated for m={m}");
            if plan.counts[1] > 0 {
                assert!(plan.counts[1] >= 16, "min_chunk_m violated for m={m}");
            }
            if !plan.should_split {
                assert!((plan.predicted_speedup - 1.0).abs() < 1e-12);
            } else {
                assert!(plan.predicted_speedup + 1e-12 >= 1.04);
            }
        }
    }
}
