//! Arbitrary K-engine heterogeneous M-dimension token-split planner.
//!
//! Uses water-filling equilibrium over per-engine roofline + dispatch + handoff models,
//! respects per-engine alignment / min / max chunk constraints, and enforces a strict
//! no-regression fallback to the single fastest engine.

use serde::{Deserialize, Serialize};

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
}

/// Resulting token allocation plan across `engines`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeteroSplitPlan {
    pub counts: Vec<usize>,
    pub should_split: bool,
    pub predicted_makespan_us: f64,
    pub fastest_single_us: f64,
    pub predicted_speedup: f64,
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
            if c % align == 0 && step == align && excess >= align {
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
            if counts[hi_idx] % hi_align != 0 || counts[lo_idx] % lo_align != 0 {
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
        };
    }
    if m == 0 {
        return HeteroSplitPlan {
            counts: vec![0; engines.len()],
            should_split: false,
            predicted_makespan_us: 0.0,
            fastest_single_us: 0.0,
            predicted_speedup: 1.0,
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
        return HeteroSplitPlan {
            counts,
            should_split: false,
            predicted_makespan_us: fastest_single_us,
            fastest_single_us,
            predicted_speedup: 1.0,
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
        return HeteroSplitPlan {
            counts,
            should_split: false,
            predicted_makespan_us: fastest_single_us,
            fastest_single_us,
            predicted_speedup: 1.0,
        };
    }

    HeteroSplitPlan {
        counts: best_counts,
        should_split: true,
        predicted_makespan_us: best_makespan,
        fastest_single_us,
        predicted_speedup,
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
        }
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
