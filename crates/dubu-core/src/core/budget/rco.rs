//! Riemannian Constrained Optimization (RCO) solver for exact-budget mixed-precision allocation.
//!
//! Models discrete format choices across coupled tensor groups on the smooth expected-budget
//! manifold `M_B = { alpha : sum_i sum_k p_{i,k}(alpha_i) * c_{i,k} = B }` using softmax
//! relaxation, tangent projection, Adam updates, monotonic binary-search retraction, and
//! momentum transport, followed by budget-feasible discretization and exchange polishing.

/// Algorithm selector for budget-constrained mixed-precision weight allocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum BudgetAllocationSolver {
    /// Greedy marginal distortion-per-byte knapsack.
    Greedy,
    /// Riemannian Constrained Optimization on the exact expected-budget manifold (picks better of RCO vs Greedy).
    #[default]
    Rco,
}

/// One coupled decision group (a single tensor, or a tied MoE `gate_exps`/`up_exps` pair).
#[derive(Debug, Clone)]
pub struct RcoGroup {
    /// Byte cost for each candidate option `k` (arbitrary order; sorted internally by cost descending is fine).
    pub costs: Vec<u64>,
    /// Weighted distortion loss for each candidate option `k`.
    pub losses: Vec<f64>,
}

/// Hyperparameters for [`solve_rco_allocation`].
#[derive(Debug, Clone, Copy)]
pub struct RcoConfig {
    pub steps: usize,
    pub tau_start: f64,
    pub tau_end: f64,
    pub lr: f64,
}

impl Default for RcoConfig {
    fn default() -> Self {
        Self {
            steps: 120,
            tau_start: 1.0,
            tau_end: 0.15,
            lr: 0.15,
        }
    }
}

/// Output of [`solve_rco_allocation`].
#[derive(Debug, Clone)]
pub struct RcoSolveResult {
    /// Selected option index inside each input [`RcoGroup`].
    pub choices: Vec<usize>,
    pub total_cost: u64,
    pub total_loss: f64,
    /// Final continuous manifold residual `|expected_cost - target_budget| / max(target_budget, 1)`.
    pub manifold_residual: f64,
    pub fits: bool,
}

#[inline]
fn softmax_group(logits: &[f64], inv_tau: f64, out: &mut [f64]) {
    let mut max_z = f64::NEG_INFINITY;
    for &a in logits {
        let z = a * inv_tau;
        if z > max_z {
            max_z = z;
        }
    }
    let mut sum_e = 0.0f64;
    for (dst, &a) in out.iter_mut().zip(logits.iter()) {
        let ev = (a * inv_tau - max_z).exp();
        *dst = ev;
        sum_e += ev;
    }
    let inv_sum = 1.0 / sum_e.max(1e-30);
    for p in out.iter_mut() {
        *p *= inv_sum;
    }
}

fn eval_expected_cost(
    alpha: &[Vec<f64>],
    norm_costs: &[Vec<f64>],
    inv_tau: f64,
    probs: &mut [Vec<f64>],
) -> f64 {
    let mut total = 0.0f64;
    for (i, a) in alpha.iter().enumerate() {
        softmax_group(a, inv_tau, &mut probs[i]);
        for (p, &c) in probs[i].iter().zip(norm_costs[i].iter()) {
            total += p * c;
        }
    }
    total
}

fn eval_shifted_cost(
    alpha: &[Vec<f64>],
    norm_costs: &[Vec<f64>],
    lambda: f64,
    inv_tau: f64,
) -> f64 {
    let mut total = 0.0f64;
    for (a, costs) in alpha.iter().zip(norm_costs.iter()) {
        let mut max_z = f64::NEG_INFINITY;
        for (&ai, &ci) in a.iter().zip(costs.iter()) {
            let z = (ai - lambda * ci) * inv_tau;
            if z > max_z {
                max_z = z;
            }
        }
        let mut sum_e = 0.0f64;
        let mut exp_c = 0.0f64;
        for (&ai, &ci) in a.iter().zip(costs.iter()) {
            let ev = ((ai - lambda * ci) * inv_tau - max_z).exp();
            sum_e += ev;
            exp_c += ev * ci;
        }
        total += exp_c / sum_e.max(1e-30);
    }
    total
}

/// Retract `alpha` onto `E[cost] = target_norm` via monotonic shift `alpha_{i,k} -= lambda * c_{i,k}`.
fn retract_to_budget(
    alpha: &mut [Vec<f64>],
    norm_costs: &[Vec<f64>],
    target_norm: f64,
    inv_tau: f64,
) {
    let mut lo = -1.0f64;
    let mut hi = 1.0f64;
    while eval_shifted_cost(alpha, norm_costs, lo, inv_tau) < target_norm && lo > -1e9 {
        lo *= 2.0;
    }
    while eval_shifted_cost(alpha, norm_costs, hi, inv_tau) > target_norm && hi < 1e9 {
        hi *= 2.0;
    }
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        if eval_shifted_cost(alpha, norm_costs, mid, inv_tau) > target_norm {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lambda = 0.5 * (lo + hi);
    for (a, costs) in alpha.iter_mut().zip(norm_costs.iter()) {
        for (ai, &ci) in a.iter_mut().zip(costs.iter()) {
            *ai -= lambda * ci;
        }
    }
}

fn compute_normal(
    probs: &[Vec<f64>],
    norm_costs: &[Vec<f64>],
    inv_tau: f64,
    normal: &mut [Vec<f64>],
) -> f64 {
    let mut norm_sq = 0.0f64;
    for i in 0..probs.len() {
        let mut c_bar = 0.0f64;
        for (&p, &c) in probs[i].iter().zip(norm_costs[i].iter()) {
            c_bar += p * c;
        }
        for (dst, (&p, &c)) in normal[i]
            .iter_mut()
            .zip(probs[i].iter().zip(norm_costs[i].iter()))
        {
            let ni = inv_tau * p * (c - c_bar);
            *dst = ni;
            norm_sq += ni * ni;
        }
    }
    norm_sq
}

fn project_tangent(vec: &mut [Vec<f64>], normal: &[Vec<f64>], norm_sq: f64) {
    if norm_sq <= 1e-24 {
        return;
    }
    let mut dot = 0.0f64;
    for (vr, nr) in vec.iter().zip(normal.iter()) {
        for (&v, &n) in vr.iter().zip(nr.iter()) {
            dot += v * n;
        }
    }
    let coeff = dot / (norm_sq + 1e-24);
    for (vr, nr) in vec.iter_mut().zip(normal.iter()) {
        for (v, &n) in vr.iter_mut().zip(nr.iter()) {
            *v -= coeff * n;
        }
    }
}

fn group_total(groups: &[RcoGroup], choices: &[usize]) -> (u64, f64) {
    let mut cost = 0u64;
    let mut loss = 0.0f64;
    for (g, &ch) in groups.iter().zip(choices.iter()) {
        cost = cost.saturating_add(g.costs[ch]);
        loss += g.losses[ch];
    }
    (cost, loss)
}

fn enforce_feasible_and_polish(groups: &[RcoGroup], choices: &mut [usize], budget: u64) {
    let (mut cur_cost, _) = group_total(groups, choices);

    // Step down if discrete argmax exceeded the budget: pick minimum marginal loss / byte saved.
    while cur_cost > budget {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, g) in groups.iter().enumerate() {
            let cur = choices[i];
            let cc = g.costs[cur];
            let cl = g.losses[cur];
            for k in 0..g.costs.len() {
                if g.costs[k] < cc {
                    let saved = (cc - g.costs[k]) as f64;
                    let d_loss = (g.losses[k] - cl).max(0.0);
                    let ratio = d_loss / saved;
                    if best.is_none_or(|b| ratio < b.2) {
                        best = Some((i, k, ratio));
                    }
                }
            }
        }
        let Some((idx, nk, _)) = best else {
            break;
        };
        cur_cost = cur_cost - groups[idx].costs[choices[idx]] + groups[idx].costs[nk];
        choices[idx] = nk;
    }

    if cur_cost > budget {
        return;
    }

    // Greedy upgrade pass to consume remaining headroom: maximum loss reduction per extra byte.
    loop {
        let mut best: Option<(usize, usize, f64)> = None;
        for (i, g) in groups.iter().enumerate() {
            let cur = choices[i];
            let cc = g.costs[cur];
            let cl = g.losses[cur];
            for k in 0..g.costs.len() {
                let nc = g.costs[k];
                if nc > cc && cur_cost - cc + nc <= budget && g.losses[k] < cl {
                    let extra = (nc - cc) as f64;
                    let gain = cl - g.losses[k];
                    let ratio = gain / extra;
                    if best.is_none_or(|b| ratio > b.2) {
                        best = Some((i, k, ratio));
                    }
                }
            }
        }
        let Some((idx, nk, _)) = best else {
            break;
        };
        cur_cost = cur_cost - groups[idx].costs[choices[idx]] + groups[idx].costs[nk];
        choices[idx] = nk;
    }

    // Local 1-for-1 and 2-for-1 exchange polish (bounded iterations).
    let n = groups.len();
    for _pass in 0..64 {
        let mut improved = false;
        let mut best_swap: Option<(usize, usize, usize, usize, f64)> = None;

        // 1-for-1 swap: downgrade i, upgrade j.
        for i in 0..n {
            let ci = choices[i];
            let gi = &groups[i];
            for ki in 0..gi.costs.len() {
                if ki == ci || gi.costs[ki] >= gi.costs[ci] {
                    continue;
                }
                let freed = gi.costs[ci] - gi.costs[ki];
                let d_li = gi.losses[ki] - gi.losses[ci];
                let slack = (budget - cur_cost).saturating_add(freed);

                for (j, gj) in groups.iter().enumerate() {
                    if j == i {
                        continue;
                    }
                    let cj = choices[j];
                    for kj in 0..gj.costs.len() {
                        if kj == cj || gj.costs[kj] <= gj.costs[cj] {
                            continue;
                        }
                        let extra = gj.costs[kj] - gj.costs[cj];
                        if extra > slack {
                            continue;
                        }
                        let net_delta = d_li + (gj.losses[kj] - gj.losses[cj]);
                        if net_delta < -1e-12 && best_swap.is_none_or(|b| net_delta < b.4) {
                            best_swap = Some((i, ki, j, kj, net_delta));
                        }
                    }
                }
            }
        }
        if let Some((i, ki, j, kj, _)) = best_swap {
            cur_cost = cur_cost - groups[i].costs[choices[i]] + groups[i].costs[ki];
            choices[i] = ki;
            cur_cost = cur_cost - groups[j].costs[choices[j]] + groups[j].costs[kj];
            choices[j] = kj;
            improved = true;
        } else if n <= 128 {
            // Bounded 2-for-1 swap: downgrade two distinct groups to upgrade one larger group.
            let mut best_21: Option<(usize, usize, usize, usize, usize, usize, f64)> = None;
            let mut downgrades: Vec<(usize, usize, u64, f64)> = Vec::new();
            for (i, gi) in groups.iter().enumerate() {
                let ci = choices[i];
                for ki in 0..gi.costs.len() {
                    if gi.costs[ki] < gi.costs[ci] {
                        let freed = gi.costs[ci] - gi.costs[ki];
                        let dl = gi.losses[ki] - gi.losses[ci];
                        downgrades.push((i, ki, freed, dl));
                    }
                }
            }
            downgrades.sort_by(|a, b| (a.3 / a.2 as f64).total_cmp(&(b.3 / b.2 as f64)));
            downgrades.truncate(24);
            for a in 0..downgrades.len() {
                let (i1, k1, f1, dl1) = downgrades[a];
                for &(i2, k2, f2, dl2) in &downgrades[(a + 1)..] {
                    if i2 == i1 {
                        continue;
                    }
                    let slack = (budget - cur_cost).saturating_add(f1).saturating_add(f2);
                    for (j, gj) in groups.iter().enumerate() {
                        if j == i1 || j == i2 {
                            continue;
                        }
                        let cj = choices[j];
                        for kj in 0..gj.costs.len() {
                            if gj.costs[kj] <= gj.costs[cj] {
                                continue;
                            }
                            let extra = gj.costs[kj] - gj.costs[cj];
                            if extra > slack {
                                continue;
                            }
                            let net = dl1 + dl2 + (gj.losses[kj] - gj.losses[cj]);
                            if net < -1e-12 && best_21.is_none_or(|b| net < b.6) {
                                best_21 = Some((i1, k1, i2, k2, j, kj, net));
                            }
                        }
                    }
                }
            }
            if let Some((i1, k1, i2, k2, j, kj, _)) = best_21 {
                cur_cost = cur_cost - groups[i1].costs[choices[i1]] + groups[i1].costs[k1];
                choices[i1] = k1;
                cur_cost = cur_cost - groups[i2].costs[choices[i2]] + groups[i2].costs[k2];
                choices[i2] = k2;
                cur_cost = cur_cost - groups[j].costs[choices[j]] + groups[j].costs[kj];
                choices[j] = kj;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
}

/// Solve exact-budget mixed-precision selection over discrete [`RcoGroup`] options using
/// Riemannian Constrained Optimization (Adam + tangent projection + binary-search retraction +
/// momentum transport) followed by budget-feasible discretization and local exchange polishing.
pub fn solve_rco_allocation(groups: &[RcoGroup], budget: u64, cfg: &RcoConfig) -> RcoSolveResult {
    let n = groups.len();
    if n == 0 {
        return RcoSolveResult {
            choices: Vec::new(),
            total_cost: 0,
            total_loss: 0.0,
            manifold_residual: 0.0,
            fits: true,
        };
    }

    let min_idx: Vec<usize> = groups
        .iter()
        .map(|g| {
            g.costs
                .iter()
                .enumerate()
                .min_by_key(|&(_, c)| *c)
                .map_or(0, |(i, _)| i)
        })
        .collect();
    let max_idx: Vec<usize> = groups
        .iter()
        .map(|g| {
            g.costs
                .iter()
                .enumerate()
                .max_by_key(|&(_, c)| *c)
                .map_or(0, |(i, _)| i)
        })
        .collect();
    let (sum_min, min_loss) = group_total(groups, &min_idx);
    let (sum_max, _max_loss) = group_total(groups, &max_idx);

    if sum_min >= budget {
        return RcoSolveResult {
            choices: min_idx,
            total_cost: sum_min,
            total_loss: min_loss,
            manifold_residual: if budget > 0 {
                (sum_min - budget) as f64 / (budget as f64)
            } else {
                0.0
            },
            fits: sum_min <= budget,
        };
    }
    if sum_max <= budget {
        // Pick lowest-loss option inside each group (typically max cost).
        let best_idx: Vec<usize> = groups
            .iter()
            .map(|g| {
                g.losses
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0, |(i, _)| i)
            })
            .collect();
        let (c, l) = group_total(groups, &best_idx);
        return RcoSolveResult {
            choices: best_idx,
            total_cost: c,
            total_loss: l,
            manifold_residual: 0.0,
            fits: c <= budget,
        };
    }

    let max_cost_scale = groups
        .iter()
        .flat_map(|g| g.costs.iter().copied())
        .max()
        .unwrap_or(1)
        .max(1) as f64;
    let loss_scale = groups
        .iter()
        .map(|g| {
            let lmin = g.losses.iter().copied().fold(f64::INFINITY, f64::min);
            let lmax = g.losses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (lmax - lmin).max(0.0)
        })
        .sum::<f64>()
        .max(1e-12);

    let norm_costs: Vec<Vec<f64>> = groups
        .iter()
        .map(|g| {
            g.costs
                .iter()
                .map(|&c| (c as f64) / max_cost_scale)
                .collect()
        })
        .collect();
    let norm_losses: Vec<Vec<f64>> = groups
        .iter()
        .map(|g| g.losses.iter().map(|&l| l / loss_scale).collect())
        .collect();
    let target_norm = (budget as f64) / max_cost_scale;

    let mut alpha: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();
    let mut probs: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();
    let mut normal: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();
    let mut grad: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();
    let mut m: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();
    let mut v: Vec<Vec<f64>> = groups.iter().map(|g| vec![0.0; g.costs.len()]).collect();

    let steps = cfg.steps.max(1);
    let tau_ratio = (cfg.tau_end / cfg.tau_start.max(1e-9)).max(1e-6);
    let beta1 = 0.9f64;
    let beta2 = 0.999f64;
    let eps = 1e-8f64;

    retract_to_budget(
        &mut alpha,
        &norm_costs,
        target_norm,
        1.0 / cfg.tau_start.max(1e-4),
    );
    let mut last_residual = 0.0f64;

    for t in 0..steps {
        let frac = if steps > 1 {
            (t as f64) / ((steps - 1) as f64)
        } else {
            1.0
        };
        let tau = (cfg.tau_start * tau_ratio.powf(frac)).max(1e-4);
        let inv_tau = 1.0 / tau;

        let _ = eval_expected_cost(&alpha, &norm_costs, inv_tau, &mut probs);
        let norm_sq = compute_normal(&probs, &norm_costs, inv_tau, &mut normal);

        for i in 0..n {
            let mut l_bar = 0.0f64;
            for (&p, &l) in probs[i].iter().zip(norm_losses[i].iter()) {
                l_bar += p * l;
            }
            for (dst, (&p, &l)) in grad[i]
                .iter_mut()
                .zip(probs[i].iter().zip(norm_losses[i].iter()))
            {
                *dst = inv_tau * p * (l - l_bar);
            }
        }
        project_tangent(&mut grad, &normal, norm_sq);

        let t1 = (t + 1) as i32;
        let bc1 = 1.0 - beta1.powi(t1);
        let bc2 = 1.0 - beta2.powi(t1);
        for i in 0..n {
            for k in 0..alpha[i].len() {
                let gik = grad[i][k];
                m[i][k] = beta1 * m[i][k] + (1.0 - beta1) * gik;
                v[i][k] = beta2 * v[i][k] + (1.0 - beta2) * gik * gik;
                let mh = m[i][k] / bc1;
                let vh = v[i][k] / bc2;
                alpha[i][k] -= cfg.lr * mh / (vh.sqrt() + eps);
            }
        }

        retract_to_budget(&mut alpha, &norm_costs, target_norm, inv_tau);
        let exp_cost = eval_expected_cost(&alpha, &norm_costs, inv_tau, &mut probs);
        last_residual = (exp_cost - target_norm).abs() / target_norm.max(1e-12);

        // Momentum transport onto the new tangent space.
        let norm_sq_new = compute_normal(&probs, &norm_costs, inv_tau, &mut normal);
        project_tangent(&mut m, &normal, norm_sq_new);
    }

    let mut choices: Vec<usize> = probs
        .iter()
        .map(|ps| {
            ps.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i)
        })
        .collect();
    enforce_feasible_and_polish(groups, &mut choices, budget);
    let (total_cost, total_loss) = group_total(groups, &choices);
    RcoSolveResult {
        choices,
        total_cost,
        total_loss,
        manifold_residual: last_residual,
        fits: total_cost <= budget,
    }
}
