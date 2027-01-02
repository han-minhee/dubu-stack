//! Deterministic CPU reference MoE parity simulator for persistent decode graphs.

use std::collections::{BTreeMap, BTreeSet};

use super::acyclic::{MagosCycleError, check_magos_acyclic};
use super::config::TaskId;
use super::graph::{PersistentTaskGraph, PersistentTaskNode, TaskNodeKind};

/// Deterministic reference MoE model used by the CPU parity simulator.
#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceMoe {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub include_shared_expert: bool,
    router_w: Vec<f32>,
    gate_w: Vec<f32>,
    up_w: Vec<f32>,
    down_w: Vec<f32>,
    shared_gate_w: Vec<f32>,
    shared_up_w: Vec<f32>,
    shared_down_w: Vec<f32>,
}

pub(super) fn pseudo_weight(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let bits = ((*state >> 32) as u32) & 0x00ff_ffff;
    (bits as f32 / 16_777_216.0) - 0.5
}

impl ReferenceMoe {
    /// Construct deterministic small f32 weights for parity testing.
    pub fn deterministic(
        hidden_size: usize,
        intermediate_size: usize,
        n_experts: usize,
        top_k: usize,
        include_shared_expert: bool,
        seed: u64,
    ) -> Self {
        assert!(hidden_size > 0 && intermediate_size > 0 && n_experts > 0);
        assert!(top_k > 0 && top_k <= n_experts);
        let mut state = seed;
        let mut fill = |len: usize| -> Vec<f32> {
            let mut values = Vec::with_capacity(len);
            for _ in 0..len {
                values.push(pseudo_weight(&mut state));
            }
            values
        };
        let router_w = fill(n_experts * hidden_size);
        let gate_w = fill(n_experts * intermediate_size * hidden_size);
        let up_w = fill(n_experts * intermediate_size * hidden_size);
        let down_w = fill(n_experts * hidden_size * intermediate_size);
        let shared_gate_w = fill(intermediate_size * hidden_size);
        let shared_up_w = fill(intermediate_size * hidden_size);
        let shared_down_w = fill(hidden_size * intermediate_size);
        Self {
            hidden_size,
            intermediate_size,
            n_experts,
            top_k,
            include_shared_expert,
            router_w,
            gate_w,
            up_w,
            down_w,
            shared_gate_w,
            shared_up_w,
            shared_down_w,
        }
    }

    fn router_logits(&self, token: &[f32]) -> Vec<f32> {
        let mut logits = Vec::with_capacity(self.n_experts);
        for e in 0..self.n_experts {
            let base = e * self.hidden_size;
            let mut sum = 0.0f32;
            for (c, &x) in token.iter().enumerate() {
                sum += self.router_w[base + c] * x;
            }
            logits.push(sum);
        }
        logits
    }

    /// Deterministic top-k indices and softmax weights for every token.
    /// Returns flat `(batch * top_k)` index and weight vectors.
    pub fn top_k_routes(&self, input: &[f32], batch: usize) -> (Vec<u32>, Vec<f32>) {
        let h = self.hidden_size;
        let k = self.top_k;
        let mut indices = Vec::with_capacity(batch * k);
        let mut weights = Vec::with_capacity(batch * k);
        for t in 0..batch {
            let token = &input[t * h..(t + 1) * h];
            let logits = self.router_logits(token);
            let mut ranked: Vec<usize> = (0..self.n_experts).collect();
            ranked.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            let selected = &ranked[..k];
            let max_logit = logits[selected[0]];
            let mut exps = Vec::with_capacity(k);
            let mut sum = 0.0f32;
            for &e in selected {
                let value = (logits[e] - max_logit).exp();
                exps.push(value);
                sum += value;
            }
            for (slot, &e) in selected.iter().enumerate() {
                indices.push(e as u32);
                weights.push(exps[slot] / sum);
            }
        }
        (indices, weights)
    }

    /// Sorted unique expert ids selected by routing for this input batch.
    pub fn required_experts(&self, input: &[f32], batch: usize) -> Vec<u32> {
        let (indices, _) = self.top_k_routes(input, batch);
        let unique: BTreeSet<u32> = indices.into_iter().collect();
        unique.into_iter().collect()
    }

    fn dot_row(row: &[f32], x: &[f32]) -> f32 {
        let mut sum = 0.0f32;
        for (&w, &v) in row.iter().zip(x.iter()) {
            sum += w * v;
        }
        sum
    }

    /// Gate/up projection plus SiLU-gated activation for one expert.
    pub fn expert_gate_up(&self, expert: usize, token: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let e_base = expert * inter * h;
        let mut hidden = Vec::with_capacity(inter);
        for j in 0..inter {
            let off = e_base + j * h;
            let g = Self::dot_row(&self.gate_w[off..off + h], token);
            let u = Self::dot_row(&self.up_w[off..off + h], token);
            let silu = g / (1.0 + (-g).exp());
            hidden.push(silu * u);
        }
        hidden
    }

    /// Down projection from inter-sized activated hidden state.
    pub fn expert_down(&self, expert: usize, hidden: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let e_base = expert * h * inter;
        let mut out = Vec::with_capacity(h);
        for c in 0..h {
            let off = e_base + c * inter;
            out.push(Self::dot_row(&self.down_w[off..off + inter], hidden));
        }
        out
    }

    fn shared_gate_up(&self, token: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let mut hidden = Vec::with_capacity(inter);
        for j in 0..inter {
            let off = j * h;
            let g = Self::dot_row(&self.shared_gate_w[off..off + h], token);
            let u = Self::dot_row(&self.shared_up_w[off..off + h], token);
            let silu = g / (1.0 + (-g).exp());
            hidden.push(silu * u);
        }
        hidden
    }

    fn shared_down(&self, hidden: &[f32]) -> Vec<f32> {
        let h = self.hidden_size;
        let inter = self.intermediate_size;
        let mut out = Vec::with_capacity(h);
        for c in 0..h {
            let off = c * inter;
            out.push(Self::dot_row(&self.shared_down_w[off..off + inter], hidden));
        }
        out
    }

    /// Direct sequential MoE decode reference evaluation.
    pub fn eval_sequential(&self, input: &[f32], batch: usize) -> Vec<f32> {
        let h = self.hidden_size;
        let k = self.top_k;
        let (indices, weights) = self.top_k_routes(input, batch);
        let mut out = vec![0.0f32; batch * h];
        for t in 0..batch {
            let token = &input[t * h..(t + 1) * h];
            let mut acc = vec![0.0f32; h];
            for slot in 0..k {
                let expert = indices[t * k + slot] as usize;
                let gate_up = self.expert_gate_up(expert, token);
                let down = self.expert_down(expert, &gate_up);
                let weight = weights[t * k + slot];
                for c in 0..h {
                    acc[c] += weight * down[c];
                }
            }
            if self.include_shared_expert {
                let shared_up = self.shared_gate_up(token);
                let shared = self.shared_down(&shared_up);
                for c in 0..h {
                    acc[c] += shared[c];
                }
            }
            out[t * h..(t + 1) * h].copy_from_slice(&acc);
        }
        out
    }
}

/// Simulation errors.
#[derive(Debug, Clone, PartialEq)]
pub enum SimulationError {
    GraphInvalid(MagosCycleError),
    InvalidInput { reason: &'static str },
    MissingRouter,
    MissingGateUp { expert_id: u32 },
    MissingRoutedExpert { token: usize, expert_id: u32 },
    MissingReduceOutput,
    NonFiniteOutput,
    ParityMismatch { max_abs_err: f32 },
}

/// Successful simulation report comparing scheduled and direct outputs.
#[derive(Debug, Clone, PartialEq)]
pub struct SimulationReport {
    pub output: Vec<f32>,
    pub reference_output: Vec<f32>,
    pub max_abs_err: f32,
}

/// Maximum accepted absolute error for CPU simulation parity.
pub const SIM_PARITY_TOLERANCE: f32 = 1.0e-6;

struct SimContext {
    routes_idx: Option<Vec<u32>>,
    routes_w: Option<Vec<f32>>,
    gate_up: BTreeMap<u32, Vec<f32>>,
    expert_out: BTreeMap<u32, Vec<f32>>,
    shared_out: Option<Vec<f32>>,
    output: Option<Vec<f32>>,
}

/// Execute a verified persistent graph in deterministic topological order and
/// compare the result with direct sequential MoE decode evaluation.
pub fn simulate_persistent_decode_graph(
    graph: &PersistentTaskGraph,
    model: &ReferenceMoe,
    input: &[f32],
) -> Result<SimulationReport, SimulationError> {
    let schedule = check_magos_acyclic(graph).map_err(SimulationError::GraphInvalid)?;
    let batch = graph.batch as usize;
    if batch == 0 {
        return Err(SimulationError::InvalidInput {
            reason: "batch must be > 0",
        });
    }
    let h = model.hidden_size;
    if input.len() != batch * h {
        return Err(SimulationError::InvalidInput {
            reason: "input length must equal batch * hidden_size",
        });
    }
    let inter = model.intermediate_size;
    let k = model.top_k;
    let node_map: BTreeMap<TaskId, &PersistentTaskNode> =
        graph.nodes.iter().map(|node| (node.id, node)).collect();
    let mut ctx = SimContext {
        routes_idx: None,
        routes_w: None,
        gate_up: BTreeMap::new(),
        expert_out: BTreeMap::new(),
        shared_out: None,
        output: None,
    };

    let mut executed: BTreeSet<TaskId> = BTreeSet::new();
    for &task_id in &schedule.order {
        let node = node_map[&task_id];
        for &dep in &node.deps {
            assert!(
                executed.contains(&dep),
                "scheduler invariant violated: task {:?} executed before dep {:?}",
                task_id,
                dep
            );
        }
        match node.kind {
            TaskNodeKind::Router => {
                let (indices, weights) = model.top_k_routes(input, batch);
                ctx.routes_idx = Some(indices);
                ctx.routes_w = Some(weights);
            }
            TaskNodeKind::GateUpExpert => {
                let expert = node.expert_id;
                if expert as usize >= model.n_experts {
                    return Err(SimulationError::InvalidInput {
                        reason: "expert_id exceeds model expert count",
                    });
                }
                let mut flat = vec![0.0f32; batch * inter];
                for t in 0..batch {
                    let token = &input[t * h..(t + 1) * h];
                    let hidden = model.expert_gate_up(expert as usize, token);
                    flat[t * inter..(t + 1) * inter].copy_from_slice(&hidden);
                }
                ctx.gate_up.insert(expert, flat);
            }
            TaskNodeKind::DownExpert => {
                let expert = node.expert_id;
                let Some(gate_up) = ctx.gate_up.get(&expert) else {
                    return Err(SimulationError::MissingGateUp { expert_id: expert });
                };
                let mut flat = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let hidden = &gate_up[t * inter..(t + 1) * inter];
                    let down = model.expert_down(expert as usize, hidden);
                    flat[t * h..(t + 1) * h].copy_from_slice(&down);
                }
                ctx.expert_out.insert(expert, flat);
            }
            TaskNodeKind::SharedExpert => {
                let mut flat = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let token = &input[t * h..(t + 1) * h];
                    let hidden = model.shared_gate_up(token);
                    let down = model.shared_down(&hidden);
                    flat[t * h..(t + 1) * h].copy_from_slice(&down);
                }
                ctx.shared_out = Some(flat);
            }
            TaskNodeKind::Reduce => {
                let Some(routes_idx) = ctx.routes_idx.as_ref() else {
                    return Err(SimulationError::MissingRouter);
                };
                let Some(routes_w) = ctx.routes_w.as_ref() else {
                    return Err(SimulationError::MissingRouter);
                };
                let mut out = vec![0.0f32; batch * h];
                for t in 0..batch {
                    let mut acc = vec![0.0f32; h];
                    for slot in 0..k {
                        let expert = routes_idx[t * k + slot];
                        let Some(expert_out) = ctx.expert_out.get(&expert) else {
                            return Err(SimulationError::MissingRoutedExpert {
                                token: t,
                                expert_id: expert,
                            });
                        };
                        let weight = routes_w[t * k + slot];
                        for c in 0..h {
                            acc[c] += weight * expert_out[t * h + c];
                        }
                    }
                    if let Some(shared) = ctx.shared_out.as_ref() {
                        for c in 0..h {
                            acc[c] += shared[t * h + c];
                        }
                    }
                    out[t * h..(t + 1) * h].copy_from_slice(&acc);
                }
                ctx.output = Some(out);
            }
            TaskNodeKind::QueueDispatch | TaskNodeKind::Barrier | TaskNodeKind::HostSignal => {}
        }
        executed.insert(task_id);
    }

    let Some(output) = ctx.output else {
        return Err(SimulationError::MissingReduceOutput);
    };
    if output.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NonFiniteOutput);
    }
    let reference_output = model.eval_sequential(input, batch);
    if reference_output.iter().any(|value| !value.is_finite()) {
        return Err(SimulationError::NonFiniteOutput);
    }
    let mut max_abs_err = 0.0f32;
    for (&a, &b) in output.iter().zip(reference_output.iter()) {
        let err = (a - b).abs();
        if err > max_abs_err {
            max_abs_err = err;
        }
    }
    if !max_abs_err.is_finite() || max_abs_err > SIM_PARITY_TOLERANCE {
        return Err(SimulationError::ParityMismatch { max_abs_err });
    }
    Ok(SimulationReport {
        output,
        reference_output,
        max_abs_err,
    })
}
