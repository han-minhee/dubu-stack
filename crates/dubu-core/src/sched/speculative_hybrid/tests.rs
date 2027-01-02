use super::*;
use crate::sched::hybrid_spec::HybridSpecController;
use std::collections::BTreeSet;
use std::time::Instant;

// -----------------------------------------------------------------------
// Deterministic selector / router / planner / automaton unit tests
// -----------------------------------------------------------------------

#[test]
fn dynamic_selector_uniform_geometric_and_edges() {
    let cost = VerifyCostModel {
        base_target_ms: 2.0,
        marginal_token_ms: 0.02,
        expected_cold_miss_ms_per_token: 0.0,
        draft_step_ms: 0.25,
        max_draft: 8,
    };
    let selector = DynamicVerifyLengthSelector::with_alpha(cost.clone(), 0.5);
    let decision = selector.select();
    assert_eq!(decision.optimal_len, 2);
    assert!((decision.expected_accepted - 1.75).abs() < 1e-9);
    assert!((decision.estimated_step_ms - 2.56).abs() < 1e-9);
    assert!((decision.estimated_tok_per_s - 1.75 * 1000.0 / 2.56).abs() < 1e-6);
    let baseline_ms = 2.0 + 0.02;
    assert!((decision.baseline_tok_per_s - 1000.0 / baseline_ms).abs() < 1e-6);
    assert!(
        (DynamicVerifyLengthSelector::geometric_expected_accepted(0.5, 2) - 1.75).abs() < 1e-12
    );

    // alpha = 0: no acceptance benefit -> baseline length 0.
    let zero = DynamicVerifyLengthSelector::with_alpha(cost.clone(), 0.0);
    let d0 = zero.select();
    assert_eq!(d0.optimal_len, 0);
    assert_eq!(d0.expected_accepted, 1.0);
    assert_eq!(d0.estimated_step_ms, baseline_ms);
    assert!(d0.estimated_tok_per_s.is_finite());

    // alpha = 1: linear expected accepted, geometric formula handles denominator 0.
    let one_cost = VerifyCostModel {
        base_target_ms: 10.0,
        marginal_token_ms: 0.1,
        expected_cold_miss_ms_per_token: 0.0,
        draft_step_ms: 0.1,
        max_draft: 3,
    };
    let one = DynamicVerifyLengthSelector::with_alpha(one_cost, 1.0);
    let d1 = one.select();
    assert_eq!(d1.optimal_len, 3);
    assert_eq!(d1.expected_accepted, 4.0);
    assert_eq!(
        DynamicVerifyLengthSelector::geometric_expected_accepted(1.0, 3),
        4.0
    );

    // NaN / negative inputs clamped safely, zero-cost guard keeps rates finite.
    let bad_cost = VerifyCostModel {
        base_target_ms: f64::NAN,
        marginal_token_ms: -2.0,
        expected_cold_miss_ms_per_token: f64::NAN,
        draft_step_ms: -0.5,
        max_draft: 4,
    };
    let mut bad = DynamicVerifyLengthSelector::with_alpha(bad_cost, f64::NAN);
    assert_eq!(bad.alpha(), 0.0);
    let initial_bad = bad.select();
    assert_eq!(initial_bad.optimal_len, 0);
    bad.record_step(0, 5);
    bad.record_step(3, 10);
    bad.record_step(4, 1);
    bad.update_cold_miss_model(f64::NAN, -3.0, f64::NAN);
    let db = bad.select();
    assert!(db.optimal_len <= 4);
    assert!(db.expected_accepted.is_finite());
    assert!(db.estimated_step_ms.is_finite());
    assert!(db.estimated_tok_per_s.is_finite());
    assert!(db.baseline_tok_per_s.is_finite());
    assert!(bad.cost.expected_cold_miss_ms_per_token.is_finite());

    // Zero max_draft is valid.
    let zero_cap = DynamicVerifyLengthSelector::with_alpha(
        VerifyCostModel {
            max_draft: 0,
            ..VerifyCostModel::default()
        },
        0.9,
    );
    assert_eq!(zero_cap.select().optimal_len, 0);
}

#[test]
fn dynamic_selector_ema_and_position_curve_updates() {
    let mut selector = DynamicVerifyLengthSelector::with_alpha(
        VerifyCostModel {
            max_draft: 4,
            ..VerifyCostModel::default()
        },
        0.5,
    );
    selector.set_ema_beta(0.5);
    selector.record_step(4, 4);
    assert!((selector.alpha() - 0.75).abs() < 1e-12);
    for k in 1..=4 {
        assert!((selector.p_accept(k) - 0.75).abs() < 1e-12);
    }
    selector.record_step(4, 2);
    assert!((selector.alpha() - 0.625).abs() < 1e-12);
    assert!((selector.p_accept(1) - 0.875).abs() < 1e-12);
    assert!((selector.p_accept(2) - 0.875).abs() < 1e-12);
    assert!((selector.p_accept(3) - 0.375).abs() < 1e-12);
    assert!((selector.p_accept(4) - 0.75).abs() < 1e-12);
    // Conditional survival curve drives expectation.
    let expected = 1.0 + 0.875 + 0.875 * 0.875 + 0.875 * 0.875 * 0.375;
    assert!((selector.expected_accepted(3) - expected).abs() < 1e-9);

    let before = selector.cost.expected_cold_miss_ms_per_token;
    selector.update_cold_miss_model(0.5, 4.0, 0.5);
    let after = selector.cost.expected_cold_miss_ms_per_token;
    assert!((after - (0.5 * before + 0.5 * 2.0)).abs() < 1e-9);
}

#[test]
fn router_boundary_keeps_prefix_and_prunes_cold_boundary() {
    let active = BTreeSet::from([0u32, 1u32]);
    let r0: &[u32] = &[2, 3];
    let r1: &[u32] = &[2];
    let r2: &[u32] = &[4];
    let r3: &[u32] = &[5];
    let draft = [r0, r1, r2, r3];
    let plan = plan_router_boundary_verify(&draft, &active, 2, None);
    assert_eq!(plan.kept_len, 2);
    assert_eq!(plan.pruned_len, 2);
    assert!(plan.pruned_boundary_for_cold_expert);
    assert_eq!(plan.avoided_cold_experts, vec![4]);
    assert_eq!(plan.active_experts_union, vec![0, 1, 2, 3]);

    // Boundary token is hot -> kept; next cold token pruned.
    let hot_boundary: &[u32] = &[2, 3];
    let draft2 = [r0, r1, hot_boundary, r3];
    let plan2 = plan_router_boundary_verify(&draft2, &active, 2, None);
    assert_eq!(plan2.kept_len, 3);
    assert_eq!(plan2.pruned_len, 1);
    assert!(plan2.pruned_boundary_for_cold_expert);
    assert_eq!(plan2.avoided_cold_experts, vec![5]);

    // Exactly target_len drafts: no boundary candidate, no pruning.
    let draft3 = [r0, r1];
    let plan3 = plan_router_boundary_verify(&draft3, &active, 2, None);
    assert_eq!(plan3.kept_len, 2);
    assert_eq!(plan3.pruned_len, 0);
    assert!(!plan3.pruned_boundary_for_cold_expert);
    assert!(plan3.avoided_cold_experts.is_empty());

    // Configurable lower threshold prunes earlier but still keeps a prefix.
    let verifier = RouterBoundaryVerifier::with_threshold(0);
    let plan4 = verifier.plan(&draft, &active, 2);
    assert_eq!(plan4.kept_len, 0);
    assert_eq!(plan4.pruned_len, 4);
    assert!(plan4.pruned_boundary_for_cold_expert);
    assert_eq!(plan4.avoided_cold_experts, vec![2, 3]);

    // All-hot suffix stays intact.
    let hot_all = [r0, r1, hot_boundary, hot_boundary];
    let plan5 = RouterBoundaryVerifier::new().plan(&hot_all, &active, 2);
    assert_eq!(plan5.kept_len, 4);
    assert_eq!(plan5.pruned_len, 0);
    assert!(!plan5.pruned_boundary_for_cold_expert);
}

#[test]
fn gdn_planner_partitions_chunks_and_counts_checkpoint() {
    let plan = GdnStateRebuildPlanner::plan(17, 10, 4, 8, 8, 3);
    assert_eq!(plan.seq_len_before, 17);
    assert_eq!(plan.verify_len, 10);
    assert_eq!(plan.saved_checkpoint_bytes, 4 * 8 * 8 * 4);
    assert_eq!(plan.naive_state_writes, 10);
    assert_eq!(plan.planned_verify_state_writes, 0);
    assert_eq!(plan.chunk_ranges, vec![0..3, 3..6, 6..9, 9..10]);
    assert_eq!(
        plan.commit_strategy,
        GdnCommitStrategy::SingleBoundaryRebuild
    );

    let empty = GdnStateRebuildPlanner::plan(0, 0, 2, 4, 4, 0);
    assert_eq!(empty.chunk_size, 1);
    assert!(empty.chunk_ranges.is_empty());
    assert_eq!(empty.naive_state_writes, 0);
    assert_eq!(empty.saved_checkpoint_bytes, 2 * 4 * 4 * 4);
}

// -----------------------------------------------------------------------
// GDN block-parallel reference parity across lengths, chunk sizes, commits
// -----------------------------------------------------------------------

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next_f32() * 0.5 + 0.5) * (hi - lo)
    }

    fn mat(&mut self, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
        (0..rows * cols).map(|_| self.next_f32() * scale).collect()
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn fixture_inputs(rng: &mut SplitMix64, heads: usize, kd: usize, vd: usize) -> GdnStepInputs {
    let q: Vec<f32> = (0..heads * kd).map(|_| rng.next_f32() * 0.5).collect();
    let k: Vec<f32> = (0..heads * kd).map(|_| rng.next_f32() * 0.5).collect();
    let v: Vec<f32> = (0..heads * vd).map(|_| rng.next_f32() * 0.5).collect();
    let decay: Vec<f32> = (0..heads).map(|_| rng.range_f32(0.2, 0.95)).collect();
    let beta: Vec<f32> = (0..heads).map(|_| rng.range_f32(0.0, 0.8)).collect();
    GdnStepInputs::new(heads, kd, vd, q, k, v, decay, beta)
}

#[test]
fn gdn_block_parallel_matches_autoregressive_all_lengths_and_chunks() {
    let heads = 4usize;
    let kd = 8usize;
    let vd = 8usize;
    let mut rng = SplitMix64::new(0x51A7_E55E_ED00_0001);
    let base_data: Vec<f32> = (0..heads * kd * vd).map(|_| rng.next_f32() * 0.4).collect();
    let base = GdnState::from_data(heads, kd, vd, base_data);
    let all_inputs: Vec<GdnStepInputs> = (0..12)
        .map(|_| fixture_inputs(&mut rng, heads, kd, vd))
        .collect();

    let mut max_output_err = 0.0f32;
    let mut max_state_err = 0.0f32;

    for len in 0..=12usize {
        // Reference autoregressive outputs and states for every prefix length.
        let mut ref_outputs = Vec::with_capacity(len + 1);
        let mut ref_states = Vec::with_capacity(len + 1);
        let mut ref_state = base.clone();
        ref_state.reset_state_writes();
        ref_states.push(ref_state.data().to_vec());
        for inp in &all_inputs[..len] {
            ref_outputs.push(ref_state.step_autoregressive(inp));
            ref_states.push(ref_state.data().to_vec());
        }
        assert_eq!(ref_state.state_writes(), len);

        for chunk_size in [1usize, 2, 4, 8] {
            let verify_state = base.clone();
            let result = verify_state.verify_block_parallel(&all_inputs[..len], chunk_size);
            assert_eq!(result.state_writes, 0);
            assert_eq!(result.outputs.len(), len);
            // Verify never mutates the checkpoint state.
            assert_eq!(verify_state.data(), base.data());
            assert_eq!(verify_state.state_writes(), 0);

            for (got, expected) in result.outputs.iter().zip(ref_outputs.iter()) {
                let err = max_abs_diff(got, expected);
                max_output_err = max_output_err.max(err);
                assert!(
                    err < 1e-5,
                    "output mismatch len={len} chunk={chunk_size}: err={err}"
                );
            }

            for (accepted, expected_state) in ref_states.iter().enumerate() {
                let mut commit_state = base.clone();
                commit_state.reset_state_writes();
                let writes = commit_state.commit_accepted_prefix(&all_inputs[..len], accepted);
                if accepted == 0 {
                    assert_eq!(writes, 0);
                    assert_eq!(commit_state.state_writes(), 0);
                    assert_eq!(commit_state.data(), base.data());
                } else {
                    assert_eq!(writes, 1);
                    assert_eq!(commit_state.state_writes(), 1);
                }
                let err = max_abs_diff(commit_state.data(), expected_state);
                max_state_err = max_state_err.max(err);
                assert!(
                    err < 1e-5,
                    "commit mismatch len={len} chunk={chunk_size} accepted={accepted}: err={err}"
                );
            }
        }
    }
    assert!(max_output_err < 1e-5);
    assert!(max_state_err < 1e-5);
}

// -----------------------------------------------------------------------
// Incremental suffix-automaton tests
// -----------------------------------------------------------------------

#[test]
fn suffix_automaton_proposes_continuation_and_guards_self_overlap() {
    let mut sam = IncrementalSuffixAutomaton::new(SuffixAutomatonConfig {
        max_draft: 6,
        min_match_len: 2,
        ..SuffixAutomatonConfig::default()
    });
    let corpus = [10u32, 11, 12, 13, 14, 20, 21, 22];
    sam.ingest_tokens(&corpus);
    let proposal = sam.propose(&[10, 11, 12], 4);
    assert!(proposal.gate_active);
    assert!(!proposal.gate_suppressed);
    assert_eq!(proposal.match_len, 3);
    assert_eq!(proposal.emitted, vec![13, 14, 20, 21]);
    assert!(proposal.source_end_pos.is_some());

    // Ingesting the query at the history tail enables self-overlap guarding.
    sam.ingest_tokens(&[10, 11, 12]);
    let proposal2 = sam.propose(&[10, 11, 12], 4);
    assert_eq!(proposal2.emitted, vec![13, 14, 20, 21]);

    // No match for a disjoint token suffix.
    let empty = sam.propose(&[50, 51, 52], 4);
    assert!(empty.emitted.is_empty());

    // Out-of-bounds tail occurrence does not panic or emit garbage.
    sam.ingest_tokens(&[30, 31, 32]);
    let tail = sam.propose(&[30, 31, 32], 4);
    assert!(tail.emitted.is_empty());
}

#[test]
fn suffix_automaton_compacts_at_state_and_history_caps() {
    let mut sam = IncrementalSuffixAutomaton::new(SuffixAutomatonConfig {
        max_states: 128,
        max_history_tokens: 256,
        max_draft: 4,
        min_match_len: 2,
        activation_threshold: 0.15,
        window_size: 16,
    });
    let mut rng = SplitMix64::new(0xC0DE_5A11_0000_0002);
    for _ in 0..800 {
        let token = (rng.next_u64() % 32) as u32;
        sam.extend(token);
        assert!(sam.state_count() <= sam.config().max_states);
        assert!(sam.history_len() <= sam.config().max_history_tokens);
    }
    assert!(sam.compactions() > 0);
    // Recent repeated pattern remains usable after compaction.
    let pattern = [7u32, 8, 9, 10, 11, 7, 8, 9, 10, 11];
    sam.ingest_tokens(&pattern);
    let prop = sam.propose(&[7, 8, 9], 2);
    assert!(prop.match_len >= 2);
}

#[test]
fn suffix_automaton_rolling_gate_suppresses_and_reactivates() {
    let mut sam = IncrementalSuffixAutomaton::new(SuffixAutomatonConfig {
        max_draft: 4,
        min_match_len: 2,
        activation_threshold: 0.15,
        window_size: 16,
        ..SuffixAutomatonConfig::default()
    });
    let cycle = [1u32, 2, 3, 4];
    for _ in 0..3 {
        sam.ingest_tokens(&cycle);
    }
    // Warmup: gate active.
    let warm = sam.propose(&[1, 2, 3], 4);
    assert!(warm.gate_active);
    assert_eq!(warm.emitted, vec![4, 1, 2, 3]);

    // 16 zero-hit steps: window fills, hit rate 0 <= 0.15 -> gate off.
    for _ in 0..16 {
        sam.record_step(4, 0);
    }
    assert_eq!(sam.rolling_window_len, 16);
    assert_eq!(sam.rolling_hit_rate, 0.0);
    assert!(!sam.gate_active);
    let suppressed = sam.propose(&[1, 2, 3], 4);
    assert!(suppressed.emitted.is_empty());
    assert!(suppressed.gate_suppressed);
    assert!(!suppressed.gate_active);

    // Shadow probe hits during a repetitive span raise the rolling rate above 15%.
    for _ in 0..4 {
        let (proposed, accepted) = sam.check_shadow_hit(&[1, 2, 3], 4, &[4, 1, 2, 3]);
        assert_eq!(proposed, 4);
        assert_eq!(accepted, 4);
    }
    assert!(sam.rolling_hit_rate > 0.15);
    assert!(sam.gate_active);
    let active = sam.propose(&[1, 2, 3], 4);
    assert!(active.gate_active);
    assert!(!active.gate_suppressed);
    assert_eq!(active.emitted, vec![4, 1, 2, 3]);

    // Explicit reset restores warmup state.
    sam.reset_gate();
    assert_eq!(sam.rolling_window_len, 0);
    assert_eq!(sam.rolling_hit_rate, 0.0);
    assert!(sam.gate_active);

    // force_probe bypasses the gate even after zero-hit warm window.
    for _ in 0..16 {
        sam.record_step(4, 0);
    }
    assert!(!sam.gate_active);
    sam.set_force_probe(true);
    assert!(sam.gate_active);
    assert_eq!(sam.propose(&[1, 2, 3], 4).emitted, vec![4, 1, 2, 3]);
}

// -----------------------------------------------------------------------
// Synthetic 4-layer GDN-MoE fixture and greedy parity scenarios
// -----------------------------------------------------------------------

const F_VOCAB: usize = 64;
const F_HIDDEN: usize = 32;
const F_HEADS: usize = 4;
const F_KEY_DIM: usize = 8;
const F_VAL_DIM: usize = 8;
const F_EXPERTS: usize = 16;

fn fixture_successor(token: u32) -> u32 {
    match token {
        0..=14 => token + 1,
        15 => 0,
        16..=62 => token + 1,
        _ => 0,
    }
}

fn matvec(input: &[f32], w: &[f32], in_dim: usize, out_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for (i, &x) in input.iter().enumerate().take(in_dim) {
        if x == 0.0 {
            continue;
        }
        let row = &w[i * out_dim..(i + 1) * out_dim];
        for (j, &wv) in row.iter().enumerate() {
            out[j] += x * wv;
        }
    }
    out
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

struct FixtureGdnLayer {
    w_q: Vec<f32>,
    w_k: Vec<f32>,
    w_v: Vec<f32>,
    w_gamma: Vec<f32>,
    w_beta: Vec<f32>,
    w_o: Vec<f32>,
}

impl FixtureGdnLayer {
    fn new(rng: &mut SplitMix64) -> Self {
        Self {
            w_q: rng.mat(F_HIDDEN, F_HEADS * F_KEY_DIM, 0.35),
            w_k: rng.mat(F_HIDDEN, F_HEADS * F_KEY_DIM, 0.35),
            w_v: rng.mat(F_HIDDEN, F_HEADS * F_VAL_DIM, 0.35),
            w_gamma: rng.mat(F_HIDDEN, F_HEADS, 0.8),
            w_beta: rng.mat(F_HIDDEN, F_HEADS, 0.8),
            w_o: rng.mat(F_HEADS * F_VAL_DIM, F_HIDDEN, 0.25),
        }
    }

    fn build_inputs(&self, h: &[f32]) -> GdnStepInputs {
        let q = matvec(h, &self.w_q, F_HIDDEN, F_HEADS * F_KEY_DIM);
        let k = matvec(h, &self.w_k, F_HIDDEN, F_HEADS * F_KEY_DIM);
        let v = matvec(h, &self.w_v, F_HIDDEN, F_HEADS * F_VAL_DIM);
        let raw_gamma = matvec(h, &self.w_gamma, F_HIDDEN, F_HEADS);
        let raw_beta = matvec(h, &self.w_beta, F_HIDDEN, F_HEADS);
        let decay: Vec<f32> = raw_gamma.iter().map(|&x| 0.1 + 0.85 * sigmoid(x)).collect();
        let beta: Vec<f32> = raw_beta.iter().map(|&x| 0.9 * sigmoid(x)).collect();
        GdnStepInputs::new(F_HEADS, F_KEY_DIM, F_VAL_DIM, q, k, v, decay, beta)
    }

    fn apply_y(&self, h: &[f32], y: &[f32]) -> Vec<f32> {
        let delta = matvec(y, &self.w_o, F_HEADS * F_VAL_DIM, F_HIDDEN);
        h.iter()
            .zip(delta.iter())
            .map(|(&a, &b)| a + 0.5 * b)
            .collect()
    }
}

struct FixtureMoeLayer {
    router: Vec<f32>,
    w1: Vec<Vec<f32>>,
    w2: Vec<Vec<f32>>,
}

impl FixtureMoeLayer {
    fn new(rng: &mut SplitMix64) -> Self {
        Self {
            router: rng.mat(F_HIDDEN, F_EXPERTS, 0.6),
            w1: (0..F_EXPERTS)
                .map(|_| rng.mat(F_HIDDEN, F_HIDDEN, 0.25))
                .collect(),
            w2: (0..F_EXPERTS)
                .map(|_| rng.mat(F_HIDDEN, F_HIDDEN, 0.25))
                .collect(),
        }
    }

    fn route_with_gates(&self, token_embed: &[f32]) -> [(u32, f32); 2] {
        let scores = matvec(token_embed, &self.router, F_HIDDEN, F_EXPERTS);
        let mut best0 = 0usize;
        let mut best1 = 1usize;
        if scores[best1] > scores[best0] {
            std::mem::swap(&mut best0, &mut best1);
        }
        for e in 2..F_EXPERTS {
            let s = scores[e];
            if s > scores[best0] {
                best1 = best0;
                best0 = e;
            } else if s > scores[best1] {
                best1 = e;
            }
        }
        let m = scores[best0].max(scores[best1]);
        let e0 = (scores[best0] - m).exp();
        let e1 = (scores[best1] - m).exp();
        let denom = e0 + e1;
        [(best0 as u32, e0 / denom), (best1 as u32, e1 / denom)]
    }

    fn route_ids(&self, token_embed: &[f32]) -> Vec<u32> {
        let routes = self.route_with_gates(token_embed);
        vec![routes[0].0, routes[1].0]
    }

    fn apply(&self, token_embed: &[f32], h: &[f32], counts: &mut ExpertGemms) -> Vec<f32> {
        let routes = self.route_with_gates(token_embed);
        let mut out = h.to_vec();
        for (expert, gate) in routes {
            let e = expert as usize;
            counts.total += 1;
            counts.per_expert[e] += 1;
            let pre = matvec(h, &self.w1[e], F_HIDDEN, F_HIDDEN);
            let act: Vec<f32> = pre.iter().map(|&x| x.tanh()).collect();
            let delta = matvec(&act, &self.w2[e], F_HIDDEN, F_HIDDEN);
            for (o, d) in out.iter_mut().zip(delta.iter()) {
                *o += gate * *d;
            }
        }
        out
    }
}

#[derive(Clone, Debug, Default)]
struct ExpertGemms {
    total: usize,
    per_expert: [usize; F_EXPERTS],
}

impl ExpertGemms {
    fn add(&mut self, other: &Self) {
        self.total += other.total;
        for (dst, src) in self.per_expert.iter_mut().zip(other.per_expert.iter()) {
            *dst += *src;
        }
    }

    fn cold_count(&self, cold: &BTreeSet<u32>) -> usize {
        cold.iter()
            .filter_map(|&e| self.per_expert.get(e as usize).copied())
            .sum()
    }
}

struct FixtureModel {
    embed: Vec<f32>,
    out_head: Vec<f32>,
    transition_bias: Vec<f32>,
    gdn_layers: Vec<FixtureGdnLayer>,
    moe_layers: Vec<FixtureMoeLayer>,
}

impl FixtureModel {
    fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let embed = rng.mat(F_VOCAB, F_HIDDEN, 0.35);
        let out_head = rng.mat(F_HIDDEN, F_VOCAB, 0.3);
        let mut transition_bias = vec![0.0f32; F_VOCAB * F_VOCAB];
        for t in 0..F_VOCAB {
            let next = fixture_successor(t as u32) as usize;
            transition_bias[t * F_VOCAB + next] = 6.0;
        }
        let gdn_layers = vec![
            FixtureGdnLayer::new(&mut rng),
            FixtureGdnLayer::new(&mut rng),
        ];
        let moe_layers = vec![
            FixtureMoeLayer::new(&mut rng),
            FixtureMoeLayer::new(&mut rng),
        ];
        Self {
            embed,
            out_head,
            transition_bias,
            gdn_layers,
            moe_layers,
        }
    }

    fn embed_row(&self, token: u32) -> &[f32] {
        let t = (token as usize) % F_VOCAB;
        &self.embed[t * F_HIDDEN..(t + 1) * F_HIDDEN]
    }

    fn preview_routes(&self, token: u32) -> Vec<u32> {
        let emb = self.embed_row(token);
        let mut routes = self.moe_layers[0].route_ids(emb);
        routes.extend(self.moe_layers[1].route_ids(emb));
        routes.sort_unstable();
        routes.dedup();
        routes
    }

    fn fresh_state(&self) -> FixtureState {
        FixtureState {
            gdn: vec![
                GdnState::new(F_HEADS, F_KEY_DIM, F_VAL_DIM),
                GdnState::new(F_HEADS, F_KEY_DIM, F_VAL_DIM),
            ],
            logits: vec![0.0f32; F_VOCAB],
        }
    }

    fn step_token(
        &self,
        token: u32,
        state: &mut FixtureState,
        gemms: &mut ExpertGemms,
    ) -> Vec<f32> {
        let emb = self.embed_row(token);
        let mut h = emb.to_vec();

        let inputs0 = self.gdn_layers[0].build_inputs(&h);
        let y0 = state.gdn[0].step_autoregressive(&inputs0);
        h = self.gdn_layers[0].apply_y(&h, &y0);
        h = self.moe_layers[0].apply(emb, &h, gemms);

        let inputs1 = self.gdn_layers[1].build_inputs(&h);
        let y1 = state.gdn[1].step_autoregressive(&inputs1);
        h = self.gdn_layers[1].apply_y(&h, &y1);
        h = self.moe_layers[1].apply(emb, &h, gemms);

        let mut logits = matvec(&h, &self.out_head, F_HIDDEN, F_VOCAB);
        let row = &self.transition_bias[(token as usize % F_VOCAB) * F_VOCAB..];
        for (logit, bias) in logits.iter_mut().zip(row.iter()) {
            *logit += *bias;
        }
        state.logits = logits.clone();
        logits
    }

    fn verify_draft_tokens_block_parallel(
        &self,
        state: &FixtureState,
        draft_tokens: &[u32],
        chunk_size: usize,
    ) -> FixtureDraftVerify {
        let m = draft_tokens.len();
        let mut inputs0 = Vec::with_capacity(m);
        for &token in draft_tokens {
            inputs0.push(self.gdn_layers[0].build_inputs(self.embed_row(token)));
        }
        let result0 = state.gdn[0].verify_block_parallel(&inputs0, chunk_size);
        let mut verify_writes = [result0.state_writes, 0usize];

        let mut inputs1 = Vec::with_capacity(m);
        let mut h_after_moe0 = Vec::with_capacity(m);
        let mut gemms = ExpertGemms::default();
        for (i, &token) in draft_tokens.iter().enumerate() {
            let emb = self.embed_row(token);
            let h0 = self.gdn_layers[0].apply_y(emb, &result0.outputs[i]);
            let h1 = self.moe_layers[0].apply(emb, &h0, &mut gemms);
            inputs1.push(self.gdn_layers[1].build_inputs(&h1));
            h_after_moe0.push(h1);
        }
        let result1 = state.gdn[1].verify_block_parallel(&inputs1, chunk_size);
        verify_writes[1] = result1.state_writes;

        let mut logits = Vec::with_capacity(m);
        for (i, &token) in draft_tokens.iter().enumerate() {
            let emb = self.embed_row(token);
            let h2 = self.gdn_layers[1].apply_y(&h_after_moe0[i], &result1.outputs[i]);
            let h3 = self.moe_layers[1].apply(emb, &h2, &mut gemms);
            let mut token_logits = matvec(&h3, &self.out_head, F_HIDDEN, F_VOCAB);
            let row = &self.transition_bias[(token as usize % F_VOCAB) * F_VOCAB..];
            for (logit, bias) in token_logits.iter_mut().zip(row.iter()) {
                *logit += *bias;
            }
            logits.push(token_logits);
        }

        FixtureDraftVerify {
            logits,
            inputs: [inputs0, inputs1],
            verify_writes,
            gemms,
        }
    }
}

#[derive(Debug)]
struct FixtureState {
    gdn: Vec<GdnState>,
    logits: Vec<f32>,
}

struct FixtureDraftVerify {
    logits: Vec<Vec<f32>>,
    inputs: [Vec<GdnStepInputs>; 2],
    verify_writes: [usize; 2],
    gemms: ExpertGemms,
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx as u32
}

fn run_autoregressive(
    model: &FixtureModel,
    prompt: &[u32],
    target_tokens: usize,
) -> (Vec<u32>, FixtureState) {
    let mut state = model.fresh_state();
    let mut gemms = ExpertGemms::default();
    for &token in prompt {
        model.step_token(token, &mut state, &mut gemms);
    }
    let mut emitted = Vec::with_capacity(target_tokens);
    for _ in 0..target_tokens {
        let next = argmax(&state.logits);
        emitted.push(next);
        model.step_token(next, &mut state, &mut gemms);
    }
    (emitted, state)
}

#[derive(Debug, Default)]
struct HybridRunStats {
    emitted: Vec<u32>,
    final_state: Option<FixtureState>,
    verify_state_writes: [usize; 2],
    commit_state_writes: [usize; 2],
    max_commit_writes_per_layer: usize,
    gemms: ExpertGemms,
    verify_gemms: ExpertGemms,
    partial_acceptance_steps: usize,
    total_proposed: usize,
    total_accepted: usize,
    saw_gate_off: bool,
    gate_suppressed_steps: usize,
    gate_reactivated: bool,
    post_reactivation_accepted: usize,
    observed_pruned_boundary_cold: bool,
    observed_avoided_experts: BTreeSet<u32>,
}

const RUN_CONTEXT_MAX: usize = 32;

fn append_context(context: &mut Vec<u32>, tokens: &[u32]) {
    context.extend_from_slice(tokens);
    if context.len() > RUN_CONTEXT_MAX {
        let excess = context.len() - RUN_CONTEXT_MAX;
        context.drain(0..excess);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hybrid_speculative(
    model: &FixtureModel,
    controller: &mut HybridSpecController,
    prompt: &[u32],
    target_tokens: usize,
    chunk_size: usize,
    active_experts: &BTreeSet<u32>,
    ignore_boundary_prune: bool,
) -> HybridRunStats {
    let mut stats = HybridRunStats::default();
    let mut state = model.fresh_state();
    for &token in prompt {
        model.step_token(token, &mut state, &mut stats.gemms);
    }
    controller.drafter.ingest_tokens(prompt);

    let mut context: Vec<u32> = prompt
        .iter()
        .rev()
        .take(RUN_CONTEXT_MAX)
        .rev()
        .copied()
        .collect();
    let mut was_off = false;
    let mut reactivated = false;

    while stats.emitted.len() < target_tokens {
        let decision = controller.selector.select();
        let raw_request = decision.optimal_len.saturating_add(1).max(1);
        let raw_draft = controller.drafter.propose_raw(&context, raw_request);
        let route_sets: Vec<Vec<u32>> = raw_draft
            .iter()
            .map(|&token| model.preview_routes(token))
            .collect();
        let route_refs: Vec<&[u32]> = route_sets.iter().map(Vec::as_slice).collect();
        let seq_len_before = prompt.len() + stats.emitted.len();
        let plan =
            controller.plan_verify_step(&context, &route_refs, active_experts, seq_len_before, 0);
        let gate_active = plan.drafter_gate_active;
        if gate_active {
            if plan.boundary_plan.pruned_boundary_for_cold_expert {
                stats.observed_pruned_boundary_cold = true;
                stats
                    .observed_avoided_experts
                    .extend(plan.boundary_plan.avoided_cold_experts.iter().copied());
            }
            let mut verify_tokens = plan.draft_tokens.clone();
            if ignore_boundary_prune {
                verify_tokens = raw_draft.clone();
            } else {
                let kept = plan.boundary_plan.kept_len.min(verify_tokens.len());
                verify_tokens.truncate(kept);
            }
            let kept_len = verify_tokens.len();
            let batch = if kept_len > 0 {
                Some(model.verify_draft_tokens_block_parallel(&state, &verify_tokens, chunk_size))
            } else {
                None
            };
            if let Some(ref b) = batch {
                for layer in 0..2 {
                    stats.verify_state_writes[layer] += b.verify_writes[layer];
                }
                stats.gemms.add(&b.gemms);
                stats.verify_gemms.add(&b.gemms);
            }

            let mut accepted = 0usize;
            if let Some(ref b) = batch {
                for i in 0..kept_len {
                    let expected = if i == 0 {
                        &state.logits
                    } else {
                        &b.logits[i - 1]
                    };
                    let target = argmax(expected);
                    if verify_tokens[i] == target {
                        accepted += 1;
                    } else {
                        break;
                    }
                }
            }
            if batch.is_some() && accepted > 0 && accepted < kept_len {
                stats.partial_acceptance_steps += 1;
            }
            stats.total_proposed += kept_len;
            stats.total_accepted += accepted;
            if reactivated {
                stats.post_reactivation_accepted += accepted;
            }

            let remaining = target_tokens - stats.emitted.len();
            let target_token = if let Some(ref b) = batch {
                if accepted < kept_len {
                    let expected = if accepted == 0 {
                        &state.logits
                    } else {
                        &b.logits[accepted - 1]
                    };
                    argmax(expected)
                } else {
                    argmax(&b.logits[kept_len - 1])
                }
            } else {
                argmax(&state.logits)
            };

            if accepted > 0 && remaining <= accepted {
                let used = remaining;
                if let Some(ref b) = batch {
                    let w0 = state.gdn[0].commit_accepted_prefix(&b.inputs[0], used);
                    let w1 = state.gdn[1].commit_accepted_prefix(&b.inputs[1], used);
                    for (layer, writes) in [w0, w1].into_iter().enumerate() {
                        stats.commit_state_writes[layer] += writes;
                        stats.max_commit_writes_per_layer =
                            stats.max_commit_writes_per_layer.max(writes);
                    }
                }
                let new_tokens: Vec<u32> = verify_tokens[..used].to_vec();
                stats.emitted.extend_from_slice(&new_tokens);
                controller.record_verify_outcome(kept_len, accepted, 0.0, 0.0);
                break;
            }

            if accepted > 0
                && let Some(ref b) = batch
            {
                let w0 = state.gdn[0].commit_accepted_prefix(&b.inputs[0], accepted);
                let w1 = state.gdn[1].commit_accepted_prefix(&b.inputs[1], accepted);
                for (layer, writes) in [w0, w1].into_iter().enumerate() {
                    stats.commit_state_writes[layer] += writes;
                    stats.max_commit_writes_per_layer =
                        stats.max_commit_writes_per_layer.max(writes);
                }
            }
            let mut new_tokens: Vec<u32> = Vec::with_capacity(accepted + 1);
            if accepted > 0 {
                new_tokens.extend_from_slice(&verify_tokens[..accepted]);
            }
            new_tokens.push(target_token);
            stats.emitted.extend_from_slice(&new_tokens);
            model.step_token(target_token, &mut state, &mut stats.gemms);
            controller.record_verify_outcome(kept_len, accepted, 0.0, 0.0);
            controller.drafter.ingest_tokens(&new_tokens);
            append_context(&mut context, &new_tokens);
        } else {
            was_off = true;
            stats.saw_gate_off = true;
            stats.gate_suppressed_steps += 1;
            let target_token = argmax(&state.logits);
            let _ = controller.check_shadow_hit(&context, raw_request, &[target_token]);
            stats.emitted.push(target_token);
            model.step_token(target_token, &mut state, &mut stats.gemms);
            controller.drafter.extend(target_token);
            append_context(&mut context, &[target_token]);
        }

        if was_off && controller.drafter.gate_active && !reactivated {
            reactivated = true;
            stats.gate_reactivated = true;
        }
    }
    stats.final_state = Some(state);
    stats
}

fn assert_parity(
    model: &FixtureModel,
    stats: &HybridRunStats,
    prompt: &[u32],
    target_tokens: usize,
    label: &str,
) {
    let (auto_tokens, auto_state) = run_autoregressive(model, prompt, target_tokens);
    assert_eq!(
        stats.emitted, auto_tokens,
        "{label}: speculative greedy tokens must match autoregressive"
    );
    let state = stats.final_state.as_ref().expect("final state present");
    for layer in 0..2 {
        let err = max_abs_diff(state.gdn[layer].data(), auto_state.gdn[layer].data());
        assert!(
            err < 1e-5,
            "{label}: layer {layer} GDN state mismatch max_abs={err}"
        );
    }
    assert_eq!(stats.verify_state_writes, [0, 0]);
}

fn cycle_history(copies: usize) -> Vec<u32> {
    let mut history = Vec::with_capacity(copies * 16);
    for _ in 0..copies {
        history.extend(0u32..16u32);
    }
    history
}

fn selector_high_acceptance_cost() -> VerifyCostModel {
    VerifyCostModel {
        base_target_ms: 0.1,
        marginal_token_ms: 0.05,
        expected_cold_miss_ms_per_token: 0.0,
        draft_step_ms: 0.02,
        max_draft: 4,
    }
}

fn selector_two_len_cost() -> VerifyCostModel {
    VerifyCostModel {
        base_target_ms: 2.0,
        marginal_token_ms: 0.02,
        expected_cold_miss_ms_per_token: 0.0,
        draft_step_ms: 0.25,
        max_draft: 8,
    }
}

fn high_acceptance_controller(shape_chunk: usize) -> HybridSpecController {
    let cost = selector_high_acceptance_cost();
    let mut controller = HybridSpecController::new(
        cost.clone(),
        SuffixAutomatonConfig {
            max_draft: 6,
            min_match_len: 2,
            max_history_tokens: 4096,
            max_states: 16_384,
            activation_threshold: 0.15,
            window_size: 16,
        },
        (F_HEADS, F_KEY_DIM, F_VAL_DIM),
        shape_chunk,
    );
    controller.selector = DynamicVerifyLengthSelector::with_alpha(cost, 1.0);
    controller
}

#[test]
fn synthetic_model_repetitive_span_high_acceptance_exact_parity() {
    let model = FixtureModel::new(0x5EED_1234_ABCD_0001);
    let mut controller = high_acceptance_controller(4);
    assert_eq!(controller.selector.select().optimal_len, 4);
    controller.drafter.ingest_tokens(&cycle_history(4));
    let prompt = [0u32, 1, 2, 3];
    let target_tokens = 24usize;
    let all_experts: BTreeSet<u32> = (0..F_EXPERTS as u32).collect();
    let stats = run_hybrid_speculative(
        &model,
        &mut controller,
        &prompt,
        target_tokens,
        4,
        &all_experts,
        false,
    );
    assert_parity(&model, &stats, &prompt, target_tokens, "repetitive");
    assert!(stats.total_proposed > 0);
    let rate = stats.total_accepted as f64 / stats.total_proposed as f64;
    assert!(rate >= 0.85, "expected high acceptance rate, got {rate}");
    assert!(stats.max_commit_writes_per_layer <= 1);
    assert!(stats.commit_state_writes[0] <= target_tokens);
}

#[test]
fn synthetic_model_mixed_span_partial_acceptance_and_single_boundary_rebuild() {
    let model = FixtureModel::new(0x5EED_1234_ABCD_0002);
    let mut controller = high_acceptance_controller(4);
    // Continuation after prompt [5,6,7] matches target for 3 tokens (8,9,10)
    // then diverges (20 instead of 11), forcing partial acceptance + rollback.
    let history = [5u32, 6, 7, 8, 9, 10, 20, 21, 22, 23, 24, 25];
    controller.drafter.ingest_tokens(&history);
    let prompt = [5u32, 6, 7];
    let target_tokens = 16usize;
    let all_experts: BTreeSet<u32> = (0..F_EXPERTS as u32).collect();
    let stats = run_hybrid_speculative(
        &model,
        &mut controller,
        &prompt,
        target_tokens,
        4,
        &all_experts,
        false,
    );
    assert_parity(&model, &stats, &prompt, target_tokens, "mixed");
    assert!(
        stats.partial_acceptance_steps >= 1,
        "expected partial acceptance step with rollback"
    );
    assert!(stats.total_accepted > 0 && stats.total_accepted < stats.total_proposed);
    assert!(stats.max_commit_writes_per_layer <= 1);
    // Single-boundary rebuild: one commit write per layer per accepted step,
    // never verify_len intermediate snapshots.
    assert_eq!(stats.verify_state_writes, [0, 0]);
    assert!(stats.commit_state_writes[0] <= stats.total_proposed);
}

#[test]
fn synthetic_model_cold_boundary_pruning_reduces_cold_gemms_with_parity() {
    let model = FixtureModel::new(0x5EED_1234_ABCD_0003);
    let route_masks: Vec<u16> = (0..F_VOCAB as u32)
        .map(|t| {
            model
                .preview_routes(t)
                .into_iter()
                .fold(0u16, |mask, e| mask | (1u16 << (e as u16)))
        })
        .collect();

    let target_tokens = 12usize;
    // Find prompt tail c2 and drafts d0,d1,d2 such that boundary d2 activates a
    // cold expert outside routes(d0) U routes(d1), and d2 is not emitted by the
    // autoregressive target stream.
    type ColdBoundaryChoice = (u32, u32, u32, u32, u32, u32, BTreeSet<u32>);
    let mut chosen: Option<ColdBoundaryChoice> = None;
    'search: for c2 in 0..F_VOCAB as u32 {
        let succ = fixture_successor(c2);
        let mut auto_tokens = Vec::new();
        let mut cursor = succ;
        for _ in 0..target_tokens {
            auto_tokens.push(cursor);
            cursor = fixture_successor(cursor);
        }
        let c0 = (c2 + 7) % F_VOCAB as u32;
        let c1 = (c2 + 13) % F_VOCAB as u32;
        for d0 in 0..F_VOCAB as u32 {
            for d1 in 0..F_VOCAB as u32 {
                let prefix_mask = route_masks[d0 as usize] | route_masks[d1 as usize];
                for d2 in 0..F_VOCAB as u32 {
                    if d2 == succ || auto_tokens.contains(&d2) {
                        continue;
                    }
                    let cold_mask = route_masks[d2 as usize] & !prefix_mask;
                    if cold_mask == 0 {
                        continue;
                    }
                    let cold: BTreeSet<u32> = (0..F_EXPERTS as u32)
                        .filter(|e| (cold_mask & (1u16 << e)) != 0)
                        .collect();
                    chosen = Some((c0, c1, c2, d0, d1, d2, cold));
                    break 'search;
                }
            }
        }
    }
    let (c0, c1, c2, d0, d1, d2, cold_experts) =
        chosen.expect("deterministic fixture must have a cold boundary triple");
    assert!(!cold_experts.is_empty());

    let history = [c0, c1, c2, d0, d1, d2];
    let prompt = [c0, c1, c2];
    let active_experts: BTreeSet<u32> = BTreeSet::new();

    let make_controller = || {
        let cost = selector_two_len_cost();
        let mut controller = HybridSpecController::new(
            cost.clone(),
            SuffixAutomatonConfig {
                max_draft: 6,
                min_match_len: 2,
                max_history_tokens: 4096,
                max_states: 16_384,
                activation_threshold: 0.15,
                window_size: 16,
            },
            (F_HEADS, F_KEY_DIM, F_VAL_DIM),
            4,
        );
        controller.selector = DynamicVerifyLengthSelector::with_alpha(cost, 0.5);
        assert_eq!(controller.selector.select().optimal_len, 2);
        controller.drafter.ingest_tokens(&history);
        controller
    };

    let mut pruned_controller = make_controller();
    let pruned_stats = run_hybrid_speculative(
        &model,
        &mut pruned_controller,
        &prompt,
        target_tokens,
        4,
        &active_experts,
        false,
    );
    let mut unpruned_controller = make_controller();
    let unpruned_stats = run_hybrid_speculative(
        &model,
        &mut unpruned_controller,
        &prompt,
        target_tokens,
        4,
        &active_experts,
        true,
    );

    assert!(
        pruned_stats.observed_pruned_boundary_cold,
        "boundary token L*+1 must trigger cold-expert pruning"
    );
    assert_parity(&model, &pruned_stats, &prompt, target_tokens, "cold-pruned");
    assert_parity(
        &model,
        &unpruned_stats,
        &prompt,
        target_tokens,
        "cold-unpruned",
    );
    assert_eq!(pruned_stats.emitted, unpruned_stats.emitted);
    assert!(pruned_stats.max_commit_writes_per_layer <= 1);

    let pruned_cold_gemms = pruned_stats.verify_gemms.cold_count(&cold_experts);
    let unpruned_cold_gemms = unpruned_stats.verify_gemms.cold_count(&cold_experts);
    assert!(
        pruned_cold_gemms < unpruned_cold_gemms,
        "cold-expert GEMMs must be strictly reduced: pruned={pruned_cold_gemms}, unpruned={unpruned_cold_gemms}"
    );
    assert!(pruned_stats.verify_gemms.total < unpruned_stats.verify_gemms.total);
    assert!(pruned_stats.gemms.total < unpruned_stats.gemms.total);
}

#[test]
fn synthetic_model_random_span_gate_drops_off_and_reactivates_with_parity() {
    let model = FixtureModel::new(0x5EED_1234_ABCD_0004);
    let cost = selector_two_len_cost();
    let mut controller = HybridSpecController::new(
        cost.clone(),
        SuffixAutomatonConfig {
            max_draft: 6,
            min_match_len: 2,
            max_history_tokens: 4096,
            max_states: 16_384,
            activation_threshold: 0.15,
            window_size: 16,
        },
        (F_HEADS, F_KEY_DIM, F_VAL_DIM),
        4,
    );
    controller.selector = DynamicVerifyLengthSelector::with_alpha(cost, 0.5);
    controller.drafter.ingest_tokens(&cycle_history(3));
    let prompt = [16u32];
    let target_tokens = 76usize;
    let all_experts: BTreeSet<u32> = (0..F_EXPERTS as u32).collect();
    let stats = run_hybrid_speculative(
        &model,
        &mut controller,
        &prompt,
        target_tokens,
        4,
        &all_experts,
        false,
    );
    assert_parity(&model, &stats, &prompt, target_tokens, "random-gate");
    assert!(
        stats.saw_gate_off,
        "rolling gate must drop off on random span"
    );
    assert!(
        stats.gate_suppressed_steps > 0,
        "suppressed gate must suppress speculative drafts"
    );
    assert!(
        stats.gate_reactivated,
        "repetitive span must re-activate the drafter through shadow probing"
    );
    assert!(
        stats.post_reactivation_accepted > 0,
        "reactivated drafter must accept drafts again on repetitive span"
    );
    assert!(stats.max_commit_writes_per_layer <= 1);
}

// -----------------------------------------------------------------------
// SAM lookup benchmark (< 0.2 ms p99 on 32k-token synthetic corpus)
// -----------------------------------------------------------------------

fn synthetic_coding_trace(seed: u64, len: usize) -> Vec<u32> {
    let patterns: [&[u32]; 6] = [
        &[
            11, 42, 7, 105, 22, 9, 9, 105, 31, 64, 19, 9, 105, 33, 12, 9, 9, 88, 42, 7,
        ],
        &[
            204, 17, 17, 91, 13, 66, 13, 66, 205, 17, 17, 92, 13, 67, 13, 67, 13, 66,
        ],
        &[
            5, 5, 120, 33, 77, 19, 9, 120, 34, 78, 20, 9, 120, 35, 79, 21, 9, 120, 36, 80,
        ],
        &[
            301, 44, 3, 301, 44, 4, 301, 44, 5, 301, 45, 3, 301, 45, 4, 301, 45, 5,
        ],
        &[
            90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 190, 191, 192, 193, 194, 195, 196, 197,
            198, 199, 200,
        ],
        &[
            12, 34, 56, 78, 101, 202, 303, 12, 34, 56, 79, 102, 203, 304, 12, 34, 56, 80, 103, 204,
            305,
        ],
    ];
    let mut rng = SplitMix64::new(seed);
    let mut trace = Vec::with_capacity(len + 64);
    while trace.len() < len {
        let idx = (rng.next_u64() as usize) % patterns.len();
        trace.extend_from_slice(patterns[idx]);
    }
    trace.truncate(len);
    trace
}

#[test]
fn bench_suffix_automaton_lookup_under_200us() {
    let corpus_len = 32_768usize;
    let iterations = 2_000usize;
    let trace = synthetic_coding_trace(0xC0D1_6867_0000_0009, corpus_len + 1 + iterations);
    let mut sam = IncrementalSuffixAutomaton::new(SuffixAutomatonConfig::default());
    for &token in &trace[..corpus_len] {
        sam.extend(token);
    }
    // One warmup incremental extend absorbs the deterministic history compaction
    // outside the measured lookup window.
    sam.extend(trace[corpus_len]);
    assert!(sam.history_len() <= sam.config().max_history_tokens);

    let mut recent: Vec<u32> = trace[corpus_len - 32..corpus_len].to_vec();
    let mut latencies_us = Vec::with_capacity(iterations);
    for i in 0..iterations {
        let start = Instant::now();
        let proposal = sam.propose(&recent, 8);
        let next_token = trace[corpus_len + 1 + i];
        sam.extend(next_token);
        let elapsed_us = start.elapsed().as_secs_f64() * 1e6;
        latencies_us.push(elapsed_us);
        let _ = proposal;
        recent.push(next_token);
        if recent.len() > 32 {
            recent.drain(0..recent.len() - 32);
        }
    }
    latencies_us.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        let idx = (((latencies_us.len() - 1) as f64) * p).round() as usize;
        latencies_us[idx.min(latencies_us.len() - 1)]
    };
    let p50 = pct(0.50);
    let p95 = pct(0.95);
    let p99 = pct(0.99);
    let max = *latencies_us.last().expect("non-empty latencies");
    println!(
        "SAM lookup latency (32k corpus, {iterations} extend+propose): p50={p50:.2}us p95={p95:.2}us p99={p99:.2}us max={max:.2}us"
    );
    assert!(sam.lookups() >= iterations as u64);
    let threshold_us = if cfg!(debug_assertions) {
        5_000.0
    } else {
        200.0
    };
    assert!(
        p99 < threshold_us,
        "SAM lookup p99 {p99:.2}us exceeded {threshold_us:.2}us"
    );
}

#[test]
fn gdn_block_parallel_sparse_q_regression() {
    // Verifier counterexample: S=[0, 1]^T, q=[1, 0], k=[1, 1], decay=beta=1, v=[0].
    // Autoregressive output is -1.0; skipping qi==0 dropped (P^T q)[1] and yielded 0.0.
    let mut s_ref = GdnState::from_data(1, 2, 1, vec![0.0, 1.0]);
    let s_par = s_ref.clone();
    let step = GdnStepInputs::new(
        1,
        2,
        1,
        vec![1.0, 0.0],
        vec![1.0, 1.0],
        vec![0.0],
        vec![1.0],
        vec![1.0],
    );
    let y_ref = s_ref.step_autoregressive(&step);
    let par = s_par.verify_block_parallel(std::slice::from_ref(&step), 1);
    assert_eq!(par.state_writes, 0);
    assert!((y_ref[0] - (-1.0)).abs() < 1e-6, "got y_ref={}", y_ref[0]);
    assert!(
        (par.outputs[0][0] - y_ref[0]).abs() < 1e-6,
        "got par={} vs ref={}",
        par.outputs[0][0],
        y_ref[0]
    );
}
