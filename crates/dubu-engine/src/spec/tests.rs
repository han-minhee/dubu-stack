use super::*;
use crate::engine::LcgRng;

#[test]
fn suffix_tree_proposes_from_self_and_global_corpus_and_evicts() {
    let mut tree = GlobalSuffixTree::new(SuffixConfig {
        min_match_len: 2,
        max_match_len: 6,
        max_draft: 4,
        max_corpus_tokens: 32,
        max_entries: 4,
        max_postings_per_key: 8,
    });

    // Global corpus hit.
    tree.insert_sequence(&[10, 20, 30, 40, 50, 60]);
    let prop = tree.propose(&[1, 2, 10, 20, 30], 4);
    assert_eq!(prop, vec![40, 50, 60]);

    // Self-history hit prefers longer match inside current context.
    let self_prop = tree.propose(&[5, 6, 7, 8, 9, 11, 5, 6, 7, 8], 4);
    assert_eq!(self_prop, vec![9, 11]);

    // Eviction enforces max_corpus_tokens.
    for i in 0..10u32 {
        tree.insert_sequence(&[i * 10 + 1, i * 10 + 2, i * 10 + 3, i * 10 + 4, i * 10 + 5]);
    }
    let st = tree.stats();
    assert!(st.corpus_tokens <= 32);
    assert!(st.corpus_sequences <= 4);
    assert!(st.proposals >= 2);
}

#[test]
fn suffix_tree_self_history_stops_before_matched_suffix() {
    let mut tree = GlobalSuffixTree::new(SuffixConfig {
        min_match_len: 2,
        max_match_len: 6,
        max_draft: 4,
        max_corpus_tokens: 32,
        max_entries: 4,
        max_postings_per_key: 8,
    });

    // Repeated 4-gram suffix: continuation after the earlier match at index 0 must stop at
    // the matched suffix start (index 6), not extend into the tail as [9, 11, 5, 6].
    let prop = tree.propose(&[5, 6, 7, 8, 9, 11, 5, 6, 7, 8], 4);
    assert_eq!(prop, vec![9, 11]);

    // A non-overlapping earlier occurrence still drafts the full horizon.
    let prop = tree.propose(&[1, 2, 3, 4, 9, 11, 12, 13, 5, 6, 1, 2, 3, 4], 4);
    assert_eq!(prop, vec![9, 11, 12, 13]);
}

#[test]
fn rejection_sampler_greedy_matches_exact_verify() {
    let res = SpeculativeRejectionSampler::verify_greedy(&[3, 4, 5], &[3, 4, 9, 1]);
    assert_eq!(res.accepted_tokens, vec![3, 4]);
    assert_eq!(res.accepted_count, 2);
    assert_eq!(res.bonus_or_resampled, 9);
    assert!(!res.all_accepted);

    let full = SpeculativeRejectionSampler::verify_greedy(&[3, 4], &[3, 4, 7]);
    assert!(full.all_accepted);
    assert_eq!(full.emitted_tokens(), vec![3, 4, 7]);
}

#[test]
fn rejection_sampler_preserves_target_distribution_statistically() {
    // Target p = [0.2, 0.5, 0.3], stochastic draft q = [0.6, 0.2, 0.2].
    let p = vec![0.2f32, 0.5, 0.3];
    let q = vec![0.6f32, 0.2, 0.2];
    let mut rng = LcgRng::new(0xDEAD_BEEF);
    let trials = 60_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let u = rng.next_f32();
        let draft = if u < q[0] {
            0
        } else if u < q[0] + q[1] {
            1
        } else {
            2
        };
        let res = SpeculativeRejectionSampler::verify_step(
            &[draft],
            Some(std::slice::from_ref(&q)),
            &[p.clone(), p.clone()],
            &mut rng,
        );
        let first_emitted = res.emitted_tokens()[0] as usize;
        counts[first_emitted] += 1;
    }

    for (tok, &target) in p.iter().enumerate() {
        let emp = counts[tok] as f32 / trials as f32;
        assert!(
            (emp - target).abs() < 0.015,
            "tok {tok}: empirical {emp:.4} diverged from target {target:.4}"
        );
    }
}

#[test]
fn rejection_sampler_deterministic_draft_preserves_target() {
    let p = vec![0.15f32, 0.55, 0.30];
    let mut rng = LcgRng::new(12345);
    let trials = 40_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let res =
            SpeculativeRejectionSampler::verify_step(&[0], None, &[p.clone(), p.clone()], &mut rng);
        counts[res.emitted_tokens()[0] as usize] += 1;
    }
    for (tok, &target) in p.iter().enumerate() {
        let emp = counts[tok] as f32 / trials as f32;
        assert!(
            (emp - target).abs() < 0.015,
            "det draft tok {tok}: empirical {emp:.4} diverged from target {target:.4}"
        );
    }
}

#[test]
fn softmax_filtered_probs_masks_neg_inf_and_normalizes() {
    let probs = softmax_filtered_probs(&[1.0, f32::NEG_INFINITY, 2.0, f32::NAN], 1.0, 0, 1.0);
    assert_eq!(probs[1], 0.0);
    assert_eq!(probs[3], 0.0);
    let sum: f32 = probs.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5);
    assert!(probs[2] > probs[0]);
}

#[test]
fn suffix_batcher_flag_defaults_off_and_reads_env() {
    assert!(!dubu_core::core::SpeculativeConfig::default().suffix_batcher());
    assert!(!dubu_core::core::SpeculativeConfig::default().is_suffix());
    if std::env::var_os("DUBU_SPEC_SUFFIX_BATCHER").is_none() {
        assert!(!suffix_batcher_requested(false));
    }
    assert!(suffix_batcher_requested(true));
}
