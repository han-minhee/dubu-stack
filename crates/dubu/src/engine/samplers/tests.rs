use super::*;
use crate::engine::LcgRng;
use crate::grammar::{GrammarSession, GrammarSpec, VocabMaskIndex};
use std::sync::Arc;

#[test]
fn logit_bias_and_penalties_match_expected_signs() {
    let mut logits = vec![2.0f32, -2.0, 1.0, 0.0];
    penalties::apply_logit_bias(&mut logits, &[(3, 5.0), (999, 1.0)]);
    assert_eq!(logits[3], 5.0);

    // Token 0 (positive) divides by rep_penalty; token 1 (negative) multiplies by rep_penalty.
    penalties::apply_penalties(&mut logits, &[0, 0, 1], 10, 2.0, 0.5, 0.25);
    assert!((logits[0] - (1.0 - 1.0 - 0.25)).abs() < 1e-5);
    assert!((logits[1] - (-4.0 - 0.5 - 0.25)).abs() < 1e-5);
    assert_eq!(logits[2], 1.0);
}

#[test]
fn dry_penalizes_repeated_ngram_and_respects_breakers() {
    let mut logits = vec![0.0f32; 16];
    let breakers = [99u32].into_iter().collect();
    // Sequence `1, 2, 3, 4` repeats tail `1, 2, 3`, so continuation `4` gets penalized.
    dry::apply_dry(
        &mut logits,
        &[1, 2, 3, 4, 1, 2, 3],
        1.0,
        2.0,
        2,
        -1,
        &breakers,
    );
    assert!(logits[4] < -1.9, "expected DRY penalty, got {}", logits[4]);
    assert_eq!(logits[5], 0.0);

    // With breaker inserted inside match, match length drops below allowed_length=2.
    let mut logits2 = vec![0.0f32; 16];
    dry::apply_dry(
        &mut logits2,
        &[1, 99, 3, 4, 1, 99, 3],
        1.0,
        2.0,
        2,
        -1,
        &breakers,
    );
    assert_eq!(logits2[4], 0.0);
}

#[test]
fn filters_min_p_typical_p_top_n_sigma_xtc_and_dynatemp() {
    // Top-N-Sigma drops distant outlier tail.
    let mut pairs = vec![(0, 10.0f32), (1, 9.5), (2, 0.0), (3, -10.0)];
    filters::apply_top_n_sigma(&mut pairs, 0.5);
    assert!(pairs.len() <= 2);
    assert_eq!(pairs[0].0, 0);

    // Min-P filters low-probability tail relative to top probability.
    let mut probs = vec![(0, 0.8f32), (1, 0.15), (2, 0.05)];
    filters::apply_min_p(&mut probs, 0.2);
    assert_eq!(probs, vec![(0, 0.8)]);

    // Typical-P retains tokens closest to entropy.
    let mut tprobs = vec![(0, 0.7f32), (1, 0.2), (2, 0.1)];
    filters::apply_typical_p(&mut tprobs, 0.6);
    assert!(!tprobs.is_empty());

    // XTC with probability=1.0 drops top choice while preserving lowest >= threshold.
    let mut xprobs = vec![(0, 0.5f32), (1, 0.3), (2, 0.2)];
    let mut rng = LcgRng::new(7);
    filters::apply_xtc(&mut xprobs, 1.0, 0.15, &mut rng);
    assert_eq!(xprobs, vec![(2, 0.2)]);

    // Dynatemp stays within [base - range, base + range].
    let eff = filters::effective_dynatemp(&[(0, 1.0), (1, 1.0), (2, 1.0)], 1.0, 0.5, 1.0);
    assert!((eff - 1.5).abs() < 1e-4);
}

#[test]
fn mirostat_v2_updates_mu_and_samples_valid_token() {
    let mut state = MirostatV2State::new(3.0);
    assert_eq!(state.mu, 6.0);
    let mut rng = LcgRng::new(99);
    let probs = vec![(0, 0.6f32), (1, 0.3), (2, 0.1)];
    let tok = mirostat::sample_mirostat_v2(&probs, 3.0, 0.2, &mut state, &mut rng);
    assert!(tok <= 2);
    assert!(state.mu.is_finite());
    assert_ne!(state.mu, 6.0);
}

#[test]
fn sampler_chain_applies_grammar_after_penalties_and_returns_raw_logprobs() {
    let tok_bytes = vec![b"{".to_vec(), b"a".to_vec(), b"b".to_vec()];
    let vocab = Arc::new(VocabMaskIndex::from_token_bytes(tok_bytes, &[]));
    let grammar = GrammarSession::new(&GrammarSpec::JsonObject, vocab, vec![]).unwrap();
    let params = SamplerParams {
        logit_bias: vec![(1, 100.0)],
        ..SamplerParams::default()
    };
    let mut chain = SamplerChain::new(params, 0.0, 0, 1.0);
    let mut rng = LcgRng::new(1);
    let raw = [0.0f32, 2.0, 1.0];
    let sampled = chain
        .sample(&raw, &[], &mut rng, Some(&grammar), true, 2)
        .unwrap();
    // Only token 0 (`{`) satisfies JsonObject despite huge bias on token 1 (`a`).
    assert_eq!(sampled.token_id, 0);
    assert_eq!(sampled.top_logprobs.len(), 2);
    // Raw top_logprob[0] must be token 1 (raw logit 2.0), untouched by grammar/bias.
    assert_eq!(sampled.top_logprobs[0].token_id, 1);
    assert!(sampled.logprob < sampled.top_logprobs[0].logprob);
}
