use super::*;
use crate::models::diffusion::teacache::{TeaCacheConfig, TeaCacheHostState};

#[test]
fn groova_music_config_and_msvae_match_upstream() {
    let cfg = GroovaMusicConfig::groova_base();
    cfg.validate().unwrap();
    assert_eq!(cfg.feat_dim, 64);
    assert_eq!(cfg.lm_hidden_size, 1536);
    assert_eq!(cfg.dit_num_layers, 16);
    assert_eq!(cfg.cond_history_patches, 4);
    assert_eq!(cfg.cond_free_layers, 5);

    let vcfg = MsvaeBigVganConfig::bigvgan_v2_48k_25hz();
    assert_eq!(vcfg.total_upsample(), 1920);
    assert_eq!(vcfg.sample_rate, 48_000);
    assert_eq!(vcfg.out_channels, 2);
}

#[test]
fn groova_producer_cfm_apg_teacache_and_msvae_smoke() {
    let cfg = GroovaMusicConfig::tiny_for_test();
    let prod = GroovaMusicProducer::new_synthetic(cfg.clone(), 11);
    let mut base_kv = vec![(Vec::new(), Vec::new()); cfg.lm_num_layers];
    let mut res_kv = vec![(Vec::new(), Vec::new()); cfg.residual_lm_num_layers];

    let (h, logits) = prod.step_text_token(5, &mut base_kv);
    assert_eq!(h.len(), cfg.lm_hidden_size);
    assert_eq!(logits.len(), cfg.lm_vocab_size);
    let feat = vec![0.1f32; cfg.feat_dim];
    let (dit_cond, stop_p) = prod.step_acoustic_cond(&h, &feat, &mut res_kv);
    assert_eq!(dit_cond.len(), cfg.dit_hidden_dim);
    assert!((0.0..=1.0).contains(&stop_p));

    let flow = GroovaFlowHead::new_synthetic(cfg.clone(), 22);
    let init_noise = vec![0.05f32; cfg.feat_dim];
    let mut tc = TeaCacheHostState::new(TeaCacheConfig::balanced());
    let patch = flow.sample_patch(
        &init_noise,
        &dit_cond,
        4,
        ApgConfig::default(),
        Some(&mut tc),
    );
    assert_eq!(patch.len(), cfg.feat_dim);
    assert!(patch.iter().all(|v| v.is_finite()));

    let vcfg = MsvaeBigVganConfig::tiny_for_test();
    let dec = MsvaeBigVganDecoder::new_synthetic(vcfg.clone(), 33);
    let lat: Vec<f32> = (0..vcfg.num_mels * 6)
        .map(|i| (i as f32 * 0.2).sin())
        .collect();
    let full = dec.decode(&lat, 6).unwrap();
    let chunked = dec.decode_chunked(&lat, 6, 3).unwrap();
    assert_eq!(full.len(), 2 * 6 * vcfg.total_upsample());
    assert_eq!(chunked.len(), full.len());
    assert!(full.iter().all(|v| v.is_finite()));
}

#[test]
fn groova_apg_scale_and_fsq_invariants() {
    let s = optimized_scale(&[2.0, 4.0], &[1.0, 2.0]);
    assert!((s - 2.0).abs() < 1e-5);
    let q = scalar_quantize_fsq(&[0.0, 10.0, -10.0], 8.0);
    assert!(q[0].abs() < 1e-6);
    assert!(q[1] <= 1.0 && q[2] >= -1.0);
}
