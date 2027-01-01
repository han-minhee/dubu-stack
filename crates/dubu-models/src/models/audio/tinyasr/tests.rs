use super::*;
use crate::models::audio::KaldiFbankExtractor;

#[test]
fn tinyasr_config_zipformer_and_zapformer_forward() {
    let prod = TinyAsrConfig::zipformer_en_ru_uk();
    prod.validate().unwrap();
    assert_eq!(prod.encoder_dim, vec![192, 256, 384, 512, 384, 256]);
    assert_eq!(prod.downsampling_factor, vec![1, 2, 4, 8, 4, 2]);
    assert_eq!(prod.vocab_size, 3104);

    for arch in [TinyAsrArch::Zipformer2, TinyAsrArch::ZapformerV10] {
        let cfg = TinyAsrConfig::tiny_for_test(arch);
        let enc = TinyAsrEncoder::new_synthetic(cfg.clone(), 123);
        let dec = TinyAsrDecoder::new_synthetic(cfg.clone(), 456);
        let fbank: Vec<f32> = (0..6 * cfg.n_mels)
            .map(|i| (i as f32 * 0.11).sin() * 0.5)
            .collect();
        let out = enc.forward(&fbank, 6).unwrap();
        let enc_d = *cfg.encoder_dim.last().unwrap();
        assert_eq!(out.len(), 6 * enc_d);
        assert!(out.iter().all(|v| v.is_finite()));

        let g = greedy_transducer(&dec, &out, 6, 0.01);
        let b = beam_search_transducer(&dec, &out, 6, 4, 0.01);
        assert!((0.0..=1.0).contains(&g.eou_prob));
        assert!((0.0..=1.0).contains(&b.eou_prob));

        let mut stream = TinyAsrStream::new(&enc, &dec);
        let _c1 = stream
            .push_fbank_chunk(&fbank[..3 * cfg.n_mels], 3)
            .unwrap();
        let _c2 = stream
            .push_fbank_chunk(&fbank[3 * cfg.n_mels..], 3)
            .unwrap();
    }
}

#[test]
fn tinyasr_int4_simd_matches_reference_quantized_matmul() {
    let rows = 17usize;
    let cols = 70usize;
    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (i as f32 * 0.17).sin() * 0.8)
        .collect();
    let x: Vec<f32> = (0..3 * cols).map(|i| (i as f32 * 0.09).cos()).collect();
    let q = quantize_int4_blockwise(&w_f32, rows, cols, 32);
    let y = int4_gemm_simd(&x, &q, 3);
    assert_eq!(y.len(), 3 * rows);

    // Compare against naive FP32 reference matrix product (INT4 quantization bound).
    for b in 0..3 {
        for r in 0..rows {
            let mut exact = 0.0f32;
            for c in 0..cols {
                exact += x[b * cols + c] * w_f32[r * cols + c];
            }
            assert!(
                (y[b * rows + r] - exact).abs() < 1.5,
                "INT4 err too large at ({b},{r}): {} vs {exact}",
                y[b * rows + r]
            );
        }
    }
}

#[test]
fn tinyasr_tzf_header_and_kaldi_fbank_smoke() {
    let mut raw = b"TZF3".to_vec();
    raw.extend_from_slice(&42u32.to_le_bytes());
    raw.extend_from_slice(&[0u8; 16]);
    let rep = inspect_tinyasr_tzf(&raw).unwrap();
    assert_eq!(rep.magic, "TZF3");
    assert_eq!(rep.version, 3);
    assert_eq!(rep.tensor_count_hint, 42);

    let fbank = KaldiFbankExtractor::default();
    let pcm: Vec<f32> = (0..3200).map(|i| (i as f32 * 0.08).sin() * 0.3).collect();
    let feats = fbank.extract(&pcm);
    assert!(!feats.is_empty());
    assert_eq!(feats.len() % 80, 0);
    assert!(feats.iter().all(|v| v.is_finite()));
}

#[test]
fn tinyasr_gzip_stored_block_roundtrip() {
    // Valid RFC 1952 gzip wrapping stored DEFLATE payload b"TZF3\x01\x00\x00\x00TEST"
    let payload = b"TZF3\x01\x00\x00\x00TEST";
    let mut gz = vec![0x1F, 0x8B, 0x08, 0x00, 0, 0, 0, 0, 0, 0xFF];
    // Stored final block
    gz.push(0x01);
    let len = payload.len() as u16;
    gz.extend_from_slice(&len.to_le_bytes());
    gz.extend_from_slice(&(!len).to_le_bytes());
    gz.extend_from_slice(payload);
    // Compute IEEE CRC32
    let mut crc = !0u32;
    for &b in payload {
        crc ^= b as u32;
        for _ in 0..8 {
            let m = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & m);
        }
    }
    gz.extend_from_slice(&(!crc).to_le_bytes());
    gz.extend_from_slice(&(payload.len() as u32).to_le_bytes());

    let rep = inspect_tinyasr_tzf_gz(&gz).unwrap();
    assert_eq!(rep.magic, "TZF3");
    assert_eq!(rep.tensor_count_hint, 1);
    assert_eq!(rep.total_bytes, payload.len());
}
