use super::basis::*;
use super::delta::*;
use super::*;

fn lcg_sequence(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = splitmix64(state);
        let unit = (state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        out.push(unit * 2.0 - 1.0);
    }
    out
}

fn low_rank_pre_rope_keys(seq_len: usize, dim: usize, signal_rank: usize) -> Vec<f32> {
    // Deterministic orthonormal-ish subspace columns.
    let mut columns: Vec<Vec<f32>> = Vec::with_capacity(signal_rank);
    for c in 0..signal_rank {
        let mut v = lcg_sequence(0xA11C_E123 + c as u64 * 977, dim);
        orthonormalize_against(&mut v, &columns);
        normalize(&mut v);
        columns.push(v);
    }
    let noise = lcg_sequence(0xD00D_5EED, seq_len * dim);
    let mut keys = vec![0.0f32; seq_len * dim];
    let mut state = 0xBEEF_CAFE_1234u64;
    for t in 0..seq_len {
        state = splitmix64(state);
        let base = t * dim;
        for j in 0..dim {
            let mut sum = 0.0f32;
            for (c, col) in columns.iter().enumerate() {
                // Smooth token-varying coefficients with periodic sign flips.
                let phase = (t as f32 * (0.031 + c as f32 * 0.017)).sin()
                    + 0.25 * ((t as f32 * 0.007 * (c + 1) as f32).cos());
                sum += phase * col[j];
            }
            keys[base + j] = sum + 0.004 * noise[base + j];
        }
    }
    keys
}

#[test]
fn shadowkv_config_bounds_and_outlier_validation() {
    let default = ShadowKvConfig::default();
    assert_eq!(default.head_dim, 128);
    assert_eq!(default.rank, 16);
    assert_eq!(default.chunk_size, 64);
    assert!((default.outlier_fraction - 0.0025).abs() < 1e-7);
    assert!(ShadowKvConfig::new(128, 16, 64, 0.0025).is_ok());
    assert!(ShadowKvConfig::new(128, 16, 64, 0.001).is_err());
    assert!(ShadowKvConfig::new(128, 16, 64, 0.004).is_err());
    assert!(ShadowKvConfig::new(128, 16, 64, f32::NAN).is_err());
    assert!(ShadowKvConfig::new(0, 1, 8, 0.0025).is_err());
    assert!(ShadowKvConfig::new(128, 0, 8, 0.0025).is_err());
    assert!(ShadowKvConfig::new(128, 129, 8, 0.0025).is_err());
    assert!(ShadowKvConfig::new(128, 16, 0, 0.0025).is_err());
}

#[test]
fn shadowkv_pre_rope_low_rank_compression_gt_6x() {
    let cfg = ShadowKvConfig::new(128, 16, 64, 0.0025).unwrap();
    let seq_len = 2048usize;
    let dim = cfg.head_dim;
    let keys = low_rank_pre_rope_keys(seq_len, dim, 12);
    let values = lcg_sequence(0x5151_2323, seq_len * dim);

    let mut cache = ShadowKvCache::new(cfg).unwrap();
    let basis = cache.compress_keys(&keys, seq_len).unwrap().clone();
    assert_eq!(basis.dim(), 128);
    assert_eq!(basis.rank(), 16);
    assert!(
        basis.orthonormality_error() < 5.0e-3,
        "basis orthonormality error {}",
        basis.orthonormality_error()
    );

    let retention = cache.retain_outliers(&values, seq_len).unwrap();
    assert_eq!(retention.retained_count, 655); // round(2048 * 128 * 0.0025)
    assert_eq!(retention.byte_overhead, 655 * OUTLIER_ENTRY_BYTES);
    assert!(retention.retained_fraction >= 0.002 && retention.retained_fraction <= 0.003);
    assert_eq!(cache.outliers().len(), 655);
    // Sparse list is sorted by (token_idx, chan_idx).
    for pair in cache.outliers().windows(2) {
        let prev = (u64::from(pair[0].token_idx), u64::from(pair[0].chan_idx));
        let next = (u64::from(pair[1].token_idx), u64::from(pair[1].chan_idx));
        assert!(prev < next);
    }

    let cosine = cache.mean_key_cosine(&keys, seq_len).unwrap();
    assert!(cosine >= 0.98, "ShadowKV key cosine {cosine} < 0.98");

    let ratio = cache.compression_ratio();
    assert!(ratio > 6.0, "ShadowKV ratio {ratio} not > 6x");
    let stats = cache.stats();
    assert_eq!(stats.basis_bytes, 128 * 16 * 2);
    assert_eq!(stats.coord_bytes, seq_len * 16);
    assert_eq!(
        cache.coords_q_capacity(),
        stats.coord_bytes,
        "coords_q must allocate seq_len * rank bytes, never seq_len * head_dim"
    );
    assert_eq!(stats.scale_bytes, seq_len * 2);
    assert_eq!(stats.outlier_bytes, 655 * OUTLIER_ENTRY_BYTES);
    assert_eq!(stats.landmark_bytes, 32 * (128 * 4 + LANDMARK_META_BYTES));
    assert_eq!(
        stats.compressed_bytes,
        stats.basis_bytes
            + stats.coord_bytes
            + stats.scale_bytes
            + stats.outlier_bytes
            + stats.landmark_bytes
    );
    assert_eq!(stats.raw_f16_kv_bytes, seq_len * dim * 2 * 2);
    assert!((stats.compression_ratio() - ratio).abs() < 1e-12);
    assert_eq!(stats.outlier_count, 655);
    assert!((stats.outlier_fraction_retained - 655.0 / (2048.0 * 128.0)).abs() < 1e-12);
    assert!(cache.select_top_chunks(&[0.0f32; 4], 2).is_empty());
    assert!(cache.retain_outliers(&vec![0.0f32; 128], 1).is_err());
    let mut empty_k =
        ShadowKvCache::new(ShadowKvConfig::new(128, 16, 64, 0.0025).unwrap()).unwrap();
    assert!(empty_k.retain_outliers(&vec![0.0f32; 128], 1).is_err());
    println!(
        "ShadowKV: ratio={ratio:.2}x, key_cosine={cosine:.5}, outliers={} ({:.4}%), \
         compressed_bytes={}, raw_bytes={}",
        retention.retained_count,
        retention.retained_fraction * 100.0,
        stats.compressed_bytes,
        stats.raw_f16_kv_bytes
    );
}

#[test]
fn shadowkv_handles_zero_and_rank_deficient_keys() {
    let cfg = ShadowKvConfig::new(32, 8, 16, 0.0025).unwrap();
    let seq_len = 64usize;
    // Zero keys: basis stays orthonormal and reconstruction is exact zero without NaN.
    let zeros = vec![0.0f32; seq_len * cfg.head_dim];
    let mut cache = ShadowKvCache::from_keys(cfg, &zeros, seq_len).unwrap();
    let basis = cache.basis().unwrap();
    assert!(basis.orthonormality_error() < 1.0e-3);
    let cosine = cache.mean_key_cosine(&zeros, seq_len).unwrap();
    assert!((cosine - 1.0).abs() < 1e-9);
    for t in 0..seq_len {
        let hat = cache.reconstruct_key(t).unwrap();
        assert!(hat.iter().all(|v| *v == 0.0));
    }
    let mut v = lcg_sequence(7, seq_len * cfg.head_dim);
    for (i, x) in v.iter_mut().enumerate() {
        *x = (i as f32 * 0.001).sin();
    }
    let ret = cache.retain_outliers(&v, seq_len).unwrap();
    assert!(ret.retained_count > 0);
    assert_eq!(cache.stats().compressed_bytes, cache.compressed_bytes());

    // Rank-deficient keys: only 2 signal dimensions for an 8-column basis.
    let dim = cfg.head_dim;
    let mut c0 = vec![0.0f32; dim];
    let mut c1 = vec![0.0f32; dim];
    for i in 0..dim {
        c0[i] = (i as f32 * 0.31).cos();
        c1[i] = (i as f32 * 0.17).sin();
    }
    let mut keys = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        let a = ((t as f32) * 0.11).sin();
        let b = ((t as f32) * 0.07).cos();
        for i in 0..dim {
            keys.push(a * c0[i] + b * c1[i]);
        }
    }
    let mut cache2 = ShadowKvCache::from_keys(cfg, &keys, seq_len).unwrap();
    assert!(cache2.basis().unwrap().orthonormality_error() < 1.0e-3);
    let cosine2 = cache2.mean_key_cosine(&keys, seq_len).unwrap();
    assert!(cosine2 >= 0.995, "rank-deficient cosine {cosine2}");
    let ret2 = cache2.retain_outliers(&v, seq_len).unwrap();
    assert_eq!(ret2.retained_count, 5); // round(64 * 32 * 0.0025) = round(5.12)
    assert!((ret2.retained_fraction - 5.0 / (64.0 * 32.0)).abs() < 1e-12);
}

#[test]
fn shadowkv_landmark_scoring_and_hit_rate() {
    let cfg = ShadowKvConfig::new(64, 8, 32, 0.0025).unwrap();
    let dim = cfg.head_dim;
    let n_chunks = 16usize;
    let chunk_size = cfg.chunk_size;
    let seq_len = n_chunks * chunk_size;
    // Each chunk has a coherent random direction; query matches chunk 3 strongly.
    let mut keys = vec![0.0f32; seq_len * dim];
    let dirs: Vec<Vec<f32>> = (0..n_chunks)
        .map(|c| {
            let mut v = lcg_sequence(0xCAFE_0000 + c as u64 * 131, dim);
            normalize(&mut v);
            v
        })
        .collect();
    for (chunk, dir) in dirs.iter().enumerate() {
        for local in 0..chunk_size {
            let t = chunk * chunk_size + local;
            let jitter = lcg_sequence(0x7777 + (t as u64) * 17, dim);
            for (i, slot) in keys[t * dim..(t + 1) * dim].iter_mut().enumerate() {
                *slot = dir[i] + 0.05 * jitter[i];
            }
        }
    }
    let mut cache = ShadowKvCache::from_keys(cfg, &keys, seq_len).unwrap();
    assert_eq!(cache.landmarks().len(), n_chunks);
    assert_eq!(cache.landmarks()[0].start_token, 0);
    assert_eq!(cache.landmarks()[0].token_count, chunk_size);

    let mut query = dirs[3].clone();
    for (i, q) in query.iter_mut().enumerate() {
        *q += 0.02 * (i as f32 * 0.3).sin();
    }
    let selected = cache.select_top_chunks(&query, 4);
    assert_eq!(selected.len(), 4);
    assert_eq!(selected[0], 3);
    assert_eq!(cache.landmark_lookups(), 1);

    // Oracle top-4 chunks by max token cosine against the query (real token attention proxy).
    let mut chunk_scores: Vec<(usize, f64)> = (0..n_chunks)
        .map(|chunk| {
            let best = (0..chunk_size)
                .map(|local| {
                    let t = chunk * chunk_size + local;
                    cosine_similarity_norm(&query, &keys[t * dim..(t + 1) * dim])
                })
                .fold(f64::NEG_INFINITY, f64::max);
            (chunk, best)
        })
        .collect();
    chunk_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let oracle: Vec<usize> = chunk_scores.into_iter().take(4).map(|(c, _)| c).collect();
    let overlap = cache.record_oracle_overlap(&selected, &oracle);
    assert!(overlap >= 0.75, "overlap {overlap} too low");
    assert!(cache.hit_rate() >= 0.75, "hit rate {}", cache.hit_rate());

    // Second lookup with a query matching another chunk accumulates telemetry honestly.
    let query2 = dirs[11].clone();
    let selected2 = cache.select_top_chunks(&query2, 4);
    assert_eq!(selected2[0], 11);
    let oracle2 = vec![11usize, 12, 10, 13];
    let _ = cache.record_oracle_overlap(&selected2, &oracle2);
    let stats = cache.stats();
    assert_eq!(stats.landmark_lookups, 2);
    assert!(stats.landmark_selected_total == 8);
    assert!(stats.landmark_hits >= 6);
    let expected_hit_rate = stats.landmark_hits as f64 / 8.0;
    assert!((cache.hit_rate() - expected_hit_rate).abs() < 1e-12);
    println!(
        "ShadowKV landmarks: lookups={}, hits={}, hit_rate={:.3}, overlap={:.3}",
        stats.landmark_lookups,
        stats.landmark_hits,
        cache.hit_rate(),
        overlap
    );
}

fn smooth_kv(seq_len: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
    let mut keys = Vec::with_capacity(seq_len * dim);
    let mut values = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        for c in 0..dim {
            let tf = t as f32;
            let cf = c as f32;
            keys.push((tf * 0.05 + cf * 0.11).sin() + 0.03 * (tf * 0.37 - cf * 0.19).cos());
            values.push(0.7 * (tf * 0.04 + cf * 0.09).cos() + 0.02 * (tf * 0.23 + cf).sin());
        }
    }
    (keys, values)
}

#[test]
fn deltakv_4bit_residuals_full_channel_and_metrics() {
    let cfg = DeltaKvConfig::new(128, 16, 32, ReferencePrecision::F16).unwrap();
    let seq_len = 1024usize;
    let dim = cfg.head_dim;
    let (keys, values) = smooth_kv(seq_len, dim);
    let mut cache = DeltaKvCache::new(cfg).unwrap();
    let stats = cache.compress(&keys, &values, seq_len).unwrap();

    assert_eq!(stats.raw_bytes, seq_len * dim * 2 * 2);
    assert_eq!(stats.reference_tokens, seq_len.div_ceil(16));
    assert_eq!(stats.packed_tokens, seq_len - stats.reference_tokens);
    assert_eq!(stats.v_channels_retained, dim);
    assert_eq!(stats.head_dim, dim);

    let n_windows = seq_len.div_ceil(16);
    let n_res_tokens = seq_len - n_windows;
    let row_bytes = dim.div_ceil(2);
    let expected_ref_bytes = n_windows * 2 * dim * 2;
    let expected_delta_bytes = n_res_tokens * 2 * row_bytes;
    let expected_scale_bytes = n_res_tokens * 2 * dim.div_ceil(32) * 4;
    assert_eq!(stats.reference_bytes, expected_ref_bytes);
    assert_eq!(stats.delta_bytes, expected_delta_bytes);
    assert_eq!(stats.scale_bytes, expected_scale_bytes);
    assert_eq!(
        stats.compressed_bytes,
        expected_ref_bytes + expected_delta_bytes + expected_scale_bytes
    );
    assert!((stats.compression_ratio - 2.8).abs() < 0.05);
    assert!(
        stats.key_cosine_sim > 0.98,
        "key cos {}",
        stats.key_cosine_sim
    );
    assert!(
        stats.val_cosine_sim > 0.98,
        "val cos {}",
        stats.val_cosine_sim
    );
    assert!(stats.key_rmse < 0.05);
    assert!(stats.val_rmse < 0.05);

    let (k_hat, v_hat) = cache.dequantize();
    assert_eq!(k_hat.len(), seq_len * dim);
    assert_eq!(v_hat.len(), seq_len * dim);
    for t in 0..seq_len {
        let (kt, vt) = cache.reconstruct_token(t).unwrap();
        assert_eq!(kt.len(), dim);
        assert_eq!(vt.len(), dim);
        assert_eq!(vt.len(), stats.v_channels_retained);
    }
    println!(
        "DeltaKV: ratio={:.3}x, key_rmse={:.5}, val_rmse={:.5}, \
         key_cos={:.5}, val_cos={:.5}, max_err_k={:.5}, max_err_v={:.5}, \
         v_channels={}, compressed={}B",
        stats.compression_ratio,
        stats.key_rmse,
        stats.val_rmse,
        stats.key_cosine_sim,
        stats.val_cosine_sim,
        stats.max_abs_err_k,
        stats.max_abs_err_v,
        stats.v_channels_retained,
        stats.compressed_bytes
    );
}

#[test]
fn deltakv_edge_cases_zero_odd_stride1_empty_and_zero_residual() {
    // head_dim == 0
    let cfg0 = DeltaKvConfig::new(0, 4, 8, ReferencePrecision::F16).unwrap();
    let mut cache0 = DeltaKvCache::new(cfg0).unwrap();
    let stats0 = cache0.compress(&[], &[], 3).unwrap();
    assert_eq!(stats0.compressed_bytes, 0);
    assert_eq!(stats0.v_channels_retained, 0);
    assert_eq!(stats0.raw_bytes, 0);
    assert_eq!(stats0.compression_ratio, 1.0);
    let (k0, v0) = cache0.dequantize();
    assert!(k0.is_empty() && v0.is_empty());
    assert!(!stats0.key_rmse.is_nan());
    assert_eq!(stats0.key_rmse, 0.0);

    // odd head_dim and odd group size -> exact packed row bytes, no high-nibble leakage
    let cfg_odd = DeltaKvConfig::new(7, 4, 3, ReferencePrecision::F16).unwrap();
    let dim = 7usize;
    let seq_len = 10usize;
    let mut keys = Vec::with_capacity(seq_len * dim);
    let mut values = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        for c in 0..dim {
            keys.push((t as f32 * 0.7 + c as f32 * 0.4).sin());
            values.push((t as f32 * 0.2 - c as f32 * 0.9).cos());
        }
    }
    let mut cache_odd = DeltaKvCache::new(cfg_odd).unwrap();
    let stats_odd = cache_odd.compress(&keys, &values, seq_len).unwrap();
    assert_eq!(stats_odd.v_channels_retained, dim);
    assert_eq!(stats_odd.reference_tokens, seq_len.div_ceil(4));
    let row_bytes = dim.div_ceil(2);
    assert_eq!(row_bytes, 4);
    for block in cache_odd.blocks() {
        assert_eq!(
            block.packed_delta_k.len(),
            (block.token_count - 1) * row_bytes
        );
        assert_eq!(
            block.packed_delta_v.len(),
            (block.token_count - 1) * row_bytes
        );
    }
    let (k_hat, v_hat) = cache_odd.dequantize();
    assert_eq!(k_hat.len(), seq_len * dim);
    for t in 0..seq_len {
        let (kt, vt) = cache_odd.reconstruct_token(t).unwrap();
        assert_eq!(kt.len(), dim);
        assert_eq!(vt.len(), dim);
        assert!(kt.iter().chain(vt.iter()).all(|x| x.is_finite()));
    }
    let _ = (k_hat, v_hat);

    // stride == 1: every token is a full reference, zero residual bytes.
    let cfg_s1 = DeltaKvConfig::new(8, 1, 4, ReferencePrecision::F32).unwrap();
    let mut cache_s1 = DeltaKvCache::new(cfg_s1).unwrap();
    let seq1 = 5usize;
    let keys1 = lcg_sequence(11, seq1 * 8);
    let values1 = lcg_sequence(22, seq1 * 8);
    let stats1 = cache_s1.compress(&keys1, &values1, seq1).unwrap();
    assert_eq!(stats1.reference_tokens, seq1);
    assert_eq!(stats1.packed_tokens, 0);
    assert_eq!(stats1.delta_bytes, 0);
    assert_eq!(stats1.scale_bytes, 0);
    assert_eq!(stats1.key_rmse, 0.0);
    assert_eq!(stats1.val_rmse, 0.0);
    assert_eq!(stats1.key_cosine_sim, 1.0);
    let (k1, v1) = cache_s1.dequantize();
    assert_eq!(k1, keys1);
    assert_eq!(v1, values1);

    // zero residual vector: identical window values -> scale == 0, exact zero reconstruction.
    let cfg_z = DeltaKvConfig::new(6, 4, 4, ReferencePrecision::F16).unwrap();
    let mut cache_z = DeltaKvCache::new(cfg_z).unwrap();
    let seq_z = 8usize;
    let row = [0.25f32, -0.5, 1.0, 0.0, -0.125, 0.75];
    let mut kz = Vec::new();
    let mut vz = Vec::new();
    for _ in 0..seq_z {
        kz.extend_from_slice(&row);
        vz.extend_from_slice(&row);
    }
    let stats_z = cache_z.compress(&kz, &vz, seq_z).unwrap();
    assert!(stats_z.delta_bytes > 0);
    for block in cache_z.blocks() {
        assert!(block.scales_k.iter().all(|s| *s == 0.0 && !s.is_nan()));
        assert!(block.scales_v.iter().all(|s| *s == 0.0 && !s.is_nan()));
    }
    let (kz_hat, vz_hat) = cache_z.dequantize();
    assert!(kz_hat.iter().chain(vz_hat.iter()).all(|x| x.is_finite()));
    // Residual quantization error is exactly zero; only f16 reference rounding remains.
    assert!(stats_z.key_rmse <= f16::from_f32(1.0).to_f32() * 1e-3 + 1e-3);

    // empty sequence
    let cfg_e = DeltaKvConfig::new(32, 8, 16, ReferencePrecision::F16).unwrap();
    let mut cache_e = DeltaKvCache::new(cfg_e).unwrap();
    let stats_e = cache_e.compress(&[], &[], 0).unwrap();
    assert_eq!(stats_e.seq_len, 0);
    assert_eq!(stats_e.compressed_bytes, 0);
    assert_eq!(stats_e.raw_bytes, 0);
    assert_eq!(stats_e.compression_ratio, 1.0);
    assert_eq!(stats_e.v_channels_retained, 32);
    assert_eq!(stats_e.key_rmse, 0.0);
    assert_eq!(stats_e.val_rmse, 0.0);
    assert_eq!(stats_e.key_cosine_sim, 1.0);
    assert_eq!(stats_e.val_cosine_sim, 1.0);
    let (ke, ve) = cache_e.dequantize();
    assert!(ke.is_empty() && ve.is_empty());

    // invalid configs / inputs
    assert!(DeltaKvConfig::new(8, 0, 4, ReferencePrecision::F16).is_err());
    assert!(DeltaKvConfig::new(8, 4, 0, ReferencePrecision::F16).is_err());
    let mut cache_bad = DeltaKvCache::new(DeltaKvConfig::default()).unwrap();
    assert!(cache_bad.compress(&[0.0; 3], &[0.0; 3], 1).is_err());
}

fn bench_low_rank_keys(seq_len: usize, dim: usize, signal_rank: usize) -> Vec<f32> {
    let mut columns: Vec<Vec<f32>> = Vec::with_capacity(signal_rank);
    for c in 0..signal_rank {
        let mut v = lcg_sequence(0xA11C_E123 + c as u64 * 977, dim);
        orthonormalize_against(&mut v, &columns);
        normalize(&mut v);
        columns.push(v);
    }
    let mut keys = vec![0.0f32; seq_len * dim];
    let mut phases = vec![0.0f32; signal_rank];
    let mut noise_state = 0xBEEF_CAFE_1234_5678u64;
    for t in 0..seq_len {
        let tf = t as f32;
        for (c, phase) in phases.iter_mut().enumerate() {
            // Slowly varying coefficients keep each 64-token chunk coherent so landmark
            // scoring is comparable against the token-level oracle.
            *phase = (tf * (0.0007 + c as f32 * 0.00031)).sin()
                + 0.25 * (tf * 0.00019 * (c + 1) as f32).cos();
        }
        for j in 0..dim {
            let mut sum = 0.0f32;
            for (c, col) in columns.iter().enumerate() {
                sum += phases[c] * col[j];
            }
            noise_state = splitmix64(noise_state ^ ((t * dim + j) as u64));
            let noise = ((noise_state >> 40) as f32 / ((1u32 << 24) - 1) as f32) * 2.0 - 1.0;
            keys[t * dim + j] = sum + 0.004 * noise;
        }
    }
    keys
}

fn bench_smooth_values(seq_len: usize, dim: usize) -> Vec<f32> {
    let mut values = Vec::with_capacity(seq_len * dim);
    for t in 0..seq_len {
        let tf = t as f32;
        for c in 0..dim {
            let cf = c as f32;
            values.push(0.7 * (tf * 0.04 + cf * 0.09).cos() + 0.02 * (tf * 0.23 + cf).sin());
        }
    }
    values
}

fn bench_oracle_top_chunks(
    keys: &[f32],
    seq_len: usize,
    dim: usize,
    chunk_size: usize,
    query: &[f32],
    top_m: usize,
) -> Vec<usize> {
    let n_chunks = seq_len.div_ceil(chunk_size);
    let mut scores: Vec<(usize, f64)> = (0..n_chunks)
        .map(|chunk| {
            let start = chunk * chunk_size;
            let end = (start + chunk_size).min(seq_len);
            let best = (start..end)
                .map(|t| cosine_similarity_norm(query, &keys[t * dim..(t + 1) * dim]))
                .fold(f64::NEG_INFINITY, f64::max);
            (chunk, best)
        })
        .collect();
    scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    scores.into_iter().take(top_m).map(|(c, _)| c).collect()
}

// Synthetic GDN recurrence used by the long-context benchmark.
const BG_HEADS: usize = 4;
const BG_KEY_DIM: usize = 8;
const BG_VAL_DIM: usize = 8;
const BG_DECAY: f32 = 0.999_999;
const BG_PASSKEY_STEP: u64 = 1024;
const BG_LCG_MUL: u64 = 6_364_136_223_846_793_005;
const BG_LCG_INC: u64 = 1_442_695_040_888_963_407;

fn bg_next_unit(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(BG_LCG_MUL).wrapping_add(BG_LCG_INC);
    let unit = (*state >> 40) as f32 / ((1u32 << 24) - 1) as f32;
    unit * 2.0 - 1.0
}

fn bg_step_key(step: u64) -> ([f32; BG_KEY_DIM], f32) {
    let mut key = [0.0f32; BG_KEY_DIM];
    if step == BG_PASSKEY_STEP {
        key[BG_KEY_DIM - 1] = 1.0;
        return (key, 1.0);
    }
    let mut norm_sq = 0.0f32;
    let mut rng = splitmix64(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for slot in key.iter_mut().take(BG_KEY_DIM - 1) {
        let raw = bg_next_unit(&mut rng);
        *slot = raw;
        norm_sq += raw * raw;
    }
    if norm_sq > 0.0 {
        let inv = 1.0 / norm_sq.sqrt();
        for slot in key.iter_mut().take(BG_KEY_DIM - 1) {
            *slot *= inv;
        }
    }
    (key, 0.25)
}

fn bg_step_values(step: u64) -> [f32; BG_HEADS * BG_VAL_DIM] {
    let mut values = [0.0f32; BG_HEADS * BG_VAL_DIM];
    if step == BG_PASSKEY_STEP {
        for head in 0..BG_HEADS {
            for val_row in 0..BG_VAL_DIM {
                values[head * BG_VAL_DIM + val_row] = if val_row == 3 { 1.0 } else { 0.1 };
            }
        }
        return values;
    }
    let (head_chunks, _) = values.as_mut_slice().as_chunks_mut::<BG_VAL_DIM>();
    for (head, head_slice) in head_chunks.iter_mut().enumerate() {
        let mut rng = splitmix64(
            step.wrapping_mul(0xA24B_AED4_963E_E407)
                .wrapping_add((head as u64 + 1).wrapping_mul(0x9FB2_1C65_1E98_DF25)),
        );
        for slot in head_slice.iter_mut() {
            *slot = 0.5 * bg_next_unit(&mut rng);
        }
    }
    values
}

fn bg_gdn_step(state: &mut [f32], step: u64) {
    let (key, beta) = bg_step_key(step);
    let values = bg_step_values(step);
    let (head_chunks, _) = state.as_chunks_mut::<{ BG_VAL_DIM * BG_KEY_DIM }>();
    for (head, head_slice) in head_chunks.iter_mut().enumerate() {
        let value_slice = &values[head * BG_VAL_DIM..(head + 1) * BG_VAL_DIM];
        let (rows, _) = head_slice.as_chunks_mut::<BG_KEY_DIM>();
        for (val_row, row) in rows.iter_mut().enumerate() {
            let mut pred = 0.0f32;
            for (rk, &kk) in row.iter().zip(key.iter()) {
                pred += *rk * kk;
            }
            let coeff = beta * (value_slice[val_row] - pred);
            for (rk, &kk) in row.iter_mut().zip(key.iter()) {
                *rk = BG_DECAY * *rk + coeff * kk;
            }
        }
    }
}

fn bg_final_query() -> [f32; BG_KEY_DIM] {
    let mut q = [0.0f32; BG_KEY_DIM];
    q[BG_KEY_DIM - 1] = 1.0;
    for (i, slot) in q.iter_mut().take(BG_KEY_DIM - 1).enumerate() {
        let bits = splitmix64(0x51A7_3C21u64.wrapping_add((i as u64 + 1) * 97));
        let unit = (bits >> 40) as f32 / ((1u32 << 24) - 1) as f32;
        *slot = 0.05 * (unit * 2.0 - 1.0);
    }
    q
}

fn bg_final_logits(state: &[f32]) -> Vec<f32> {
    let q = bg_final_query();
    let mut logits = Vec::with_capacity(BG_HEADS * BG_VAL_DIM);
    let (head_chunks, _) = state.as_chunks::<{ BG_VAL_DIM * BG_KEY_DIM }>();
    for head_slice in head_chunks {
        let (rows, _) = head_slice.as_slice().as_chunks::<BG_KEY_DIM>();
        for row in rows {
            let mut acc = 0.0f32;
            for (rk, &qk) in row.iter().zip(q.iter()) {
                acc += *rk * qk;
            }
            logits.push(acc);
        }
    }
    logits
}

fn bg_cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

/// End-to-end 32K/64K long-context KV compression, DeltaKV, and GDN checkpoint benchmark.
/// Run with: `cargo test --release -p dubu --lib --locked -- bench_long_context_32k_64k_kv_gdn --ignored --nocapture`
#[test]
#[ignore = "long-context release benchmark (32K/64K ShadowKV + DeltaKV + GDN ring)"]
fn bench_long_context_32k_64k_kv_gdn() {
    use crate::kv::gdn_checkpoint::{
        GDN_ROW_SCALE_BYTES, GdnCheckpointRing, GdnStateFormat, GdnStateStats, QuantizedGdnState,
    };
    use serde_json::{Map, Value, json};
    use std::sync::Arc;
    use std::time::Instant;

    const MAX_SEQ: usize = 65_536;
    const DIM: usize = 128;
    let seq_lens = [32_768usize, MAX_SEQ];

    let keys_all = bench_low_rank_keys(MAX_SEQ, DIM, 12);
    let values_all = bench_smooth_values(MAX_SEQ, DIM);

    let mut root = Map::new();
    root.insert("seq_lens".into(), json!(seq_lens));

    // --- ShadowKV ---
    let mut shadow_out = Map::new();
    for &len in &seq_lens {
        let keys = &keys_all[..len * DIM];
        let values = &values_all[..len * DIM];
        let cfg = ShadowKvConfig::new(DIM, 16, 64, 0.0025).unwrap();
        let t0 = Instant::now();
        let mut cache = ShadowKvCache::new(cfg).unwrap();
        let basis = cache.compress_keys(keys, len).unwrap().clone();
        let retention = cache.retain_outliers(values, len).unwrap();
        let compress_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(basis.dim(), DIM);
        assert_eq!(basis.rank(), 16);
        assert!(
            basis.orthonormality_error() < 5.0e-3,
            "ShadowKV basis orthonormality {}",
            basis.orthonormality_error()
        );

        let t_rec = Instant::now();
        let reconstructed = cache.reconstruct_keys().unwrap();
        let reconstruct_ms = t_rec.elapsed().as_secs_f64() * 1e3;
        assert_eq!(reconstructed.len(), len * DIM);

        let key_cosine = cache.mean_key_cosine(keys, len).unwrap();
        assert!(key_cosine >= 0.95, "ShadowKV {len} key cosine {key_cosine}");
        let ratio = cache.compression_ratio();
        assert!(ratio > 6.0, "ShadowKV {len} ratio {ratio} not > 6x");
        let stats = cache.stats();
        assert_eq!(stats.compressed_bytes, cache.compressed_bytes());
        assert_eq!(
            cache.coords_q_capacity(),
            stats.coord_bytes,
            "ShadowKV {len} coords_q must be seq_len * rank bytes exactly"
        );
        assert_eq!(stats.raw_f16_kv_bytes, len * DIM * 2 * 2);
        assert_eq!(
            stats.compressed_bytes,
            stats.basis_bytes
                + stats.coord_bytes
                + stats.scale_bytes
                + stats.outlier_bytes
                + stats.landmark_bytes
        );
        let expected_outliers = ((len * DIM) as f64 * 0.0025f64).round() as usize;
        assert_eq!(retention.retained_count, expected_outliers);
        assert_eq!(stats.outlier_count, expected_outliers);

        let chunk_size = cfg.chunk_size;
        let mut selected_total = 0u64;
        let mut matched_total = 0u64;
        for q in 1..=4usize {
            let t = (len * q) / 5;
            let query = &keys[t * DIM..(t + 1) * DIM];
            let selected = cache.select_top_chunks(query, 4);
            let oracle = bench_oracle_top_chunks(keys, len, DIM, chunk_size, query, 4);
            let matched = selected
                .iter()
                .filter(|chunk| oracle.contains(chunk))
                .count();
            let overlap = cache.record_oracle_overlap(&selected, &oracle);
            assert!((overlap - matched as f64 / selected.len() as f64).abs() < 1e-12);
            selected_total += selected.len() as u64;
            matched_total += matched as u64;
        }
        let final_stats = cache.stats();
        let hit_rate = cache.hit_rate();
        assert!((hit_rate - matched_total as f64 / selected_total as f64).abs() < 1e-12);
        assert!((0.0..=1.0).contains(&hit_rate));
        assert_eq!(final_stats.landmark_lookups, 4);
        assert_eq!(final_stats.landmark_selected_total, selected_total);
        assert_eq!(final_stats.landmark_hits, matched_total);

        shadow_out.insert(
            len.to_string(),
            json!({
                "compressed_bytes": stats.compressed_bytes,
                "coord_bytes": stats.coord_bytes,
                "coords_q_capacity": cache.coords_q_capacity(),
                "basis_bytes": stats.basis_bytes,
                "scale_bytes": stats.scale_bytes,
                "outlier_bytes": stats.outlier_bytes,
                "landmark_bytes": stats.landmark_bytes,
                "raw_f16_kv_bytes": stats.raw_f16_kv_bytes,
                "compression_ratio": ratio,
                "key_cosine": key_cosine,
                "compress_ms": compress_ms,
                "reconstruct_ms": reconstruct_ms,
                "outlier_count": stats.outlier_count,
                "outlier_fraction": stats.outlier_fraction_retained,
                "landmark_lookups": final_stats.landmark_lookups,
                "landmark_hit_rate": hit_rate,
            }),
        );
    }
    root.insert("shadowkv".into(), Value::Object(shadow_out));

    // --- DeltaKV ---
    let mut delta_out = Map::new();
    for &len in &seq_lens {
        let keys = &keys_all[..len * DIM];
        let values = &values_all[..len * DIM];
        let cfg = DeltaKvConfig::new(DIM, 16, 32, ReferencePrecision::F16).unwrap();
        let t0 = Instant::now();
        let mut cache = DeltaKvCache::new(cfg).unwrap();
        let stats = cache.compress(keys, values, len).unwrap();
        let encode_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t_dec = Instant::now();
        let (k_hat, v_hat) = cache.dequantize();
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1e3;
        assert_eq!(k_hat.len(), len * DIM);
        assert_eq!(v_hat.len(), len * DIM);
        assert_eq!(stats.v_channels_retained, DIM);
        assert_eq!(stats.head_dim, DIM);
        assert_eq!(stats.raw_bytes, len * DIM * 2 * 2);

        let n_windows = len.div_ceil(16);
        let n_res_tokens = len - n_windows;
        let row_bytes = DIM.div_ceil(2);
        let expected_ref = n_windows * 2 * DIM * 2;
        let expected_delta = n_res_tokens * 2 * row_bytes;
        let expected_scale = n_res_tokens * 2 * DIM.div_ceil(32) * 4;
        assert_eq!(stats.reference_bytes, expected_ref);
        assert_eq!(stats.delta_bytes, expected_delta);
        assert_eq!(stats.scale_bytes, expected_scale);
        assert_eq!(
            stats.compressed_bytes,
            expected_ref + expected_delta + expected_scale
        );
        let expected_ratio = stats.raw_bytes as f64 / stats.compressed_bytes as f64;
        assert!((stats.compression_ratio - expected_ratio).abs() < 1e-12);
        assert!(stats.compression_ratio > 2.0);
        assert!(
            stats.key_cosine_sim > 0.98,
            "DeltaKV {len} key cosine {}",
            stats.key_cosine_sim
        );
        assert!(
            stats.val_cosine_sim > 0.98,
            "DeltaKV {len} val cosine {}",
            stats.val_cosine_sim
        );
        assert!(stats.key_rmse < 0.05 && stats.val_rmse < 0.05);
        let (kt, vt) = cache.reconstruct_token(len / 2).unwrap();
        assert_eq!(kt.len(), DIM);
        assert_eq!(vt.len(), DIM);

        delta_out.insert(
            len.to_string(),
            json!({
                "compressed_bytes": stats.compressed_bytes,
                "raw_bytes": stats.raw_bytes,
                "compression_ratio": stats.compression_ratio,
                "reference_bytes": stats.reference_bytes,
                "delta_bytes": stats.delta_bytes,
                "scale_bytes": stats.scale_bytes,
                "reference_tokens": stats.reference_tokens,
                "packed_tokens": stats.packed_tokens,
                "v_channels_retained": stats.v_channels_retained,
                "key_rmse": stats.key_rmse,
                "val_rmse": stats.val_rmse,
                "key_cosine": stats.key_cosine_sim,
                "val_cosine": stats.val_cosine_sim,
                "max_abs_err_k": stats.max_abs_err_k,
                "max_abs_err_v": stats.max_abs_err_v,
                "encode_ms": encode_ms,
                "decode_ms": decode_ms,
            }),
        );
    }
    root.insert("deltakv".into(), Value::Object(delta_out));

    // --- GDN Q8/FP8-E4M3 Checkpoint Ring ---
    const SNAPSHOT_INTERVAL: u64 = 4096;
    const RING_CAP: usize = 16;
    let state_len = BG_HEADS * BG_VAL_DIM * BG_KEY_DIM;
    let mut gdn_out = Map::new();
    for &len in &seq_lens {
        let mut baseline = vec![0.0f32; state_len];
        let mut q8_ring = GdnCheckpointRing::new(SNAPSHOT_INTERVAL, RING_CAP).unwrap();
        let mut fp8_ring = GdnCheckpointRing::new(SNAPSHOT_INTERVAL, RING_CAP).unwrap();
        for step in 0..len as u64 {
            bg_gdn_step(&mut baseline, step);
            let pos = step + 1;
            if pos % SNAPSHOT_INTERVAL == 0 {
                for (format, ring) in [
                    (GdnStateFormat::Q8, &mut q8_ring),
                    (GdnStateFormat::Fp8E4M3, &mut fp8_ring),
                ] {
                    let state = QuantizedGdnState::quantize_from_f32(
                        &baseline, BG_HEADS, BG_KEY_DIM, BG_VAL_DIM, format,
                    )
                    .unwrap();
                    let id = ring
                        .record_if_due(pos, Arc::new(state))
                        .unwrap()
                        .expect("snapshot due at interval boundary");
                    assert!(ring.verify_integrity(id).unwrap());
                }
            }
        }
        let baseline_logits = bg_final_logits(&baseline);
        let expected_snapshots = len / SNAPSHOT_INTERVAL as usize;
        assert_eq!(q8_ring.len(), expected_snapshots);
        assert_eq!(fp8_ring.len(), expected_snapshots);
        let expected_snapshot_bytes = state_len + BG_HEADS * BG_VAL_DIM * GDN_ROW_SCALE_BYTES;
        let expected_ring_bytes = expected_snapshots * expected_snapshot_bytes;

        let mut format_out = Map::new();
        for (label, ring) in [("q8", &q8_ring), ("fp8_e4m3", &fp8_ring)] {
            assert_eq!(ring.total_bytes(), expected_ring_bytes);
            for entry in ring.iter() {
                assert!(ring.verify_integrity(entry.epoch_id).unwrap());
            }
            let replay_from_pos = len as u64 - SNAPSHOT_INTERVAL;
            let entry = ring
                .latest_at_or_before(replay_from_pos)
                .expect("tail checkpoint available");
            assert_eq!(entry.token_pos, replay_from_pos);
            let t_replay = Instant::now();
            let mut replay = ring.replay_from_checkpoint(entry.epoch_id).unwrap();
            for step in entry.token_pos..len as u64 {
                bg_gdn_step(&mut replay, step);
            }
            let replay_ms = t_replay.elapsed().as_secs_f64() * 1e3;
            let cosine = bg_cosine(&baseline_logits, &bg_final_logits(&replay));
            assert!(
                cosine >= 0.999,
                "GDN {label} {len} replay cosine {cosine} < 0.999"
            );
            format_out.insert(
                label.into(),
                json!({
                    "ring_bytes": ring.total_bytes(),
                    "snapshot_bytes": expected_snapshot_bytes,
                    "snapshots": ring.len(),
                    "sha256_verified": true,
                    "replay_ms": replay_ms,
                    "replay_cosine": cosine,
                }),
            );
        }
        gdn_out.insert(len.to_string(), Value::Object(format_out));
    }

    let q8_b64 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Q8);
    let fp8_b64 = GdnStateStats::for_batch(64, 15, 32, 128, 128, GdnStateFormat::Fp8E4M3);
    assert_eq!(q8_b64.quantized_bytes, 519_045_120);
    assert_eq!(fp8_b64.quantized_bytes, 519_045_120);
    assert_eq!(q8_b64.fp32_bytes, 2_013_265_920);
    assert_eq!(q8_b64.fp16_bytes, 1_006_632_960);
    gdn_out.insert(
        "b64_projected".into(),
        json!({
            "layers": 15,
            "heads": 32,
            "key_dim": 128,
            "val_dim": 128,
            "q8_quantized_bytes": q8_b64.quantized_bytes,
            "fp8_quantized_bytes": fp8_b64.quantized_bytes,
            "fp32_bytes": q8_b64.fp32_bytes,
            "fp16_bytes": q8_b64.fp16_bytes,
            "ratio_vs_fp32": q8_b64.ratio_vs_fp32,
            "ratio_vs_fp16": q8_b64.ratio_vs_fp16,
        }),
    );
    root.insert("gdn".into(), Value::Object(gdn_out));

    println!("LONG_CTX_JSON={}", Value::Object(root));
}
