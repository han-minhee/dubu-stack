use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use dubu_core::{
    RowHotCache, SsdIoPool, UmaMemoryBudget, align_up, dequantize_q4_k_row, dequantize_q8_0_row,
    dequantize_uspq3_row, plan_coalesced_reads, quantize_q4_k_row, quantize_q8_0_row,
    quantize_u2_tmac_with_imatrix, quantize_u3_tmac_64_with_imatrix, quantize_u3_tmac_with_imatrix,
    quantize_uprog24_with_imatrix, quantize_uspq3,
};

#[test]
fn ssd_io_pool_survives_panic_storm_without_deadlock() {
    let pool = SsdIoPool::new(2);
    // Panic 4x the worker count; pool must stay alive and never deadlock `wait()`.
    for i in 0..8 {
        let handle = pool.spawn_job(move || -> usize {
            if i % 2 == 0 {
                panic!("simulated ssd io fault {i}");
            }
            i * 10
        });
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle.wait()));
        if i % 2 == 0 {
            assert!(res.is_err(), "expected panic propagation on job {i}");
        } else {
            assert_eq!(res.unwrap(), i * 10);
        }
    }
    // Workers must still be healthy after panics.
    let h = pool.spawn_job(|| 42usize);
    assert_eq!(h.wait(), 42);
}

#[test]
fn row_hot_cache_u32_max_no_false_hit_and_concurrent_stress() {
    let cache = Arc::new(RowHotCache::new(4096 * 64, 64, 1024));
    assert!(cache.is_enabled());

    let mut dst = [0xAAu8; 64];
    assert!(
        !cache.get_into(u32::MAX, &mut dst),
        "empty cache must not return a false hit for u32::MAX"
    );
    assert!(dst.iter().all(|&b| b == 0xAA));

    cache.insert(u32::MAX, &[0x55u8; 64]);
    assert!(cache.get_into(u32::MAX, &mut dst));
    assert!(dst.iter().all(|&b| b == 0x55));

    let hits = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();
    for t in 0..8u32 {
        let c = Arc::clone(&cache);
        let hits = Arc::clone(&hits);
        threads.push(std::thread::spawn(move || {
            let mut buf = [0u8; 64];
            for i in 0..500u32 {
                let key = if i % 50 == 0 {
                    u32::MAX
                } else {
                    (t * 17 + i) % 1500
                };
                if c.get_into(key, &mut buf) {
                    if key == u32::MAX {
                        assert!(buf.iter().all(|&b| b == 0x55));
                    } else {
                        assert!(buf.iter().all(|&b| b == (key & 0xFF) as u8));
                    }
                    hits.fetch_add(1, Ordering::Relaxed);
                } else {
                    let byte = if key == u32::MAX {
                        0x55
                    } else {
                        (key & 0xFF) as u8
                    };
                    let val = [byte; 64];
                    c.insert(key, &val);
                }
            }
        }));
    }
    for th in threads {
        th.join().unwrap();
    }
    assert!(hits.load(Ordering::Relaxed) > 0);
}

#[test]
fn uma_quant_rejects_zero_dims_and_uspq3_cols32_accurate() {
    assert!(quantize_uspq3(&[], 1, 0).is_err());
    assert!(quantize_uspq3(&[], 0, 32).is_err());
    assert!(quantize_u3_tmac_with_imatrix(&[], 4, 0, None).is_err());
    assert!(quantize_u3_tmac_64_with_imatrix(&[], 4, 0, None).is_err());
    assert!(quantize_u2_tmac_with_imatrix(&[], 4, 0, None).is_err());
    assert!(quantize_uprog24_with_imatrix(&[], 4, 0, None).is_err());

    let src = vec![1.0f32; 32];
    let q = quantize_uspq3(&src, 1, 32).unwrap();
    let mut dst = vec![0.0f32; 32];
    dequantize_uspq3_row(&q, 0, &mut dst).unwrap();
    for (i, &v) in dst.iter().enumerate() {
        assert!(
            (v - 1.0).abs() < 0.05,
            "col {i} corrupted: expected ~1.0, got {v}"
        );
    }
}

#[test]
fn memory_budget_guards_nan_and_overflow() {
    let budget = UmaMemoryBudget::new(16 << 30, f64::NAN);
    assert!(
        budget.reserve_bytes >= (16u64 << 30) / 20,
        "NaN reserve_fraction must not collapse OS reserve to 0: {}",
        budget.reserve_bytes
    );

    let mut b2 = UmaMemoryBudget::new(16 << 30, 0.10);
    assert!(b2.admit_with_offload(u64::MAX, 1, 0, 0, 0).is_err());
}

#[test]
fn quant_extreme_values_never_produce_nan() {
    let mut row32 = vec![0.0f32; 32];
    row32[0] = 1e7;
    row32[1] = 0.0;
    row32[2] = -1e7;
    let q8 = quantize_q8_0_row(&row32).unwrap();
    let mut out32 = vec![0.0f32; 32];
    dequantize_q8_0_row(&q8, &mut out32).unwrap();
    assert!(
        out32.iter().all(|v| v.is_finite()),
        "got NaN/Inf: {out32:?}"
    );

    let mut row256 = vec![0.0f32; 256];
    row256[0] = 1e38;
    row256[1] = -1e38;
    let q4k = quantize_q4_k_row(&row256).unwrap();
    let mut out256 = vec![0.0f32; 256];
    dequantize_q4_k_row(&q4k, &mut out256).unwrap();
    assert!(
        out256.iter().all(|v| v.is_finite()),
        "q4_k produced NaN/Inf"
    );
}

#[test]
fn align_up_and_coalesce_edge_cases() {
    assert_eq!(align_up(10, 0), 10);
    assert_eq!(align_up(10, 3), 12);
    assert_eq!(align_up(12, 3), 12);
    assert_eq!(align_up(usize::MAX - 2, 16), usize::MAX);

    let groups = plan_coalesced_reads(&[(0, u64::MAX - 4, 16)], 64, 4096);
    assert_eq!(groups.len(), 1);
}

#[test]
fn ssd_io_pool_burst_throughput() {
    let pool = SsdIoPool::new(4);
    let start = Instant::now();
    let mut handles = Vec::with_capacity(200);
    for i in 0..200usize {
        handles.push(pool.spawn_job(move || i * 3 + 1));
    }
    for (i, h) in handles.into_iter().enumerate() {
        assert_eq!(h.wait(), i * 3 + 1);
    }
    assert!(start.elapsed() < Duration::from_secs(5));
}
