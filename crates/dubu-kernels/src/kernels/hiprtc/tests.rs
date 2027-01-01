use super::*;
use crate::kernels::backend::BackendPreference;

mod sdot4_moe;
mod wmma_attn;

#[test]
fn hiprtc_submission_failure_allows_full_output_rewrite() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    let x = dev.create_f32(&[1.0; 512]);
    let weight = dev.create_f32(&[2.0; 512]);
    let out = dev.empty_f32(512);
    // Reject the submission before launching a kernel, then exercise the
    // same full-output fallback used when HIPRTC declines a dispatch.
    let ok = unsafe {
        enqueue(
            &dev,
            std::array::from_ref(&x.handle),
            &out,
            1024,
            |_, _, _, _| Err(hiprtc_err("injected HIPRTC launch failure")),
        )
    };
    assert!(!ok);
    assert!(dev.client.check([&out.handle]).is_err());
    crate::kernels::norm::rms_norm(&dev, &x, &weight, &out, 1, 512, 1e-5);
    assert!(
        dev.read_f32(&out)
            .unwrap()
            .iter()
            .all(|v| (v - 2.0).abs() < 1e-4)
    );
}

#[test]
fn hiprtc_packed_gemm_orders_cubecl_work() {
    let dev = Device::init(BackendPreference::Hip).unwrap();
    if !can_use_hiprtc(&dev) {
        return;
    }
    // Submit both conversions before reading either output. Each stream
    // owns its inputs and consumes a different scratch representation.
    let pending = [(false, 0x3c003c00, 1.0), (true, 0x3f803f80, 3.0)].map(|(bf16, one, value)| {
        let stream = cubecl::stream::StreamId::allocate();
        let out = stream.executes(|| {
            let x = dev.create_f32(&[value; 128 * 64]);
            let w = dev.create_u32(&[one; 128 * 64 / 2]);
            let out = dev.empty_f32(128 * 128);
            crate::kernels::activation::scale_inplace(&dev, &x, x.len, 2.0);
            let gemm = if bf16 {
                try_gemm_bf16_packed
            } else {
                try_gemm_f16_packed
            };
            assert!(gemm(&dev, &w, &x, &out, 128, 128, 64));
            crate::kernels::activation::scale_inplace(&dev, &out, out.len, 0.5);
            out
        });
        (stream, out, value * 64.0)
    });
    for (stream, out, expected) in pending {
        let values = stream.executes(|| dev.read_f32(&out).unwrap());
        assert!(values.iter().all(|&v| v == expected));
    }
}

fn test_ue5m3(b: u8) -> f32 {
    if b == 0 {
        0.0
    } else {
        f32::from_bits((((b as u32 >> 3) + 110) << 23) | ((b as u32 & 7) << 20))
    }
}

fn test_lcg(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 32) as u32
}

fn test_fwht32(v: &mut [f32; 32]) {
    let mut h = 1;
    while h < 32 {
        let mut i = 0;
        while i < 32 {
            for j in 0..h {
                let a = v[i + j];
                let b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
            i += h * 2;
        }
        h *= 2;
    }
    let s = 1.0f32 / (32.0f32).sqrt();
    for x in v.iter_mut() {
        *x *= s;
    }
}

fn test_quant_q8_1_blk32(v: &[f32; 32]) -> ([u32; 8], f32, i32) {
    let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let d = amax / 127.0;
    let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    let mut qs = [0u32; 8];
    let mut qsum = 0i32;
    for (i, &x) in v.iter().enumerate() {
        let q = (x * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32;
        qsum += q;
        qs[i / 4] |= ((q as u8) as u32) << ((i % 4) * 8);
    }
    (qs, d, qsum)
}

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    let mut max_err = 0.0f32;
    let mut max_idx = 0usize;
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(g.is_finite(), "{label}[{i}] is non-finite ({g})");
        let err = (g - e).abs();
        if err > max_err {
            max_err = err;
            max_idx = i;
        }
    }
    assert!(
        max_err <= tol,
        "{label}: max_err={max_err} > {tol} at idx={max_idx} (got={}, exp={})",
        got[max_idx],
        exp[max_idx]
    );
}

fn rq_dequant_elem(
    fmt_id: u32,
    pa: &[u32],
    pb: &[u32],
    sa: &[u32],
    sb: &[u32],
    row: usize,
    col: usize,
    bpr: usize,
) -> f32 {
    let rq = row / 4;
    let r = row & 3;
    let blk = col / 32;
    let k = col & 31;
    let base = rq * bpr + blk;
    let sc_bpr = if fmt_id == 6 { bpr / 2 } else { bpr };
    let sc_idx = if fmt_id == 6 { blk / 2 } else { blk };
    let s = test_ue5m3((sa[rq * sc_bpr + sc_idx] >> (r * 8)) as u8);
    match fmt_id {
        0 | 6 => {
            let w = pa[(base * 2 + k / 16) * 4 + r];
            let q = (w >> ((k % 16) * 2)) & 3;
            (q as f32 - 1.5) * s
        }
        1 => {
            let w2 = pa[(base * 2 + k / 16) * 4 + r];
            let m1 = pb[base * 4 + r];
            let q = (((w2 >> ((k % 16) * 2)) & 3) << 1) | ((m1 >> k) & 1);
            (q as f32 - 3.5) * s
        }
        2 => {
            let sr = test_ue5m3((sb[base] >> (r * 8)) as u8);
            let wb = pa[(base * 2 + k / 16) * 4 + r];
            let wr = pb[(base * 2 + k / 16) * 4 + r];
            let qb = (wb >> ((k % 16) * 2)) & 3;
            let qr = (wr >> ((k % 16) * 2)) & 3;
            (qb as f32 - 1.5) * s + (qr as f32 - 1.5) * sr
        }
        3 => {
            let w4 = pa[(base * 4 + k / 8) * 4 + r];
            let m1 = pb[base * 4 + r];
            let q = (((w4 >> ((k % 8) * 4)) & 15) << 1) | ((m1 >> k) & 1);
            (q as f32 - 15.5) * s
        }
        4 => {
            let w4 = pa[(base * 4 + k / 8) * 4 + r];
            let b2 = pb[(base * 2 + k / 16) * 4 + r];
            let q = (((w4 >> ((k % 8) * 4)) & 15) << 2) | ((b2 >> ((k % 16) * 2)) & 3);
            (q as f32 - 31.5) * s
        }
        5 => {
            let w = pa[(base * 8 + k / 4) * 4 + r];
            let q = ((w >> ((k % 4) * 8)) as i8) as f32;
            q * s
        }
        _ => unreachable!(),
    }
}
