use super::super::common::*;
use crate::kernels::*;

#[test]
fn ggml_raw_q8_1_dp4a_parity() {
    let dev = test_device();
    if !dev.supports_native_dp4a {
        return;
    }
    let (batch, n_exp, h, d_ff, k_used) = (1usize, 3usize, 256usize, 64usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 37 + 11) % 53) as f32 - 26.0) * 0.04)
        .collect();
    let e_idx = [2u32, 0u32];
    let e_w = [0.6f32, 0.4f32];

    let g_x = dev.create_f32(&x);
    let g_xqs = dev.empty_u32((batch * h / 4).max(4));
    let g_xsc = dev.empty_f32((batch * h / 32).max(1));
    let g_xsm = dev.empty_u32((batch * h / 32).max(1));
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
    let g_act_dp4a = dev.empty_f32(batch * k_used * d_ff);
    let g_aqs = dev.empty_u32((batch * k_used * d_ff / 4).max(4));
    let g_asc = dev.empty_f32((batch * k_used * d_ff / 32).max(1));
    let g_asm = dev.empty_u32((batch * k_used * d_ff / 32).max(1));
    let g_slot = dev.empty_f32(batch * k_used * h);
    let g_out_ref = dev.empty_f32(batch * h);
    let g_out_dp4a = dev.empty_f32(batch * h);

    moe::quantize_f32_to_q8_1_sums(&dev, &g_x, &g_xqs, &g_xsc, &g_xsm, batch * h);

    let encode_row = |dt: dubu_core::core::DType, row: &[f32]| -> Vec<u8> {
        match dt {
            dubu_core::core::DType::Q4_K => dubu_core::core::quantize_q4_k_row(row).unwrap(),
            dubu_core::core::DType::Q6_K => dubu_core::core::quantize_q6_k_row(row).unwrap(),
            dubu_core::core::DType::Q5_0 => dubu_core::core::quantize_q5_0_row(row).unwrap(),
            dubu_core::core::DType::Q8_0 => dubu_core::core::quantize_q8_0_row(row).unwrap(),
            dubu_core::core::DType::Q5_1 => {
                // Q5_1: 24 bytes per 32 elems: f16 d, f16 m, u32 qh, 16B qs (lo=0..15, hi=16..31)
                let mut b = Vec::with_capacity((row.len() / 32) * 24);
                for blk in row.as_chunks::<32>().0 {
                    let min_v = blk.iter().copied().fold(f32::INFINITY, f32::min);
                    let max_v = blk.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let d = (max_v - min_v) / 31.0f32;
                    let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
                    b.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                    b.extend_from_slice(&half::f16::from_f32(min_v).to_le_bytes());
                    let mut qh = 0u32;
                    let mut qs = [0u8; 16];
                    for l in 0..16 {
                        let q0 = ((blk[l] - min_v) * inv).round().clamp(0.0, 31.0) as u32;
                        let q1 = ((blk[l + 16] - min_v) * inv).round().clamp(0.0, 31.0) as u32;
                        qh |= ((q0 >> 4) & 1) << l;
                        qh |= ((q1 >> 4) & 1) << (l + 16);
                        qs[l] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
                    }
                    b.extend_from_slice(&qh.to_le_bytes());
                    b.extend_from_slice(&qs);
                }
                b
            }
            dubu_core::core::DType::MXFP4 => {
                // MXFP4: 17 bytes per 32 elems: u8 e8m0, 16B packed E2M1 (lo=0..15, hi=16..31)
                const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
                let enc = |v: f32, inv: f32| -> u8 {
                    let s = if v < 0.0 { 8u8 } else { 0u8 };
                    let a = v.abs() * inv;
                    let mut best = 0u8;
                    let mut bd = f32::INFINITY;
                    for (i, &lv) in LUT.iter().enumerate() {
                        let diff = (a - lv).abs();
                        if diff < bd {
                            bd = diff;
                            best = i as u8;
                        }
                    }
                    s | best
                };
                let mut b = Vec::with_capacity((row.len() / 32) * 17);
                for blk in row.as_chunks::<32>().0 {
                    let amax = blk.iter().copied().fold(0.0f32, |m, v| m.max(v.abs()));
                    let exp = if amax > 0.0 {
                        ((amax.log2().floor() as i32) - 2 + 127).clamp(1, 254) as u8
                    } else {
                        127u8
                    };
                    let scale = f32::from_bits((exp as u32) << 23);
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    b.push(exp);
                    for l in 0..16 {
                        let lo = enc(blk[l], inv);
                        let hi = enc(blk[l + 16], inv);
                        b.push(lo | (hi << 4));
                    }
                }
                b
            }
            _ => unreachable!(),
        }
    };
    let pack_gu = |dt: dubu_core::core::DType, seed: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..d_ff * h)
                .map(|i| (((i * 17 + e * 29 + seed) % 67) as f32 - 33.0) * 0.025)
                .collect();
            for r in 0..d_ff {
                out.extend_from_slice(&encode_row(dt, &w[r * h..(r + 1) * h]));
            }
        }
        out
    };
    let pack_dn = |dt: dubu_core::core::DType| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..h * d_ff)
                .map(|i| (((i * 23 + e * 13 + 7) % 59) as f32 - 29.0) * 0.025)
                .collect();
            for r in 0..h {
                out.extend_from_slice(&encode_row(dt, &w[r * d_ff..(r + 1) * d_ff]));
            }
        }
        out
    };

    for &(dt, dn_dt, act_mode, limit) in &[
        (
            dubu_core::core::DType::Q4_K,
            dubu_core::core::DType::Q8_0,
            0u32,
            0.0f32,
        ),
        (
            dubu_core::core::DType::Q6_K,
            dubu_core::core::DType::Q5_0,
            0u32,
            0.0f32,
        ),
        (
            dubu_core::core::DType::Q5_0,
            dubu_core::core::DType::Q5_1,
            0u32,
            0.0f32,
        ),
        (
            dubu_core::core::DType::MXFP4,
            dubu_core::core::DType::Q8_0,
            1u32,
            10.0f32,
        ),
    ] {
        // Skip formats whose block size exceeds d_ff=64 for Stage 2
        if !d_ff.is_multiple_of(dn_dt.block_size()) {
            continue;
        }
        let g_buf = dev.create_u32_from_bytes(&pack_gu(dt, 3));
        let u_buf = dev.create_u32_from_bytes(&pack_gu(dt, 19));
        let d_buf = dev.create_u32_from_bytes(&pack_dn(dn_dt));
        if act_mode == 1 {
            moe::moe_stage1_ggml_raw_ungated_relu_sqr(
                &dev, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used, limit,
            );
        } else {
            moe::moe_stage1_ggml_raw(
                &dev, &g_buf, dt, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used,
            );
        }
        moe::moe_stage1_ggml_raw_dp4a(
            &dev,
            &g_buf,
            dt,
            &u_buf,
            dt,
            &g_xqs,
            &g_xsc,
            &g_xsm,
            &g_idx,
            &g_act_dp4a,
            batch,
            h,
            d_ff,
            k_used,
            limit,
            act_mode,
        );
        let a_ref = dev.read_f32(&g_act_ref).unwrap();
        let a_got = dev.read_f32(&g_act_dp4a).unwrap();
        let dot: f64 = a_ref
            .iter()
            .zip(a_got.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let na: f64 = a_ref
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let nb: f64 = a_got
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let cos = dot / (na * nb).max(1e-12);
        assert!(
            cos > 0.999,
            "ggml_raw_dp4a s1 {dt:?} mode={act_mode} cos={cos}"
        );

        moe::moe_stage2_ggml_raw(
            &dev, &d_buf, dn_dt, &g_act_ref, &g_idx, &g_w, &g_out_ref, batch, h, d_ff, k_used,
        );
        moe::quantize_f32_to_q8_1_sums(
            &dev,
            &g_act_dp4a,
            &g_aqs,
            &g_asc,
            &g_asm,
            batch * k_used * d_ff,
        );
        moe::moe_stage2_ggml_raw_dp4a(
            &dev,
            &d_buf,
            dn_dt,
            &g_aqs,
            &g_asc,
            &g_asm,
            &g_idx,
            &g_w,
            &g_slot,
            &g_out_dp4a,
            batch,
            h,
            d_ff,
            k_used,
        );
        let o_ref = dev.read_f32(&g_out_ref).unwrap();
        let o_got = dev.read_f32(&g_out_dp4a).unwrap();
        let odot: f64 = o_ref
            .iter()
            .zip(o_got.iter())
            .map(|(&a, &b)| (a as f64) * (b as f64))
            .sum();
        let ona: f64 = o_ref
            .iter()
            .map(|&a| (a as f64) * (a as f64))
            .sum::<f64>()
            .sqrt();
        let onb: f64 = o_got
            .iter()
            .map(|&b| (b as f64) * (b as f64))
            .sum::<f64>()
            .sqrt();
        let ocos = odot / (ona * onb).max(1e-12);
        assert!(
            ocos > 0.999,
            "ggml_raw_dp4a s2 {dn_dt:?} mode={act_mode} cos={ocos}"
        );
    }
}

#[test]
fn ggml_raw_grouped_wmma_parity() {
    let dev = test_device();
    if !dev.supports_cmma_f16_f32 || dev.profile.plane_dim != 32 || dev.plane_size_min < 32 {
        eprintln!(
            "skipping ggml_raw_grouped_wmma_parity: cmma_f16={} plane={}..{}",
            dev.supports_cmma_f16_f32, dev.plane_size_min, dev.profile.plane_dim
        );
        return;
    }
    let (batch, n_exp, h, d_ff, k_used) = (16usize, 4usize, 256usize, 128usize, 2usize);
    let x: Vec<f32> = (0..batch * h)
        .map(|i| (((i * 31 + 11) % 53) as f32 - 26.0) * 0.025)
        .collect();
    let e_idx: Vec<u32> = (0..batch * k_used).map(|i| (i % n_exp) as u32).collect();
    let e_w: Vec<f32> = (0..batch * k_used)
        .map(|i| if i % 2 == 0 { 0.6 } else { 0.4 })
        .collect();
    let g_x = dev.create_f32(&x);
    let g_idx = dev.create_u32(&e_idx);
    let g_w = dev.create_f32(&e_w);
    let g_act_ref = dev.empty_f32(batch * k_used * d_ff);
    let g_out_ref = dev.empty_f32(batch * h);
    let g_out_wmma = dev.empty_f32(batch * h);
    let g_slot = dev.empty_f32(batch * k_used * h);

    let pack_q8 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let mut out = Vec::new();
        for e in 0..n_exp {
            let w: Vec<f32> = (0..rows * cols)
                .map(|i| (((i * 19 + e * 17 + seed) % 61) as f32 - 30.0) * 0.02)
                .collect();
            for r in 0..rows {
                let q = dubu_core::core::quantize_q8_0_row(&w[r * cols..(r + 1) * cols]).unwrap();
                out.extend_from_slice(&q);
            }
        }
        out
    };
    let g_buf = dev.create_u32_from_bytes(&pack_q8(d_ff, h, 3));
    let u_buf = dev.create_u32_from_bytes(&pack_q8(d_ff, h, 17));
    let d_buf = dev.create_u32_from_bytes(&pack_q8(h, d_ff, 29));
    let dt = dubu_core::core::DType::Q8_0;
    moe::moe_stage1_ggml_raw(
        &dev, &g_buf, dt, &u_buf, dt, &g_x, &g_idx, &g_act_ref, batch, h, d_ff, k_used,
    );
    moe::moe_stage2_ggml_raw(
        &dev, &d_buf, dt, &g_act_ref, &g_idx, &g_w, &g_out_ref, batch, h, d_ff, k_used,
    );
    let ok = moe::moe_forward_ggml_raw_grouped_wmma(
        &dev,
        &g_buf,
        dt,
        &u_buf,
        dt,
        &d_buf,
        dt,
        &g_x,
        &g_idx,
        &g_w,
        &g_act_ref,
        Some(&g_slot),
        None,
        &g_out_wmma,
        batch,
        n_exp,
        h,
        d_ff,
        k_used,
        0.0,
        0.0,
        0,
    );
    assert!(ok, "expected grouped WMMA path to run");
    let o_ref = dev.read_f32(&g_out_ref).unwrap();
    let o_got = dev.read_f32(&g_out_wmma).unwrap();
    let dot: f64 = o_ref
        .iter()
        .zip(o_got.iter())
        .map(|(&a, &b)| (a as f64) * (b as f64))
        .sum();
    let na: f64 = o_ref
        .iter()
        .map(|&a| (a as f64) * (a as f64))
        .sum::<f64>()
        .sqrt();
    let nb: f64 = o_got
        .iter()
        .map(|&b| (b as f64) * (b as f64))
        .sum::<f64>()
        .sqrt();
    let cos = dot / (na * nb).max(1e-12);
    assert!(cos > 0.999, "ggml_raw_grouped_wmma Q8_0 cos={cos}");
}
