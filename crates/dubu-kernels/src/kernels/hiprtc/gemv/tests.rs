use super::*;
use crate::kernels::backend::BackendPreference;
use crate::kernels::{activation, attention, hyperconn, indexer, quant, rope, sampling};

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn dequant_q8_1(qs: &[u32], scales: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(scales.len() * 32);
    for (b, &d) in scales.iter().enumerate() {
        for w in 0..8 {
            let word = qs[b * 8 + w];
            for k in 0..4 {
                let q = ((word >> (k * 8)) & 0xFF) as i8;
                out.push((q as f32) * d);
            }
        }
    }
    out
}

fn ue5m3_f32(byte: u32) -> f32 {
    let b = byte & 0xFF;
    if b == 0 {
        0.0
    } else {
        f32::from_bits((((b >> 3) + 110) << 23) | ((b & 7) << 20))
    }
}

fn uprog24_q8_matvec_ref(
    wp: &dubu_core::core::RepackedUProg24,
    x_qs: &[u32],
    x_scales: &[f32],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let bpr = cols / 32;
    let x_dq = dequant_q8_1(x_qs, x_scales);
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        let rq = r / 4;
        let ri = r % 4;
        let mut acc = 0.0f64;
        for b in 0..bpr {
            let sp = wp.scales[rq * bpr + b];
            let ws = ue5m3_f32(sp >> (ri * 8)) as f64;
            let hi0 = wp.plane_hi[(r * bpr + b) * 2];
            let hi1 = wp.plane_hi[(r * bpr + b) * 2 + 1];
            let lo0 = wp.plane_lo[(r * bpr + b) * 2];
            let lo1 = wp.plane_lo[(r * bpr + b) * 2 + 1];
            for k in 0..32 {
                let (hw, lw, sh) = if k < 16 {
                    (hi0, lo0, k * 2)
                } else {
                    (hi1, lo1, (k - 16) * 2)
                };
                let q = ((((hw >> sh) & 3) << 2) | ((lw >> sh) & 3)) as f64 - 7.5;
                acc += (ws * q) * (x_dq[b * 32 + k] as f64);
            }
        }
        out[r] = acc as f32;
    }
    out
}

#[test]
fn hiprtc_i2_uprog24_and_qsa_gpu_pos_match_reference() {
    let dev = match Device::init(BackendPreference::Hip) {
        Ok(d) => d,
        Err(e) => {
            if std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_some() {
                panic!("HIP device required: {e}");
            }
            return;
        }
    };
    if !can_use_hiprtc(&dev) {
        if std::env::var_os("DUBU_REQUIRE_GPU_TESTS").is_some() {
            panic!("HIPRTC runtime unavailable on HIP device");
        }
        return;
    }

    // 1. gemv_uprog24_sdot4_w32 Row-Quad (including non-multiple-of-4 tail) vs CubeCL
    let (rows, cols) = (67usize, 256usize);
    let w_f32 = det_vec(rows * cols, 0x1101, 0.4);
    let x_f32 = det_vec(cols, 0x1102, 0.8);
    let wp = dubu_core::core::quantize_uprog24(&w_f32, rows, cols).unwrap();
    let (whi, wlo, wsc) = (
        dev.create_u32(&wp.plane_hi),
        dev.create_u32(&wp.plane_lo),
        dev.create_u32(&wp.scales),
    );
    let x_g = dev.create_f32(&x_f32);
    let blks = cols / 32;
    let (xqs, xsc, xsm) = (
        dev.empty_u32(blks * 8),
        dev.empty_f32(blks),
        dev.empty_u32(blks),
    );
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &x_g, &xqs, &xsc, &xsm, cols);
    let out_hip = dev.empty_f32(rows);
    assert!(try_gemv_uprog24_sdot4(
        &dev, &whi, &wlo, &wsc, &xqs, &xsc, &xsm, &out_hip, rows, cols, 0, 0,
    ));
    let xqs_h = dev.read_u32(&xqs).unwrap();
    let xsc_h = dev.read_f32(&xsc).unwrap();
    let out_ref_h = uprog24_q8_matvec_ref(&wp, &xqs_h, &xsc_h, rows, cols);
    let md = out_ref_h
        .iter()
        .zip(dev.read_f32(&out_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(md < 1e-4, "gemv_uprog24_sdot4_w32 Row-Quad diff {md}");

    // 2. gemv_uprog24_hc_up_collapse_b1_w32 (128 threads, 4 lanes/row) vs 2-step ref
    let (hc, h, hc_lr) = (4usize, 256usize, 256usize);
    let up_w = det_vec(hc * h * hc_lr, 0x1201, 0.35);
    let up_p = dubu_core::core::quantize_uprog24(&up_w, hc * h, hc_lr).unwrap();
    let (uhi, ulo, usc) = (
        dev.create_u32(&up_p.plane_hi),
        dev.create_u32(&up_p.plane_lo),
        dev.create_u32(&up_p.scales),
    );
    let lo_f32 = det_vec(hc_lr, 0x1202, 0.7);
    let lo_g = dev.create_f32(&lo_f32);
    let lr_blks = hc_lr / 32;
    let (lqs, lsc, lsm) = (
        dev.empty_u32(lr_blks * 8),
        dev.empty_f32(lr_blks),
        dev.empty_u32(lr_blks),
    );
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &lo_g, &lqs, &lsc, &lsm, hc_lr);
    let xn_g = dev.create_f32(&det_vec(hc * h, 0x1203, 0.6));
    let gate_ref = dev.empty_f32(hc * h);
    assert!(try_gemv_uprog24_sdot4(
        &dev,
        &uhi,
        &ulo,
        &usc,
        &lqs,
        &lsc,
        &lsm,
        &gate_ref,
        hc * h,
        hc_lr,
        0,
        0,
    ));
    let (cur_ref, cur_hip) = (dev.empty_f32(h), dev.empty_f32(h));
    hyperconn::qwen4_hc_collapse_gated_q8_1(
        &dev,
        &xn_g,
        &gate_ref,
        Some(&cur_ref),
        None,
        None,
        1,
        hc,
        h,
        true,
    );
    let h_blks = h / 32;
    let (fqs_h, fsc_h, fsm_h) = (
        dev.empty_u32(h_blks * 8),
        dev.empty_f32(h_blks),
        dev.empty_u32(h_blks),
    );
    assert!(try_gemv_uprog24_hc_up_collapse_b1_w32(
        &dev,
        &uhi,
        &ulo,
        &usc,
        &lqs,
        &lsc,
        &lsm,
        &xn_g,
        Some(&cur_hip),
        None,
        Some((&fqs_h, &fsc_h, Some(&fsm_h))),
        hc,
        h,
        hc_lr,
    ));
    let hc_md = dev
        .read_f32(&cur_ref)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&cur_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(hc_md < 1e-4, "gemv_uprog24_hc_up_collapse diff {hc_md}");

    // 3. moe_stage1_uprog24_sdot4_w32 + moe_stage2_uprog24_sdot4_w32 (4-expert/wave) vs per-expert gemv ref
    let (m_h, m_dff, n_exp, k_used) = (256usize, 512usize, 6usize, 4usize);
    let mut g_hi_all = Vec::new();
    let mut g_lo_all = Vec::new();
    let mut g_sc_all = Vec::new();
    let mut u_hi_all = Vec::new();
    let mut u_lo_all = Vec::new();
    let mut u_sc_all = Vec::new();
    let mut d_hi_all = Vec::new();
    let mut d_lo_all = Vec::new();
    let mut d_sc_all = Vec::new();
    let mut g_exps = Vec::new();
    let mut u_exps = Vec::new();
    let mut d_exps = Vec::new();
    for e in 0..n_exp {
        let gp = dubu_core::core::quantize_uprog24(
            &det_vec(m_dff * m_h, 0x2000 + e as u64 * 3, 0.3),
            m_dff,
            m_h,
        )
        .unwrap();
        let up = dubu_core::core::quantize_uprog24(
            &det_vec(m_dff * m_h, 0x2001 + e as u64 * 3, 0.3),
            m_dff,
            m_h,
        )
        .unwrap();
        let dp = dubu_core::core::quantize_uprog24(
            &det_vec(m_h * m_dff, 0x2002 + e as u64 * 3, 0.3),
            m_h,
            m_dff,
        )
        .unwrap();
        g_hi_all.extend_from_slice(&gp.plane_hi);
        g_lo_all.extend_from_slice(&gp.plane_lo);
        g_sc_all.extend_from_slice(&gp.scales);
        u_hi_all.extend_from_slice(&up.plane_hi);
        u_lo_all.extend_from_slice(&up.plane_lo);
        u_sc_all.extend_from_slice(&up.scales);
        d_hi_all.extend_from_slice(&dp.plane_hi);
        d_lo_all.extend_from_slice(&dp.plane_lo);
        d_sc_all.extend_from_slice(&dp.scales);
        g_exps.push(gp);
        u_exps.push(up);
        d_exps.push(dp);
    }
    let gu_bp_v2_stride = (m_dff * (m_h / 32)) as usize;
    let gu_sc_stride = ((m_dff / 4) * (m_h / 32)) as usize;
    let dn_bp_v2_stride = (m_h * (m_dff / 32)) as usize;
    let dn_sc_stride = ((m_h / 4) * (m_dff / 32)) as usize;

    let (gh_g, gl_g, gs_g) = (
        dev.create_u32(&g_hi_all),
        dev.create_u32(&g_lo_all),
        dev.create_u32(&g_sc_all),
    );
    let (uh_g, ul_g, us_g) = (
        dev.create_u32(&u_hi_all),
        dev.create_u32(&u_lo_all),
        dev.create_u32(&u_sc_all),
    );
    let (dh_g, dl_g, ds_g) = (
        dev.create_u32(&d_hi_all),
        dev.create_u32(&d_lo_all),
        dev.create_u32(&d_sc_all),
    );
    let top_idx_h = [4u32, 1, 5, 2];
    let top_w_h = [0.4f32, 0.25, 0.2, 0.15];
    let top_idx_g = dev.create_u32(&top_idx_h);
    let top_w_g = dev.create_f32(&top_w_h);
    let sh_out_h = det_vec(m_h, 0x2100, 0.5);
    let sh_gate_h = [0.35f32];
    let sh_out_g = dev.create_f32(&sh_out_h);
    let sh_gate_g = dev.create_f32(&sh_gate_h);
    let act_blks = k_used * (m_dff / 32);
    let (aqs, asc, asm) = (
        dev.empty_u32(act_blks * 8),
        dev.empty_f32(act_blks),
        dev.empty_u32(act_blks),
    );
    let moe_out_hip = dev.empty_f32(m_h);
    assert!(crate::kernels::hiprtc::try_moe_stage1_uprog24_sdot4(
        &dev,
        &gh_g,
        &gl_g,
        &gs_g,
        &uh_g,
        &ul_g,
        &us_g,
        &xqs,
        &xsc,
        &xsm,
        &top_idx_g,
        &aqs,
        &asc,
        &asm,
        1,
        m_h,
        m_dff,
        k_used,
        gu_bp_v2_stride,
        gu_sc_stride,
        0.0,
        0.0,
        0,
    ));
    assert!(crate::kernels::hiprtc::try_moe_stage2_uprog24_sdot4(
        &dev,
        &dh_g,
        &dl_g,
        &ds_g,
        &aqs,
        &asc,
        &asm,
        &top_idx_g,
        &top_w_g,
        &sh_out_g,
        &sh_gate_g,
        &moe_out_hip,
        1,
        m_h,
        m_dff,
        k_used,
        dn_bp_v2_stride,
        dn_sc_stride,
        true,
        true,
    ));
    let sg = 1.0f32 / (1.0 + (-sh_gate_h[0]).exp());
    let mut moe_ref: Vec<f32> = sh_out_h.iter().map(|&v| v * sg).collect();
    for slot in 0..k_used {
        let e = top_idx_h[slot] as usize;
        let gv = uprog24_q8_matvec_ref(&g_exps[e], &xqs_h, &xsc_h, m_dff, m_h);
        let uv = uprog24_q8_matvec_ref(&u_exps[e], &xqs_h, &xsc_h, m_dff, m_h);
        let swiglu: Vec<f32> = gv
            .iter()
            .zip(&uv)
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let sw_g = dev.create_f32(&swiglu);
        let db = m_dff / 32;
        let (eqs, esc, esm) = (dev.empty_u32(db * 8), dev.empty_f32(db), dev.empty_u32(db));
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &sw_g, &eqs, &esc, &esm, m_dff);
        let eqs_h = dev.read_u32(&eqs).unwrap();
        let esc_h = dev.read_f32(&esc).unwrap();
        let e_out = uprog24_q8_matvec_ref(&d_exps[e], &eqs_h, &esc_h, m_h, m_dff);
        for (dst, v) in moe_ref.iter_mut().zip(e_out) {
            *dst += top_w_h[slot] * v;
        }
    }
    let moe_md = moe_ref
        .iter()
        .zip(dev.read_f32(&moe_out_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(moe_md < 2e-3, "moe_stage1+stage2 uprog24 diff {moe_md}");

    // 4. qsa_indexer_k_store_and_pool_b1_w32 vs CubeCL qsa_pool_norm_rope_keys
    let (idx_dim, ratio, rot_dim) = (128usize, 32usize, 128usize);
    let theta = 10000.0f32;
    let eps = 1e-6f32;
    let all_k = det_vec(ratio * idx_dim, 0x3001, 0.7);
    let norm_w = dev.create_f32(
        &det_vec(idx_dim, 0x3002, 0.2)
            .into_iter()
            .map(|v| 1.0 + v)
            .collect::<Vec<_>>(),
    );
    let ik_raw_ref = dev.create_f32(&all_k);
    let ik_pool_ref = dev.empty_f32(idx_dim);
    indexer::qsa_pool_norm_rope_keys(
        &dev,
        &ik_raw_ref,
        Some(&norm_w),
        &ik_pool_ref,
        0,
        1,
        ratio,
        idx_dim,
        rot_dim,
        theta,
        eps,
        true,
    );
    let ik_raw_hip = dev.empty_f32(ratio * idx_dim);
    let ik_pool_hip = dev.empty_f32(idx_dim);
    let pos_buf = dev.empty_u32(1);
    for p in 0..ratio {
        sampling::write_u32_at(&dev, &pos_buf, 0, p as u32);
        let k_step = dev.create_f32(&all_k[p * idx_dim..(p + 1) * idx_dim]);
        assert!(try_qsa_indexer_k_store_and_pool_b1_w32(
            &dev,
            &k_step,
            Some(&norm_w),
            &pos_buf,
            &ik_raw_hip,
            &ik_pool_hip,
            idx_dim,
            ratio,
            rot_dim,
            theta,
            eps,
            true,
        ));
    }
    let idx_md = dev
        .read_f32(&ik_pool_ref)
        .unwrap()
        .iter()
        .zip(dev.read_f32(&ik_pool_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(idx_md < 1e-5, "qsa_indexer_k_store_and_pool diff {idx_md}");

    // 5. qsa_flash_attn_q8_splitk_gpu_pos_b1_w32 + fused reduce_sigmoid_fwht_q8_1 vs CubeCL
    let (nh, nkv, hd, kv_len, blk_sz, n_splits) =
        (16usize, 2usize, 256usize, 97usize, 16usize, 20usize);
    let n_blks = kv_len.div_ceil(blk_sz);
    let bt: Vec<u32> = (0..n_blks as u32).rev().collect();
    let bt_g = dev.create_u32(&bt);
    let q_g = dev.create_f32(&det_vec(nh * hd, 0x4001, 0.5));
    let q_gate_g = dev.create_f32(&det_vec(nh * hd, 0x4002, 0.8));
    let scale = 1.0f32 / (hd as f32).sqrt();
    for kv_q8 in [true, false] {
        let row_stride_u32 = if kv_q8 { (hd / 32) * 9 } else { hd / 2 };
        let cache_u32 = n_blks * blk_sz * nkv * row_stride_u32;
        let k_cache = dev.empty_u32(cache_u32);
        let v_cache = dev.empty_u32(cache_u32);
        let k_all = dev.create_f32(&det_vec(kv_len * nkv * hd, 0x4100 + kv_q8 as u64, 0.5));
        let v_all = dev.create_f32(&det_vec(kv_len * nkv * hd, 0x4200 + kv_q8 as u64, 0.5));
        let qg_dummy = dev.empty_f32(kv_len * 2 * nh * hd);
        let qo_dummy = dev.empty_f32(kv_len * nh * hd);
        let g_dummy = dev.empty_f32(kv_len * nh * hd);
        rope::fused_qwen4_qsa_qkv_norm_rope_kv_write(
            &dev,
            &qg_dummy,
            &k_all,
            &v_all,
            &qo_dummy,
            &g_dummy,
            None,
            None,
            &bt_g,
            &k_cache,
            &v_cache,
            0,
            kv_len,
            nh,
            nkv,
            hd,
            hd,
            blk_sz,
            row_stride_u32,
            theta,
            eps,
            true,
            kv_q8,
        );

        let split_out = dev.empty_f32(64 * nh * (hd + 2));
        let attn_ref = dev.empty_f32(nh * hd);
        attention::flash_attention_ex_with_split(
            &dev,
            &q_g,
            &bt_g,
            &k_cache,
            &v_cache,
            &attn_ref,
            Some(&split_out),
            kv_len - 1,
            1,
            nh,
            nkv,
            hd,
            blk_sz,
            row_stride_u32,
            kv_q8,
            attention::AttnConfig {
                scale,
                window_size: 0,
                sinks: None,
            },
        );
        let sig_ref = dev.empty_f32(nh * hd);
        activation::sigmoid_mul(&dev, &attn_ref, &q_gate_g, &sig_ref, nh * hd);
        let qblks = (nh * hd) / 32;
        let (fqs_r, fsc_r, fsm_r) = (
            dev.empty_u32(qblks * 8),
            dev.empty_f32(qblks),
            dev.empty_u32(qblks),
        );
        quant::fwht_rows_block32_q8_1_blocksum(&dev, &sig_ref, &fqs_r, &fsc_r, &fsm_r, nh * hd);

        let seq_len_buf = dev.empty_u32(1);
        sampling::write_u32_at(&dev, &seq_len_buf, 0, kv_len as u32);
        assert!(try_qsa_flash_attn_q8_splitk_gpu_pos_b1_w32(
            &dev,
            &q_g,
            &bt_g,
            &seq_len_buf,
            &k_cache,
            &v_cache,
            &split_out,
            nh,
            nkv,
            hd,
            blk_sz,
            row_stride_u32,
            n_splits,
            kv_q8,
            scale,
        ));
        let sig_hip = dev.empty_f32(nh * hd);
        let (fqs_h, fsc_h, fsm_h) = (
            dev.empty_u32(qblks * 8),
            dev.empty_f32(qblks),
            dev.empty_u32(qblks),
        );
        assert!(try_qsa_flash_attn_split_reduce_sigmoid_fwht_q8_1_b1_w32(
            &dev,
            &split_out,
            &q_gate_g,
            Some(&sig_hip),
            Some((&fqs_h, &fsc_h, Some(&fsm_h))),
            nh,
            hd,
            n_splits,
            true,
        ));
        let sig_md = dev
            .read_f32(&sig_ref)
            .unwrap()
            .iter()
            .zip(dev.read_f32(&sig_hip).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            sig_md < 1e-4,
            "qsa_flash_attn_splitk kv_q8={kv_q8} f32 diff {sig_md}"
        );
        let dq_r = dequant_q8_1(
            &dev.read_u32(&fqs_r).unwrap(),
            &dev.read_f32(&fsc_r).unwrap(),
        );
        let dq_h = dequant_q8_1(
            &dev.read_u32(&fqs_h).unwrap(),
            &dev.read_f32(&fsc_h).unwrap(),
        );
        let dq_md = dq_r
            .iter()
            .zip(&dq_h)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dq_md < 5e-3,
            "qsa_flash_attn_splitk kv_q8={kv_q8} fwht_q8_1 diff {dq_md}"
        );
    }

    // 6. UProg45 Pass 2 high-occupancy paths: mw (rows=260, cols=2048), half-wave (rows=256, cols=512), gate_up_swiglu_mw (rows=256, cols=2048)
    let uprog45_ref = |wp: &dubu_core::core::RepackedUProg45,
                       xqs: &[u32],
                       xsc: &[f32],
                       r: usize,
                       c: usize|
     -> Vec<f32> {
        let bpr = c / 32;
        let x_dq = dequant_q8_1(xqs, xsc);
        let mut out = vec![0.0f32; r];
        for row in 0..r {
            let rq = row / 4;
            let ri = row % 4;
            let mut acc = 0.0f64;
            for b in 0..bpr {
                let base = rq * bpr + b;
                let sp = wp.scales[base];
                let ws = ue5m3_f32(sp >> (ri * 8)) as f64;
                let v1 = wp.plane_b1[base * 4 + ri];
                for chunk in 0..4 {
                    let v4 = wp.plane_b4[(base * 4 + chunk) * 4 + ri];
                    for k in 0..8 {
                        let q4 = (v4 >> (k * 4)) & 0xF;
                        let q1 = (v1 >> (chunk * 8 + k)) & 1;
                        let q = ((q4 << 1) | q1) as f64 - 15.5;
                        acc += (ws * q) * (x_dq[b * 32 + chunk * 8 + k] as f64);
                    }
                }
            }
            out[row] = acc as f32;
        }
        out
    };

    let (u45_r, u45_c) = (260usize, 2048usize);
    let u45_w = det_vec(u45_r * u45_c, 0x5001, 0.35);
    let u45_p = dubu_core::core::quantize_uprog45(&u45_w, u45_r, u45_c).unwrap();
    let (u45_b4, u45_b1, u45_sc) = (
        dev.create_u32(&u45_p.plane_b4),
        dev.create_u32(&u45_p.plane_b1),
        dev.create_u32(&u45_p.scales),
    );
    let x2k_g = dev.create_f32(&det_vec(u45_c, 0x5002, 0.7));
    let b2k = u45_c / 32;
    let (x2qs, x2sc, x2sm) = (
        dev.empty_u32(b2k * 8),
        dev.empty_f32(b2k),
        dev.empty_u32(b2k),
    );
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &x2k_g, &x2qs, &x2sc, &x2sm, u45_c);
    let x2qs_h = dev.read_u32(&x2qs).unwrap();
    let x2sc_h = dev.read_f32(&x2sc).unwrap();
    let out_mw = dev.empty_f32(u45_r);
    assert!(try_gemv_uprog45_sdot4(
        &dev, &u45_b4, &u45_b1, &u45_sc, &x2qs, &x2sc, &x2sm, &out_mw, u45_r, u45_c, false,
    ));
    let out_mw_ref = uprog45_ref(&u45_p, &x2qs_h, &x2sc_h, u45_r, u45_c);
    let mw_md = out_mw_ref
        .iter()
        .zip(dev.read_f32(&out_mw).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(mw_md < 1e-3, "gemv_uprog45_mw_sdot4_w32 diff {mw_md}");

    // Half-wave bpr=16 path (cols=512, rows=256)
    let (hw_r, hw_c) = (256usize, 512usize);
    let hw_w = det_vec(hw_r * hw_c, 0x5101, 0.35);
    let hw_p = dubu_core::core::quantize_uprog45(&hw_w, hw_r, hw_c).unwrap();
    let (hw_b4, hw_b1, hw_sc) = (
        dev.create_u32(&hw_p.plane_b4),
        dev.create_u32(&hw_p.plane_b1),
        dev.create_u32(&hw_p.scales),
    );
    let x512_g = dev.create_f32(&det_vec(hw_c, 0x5102, 0.7));
    let b512 = hw_c / 32;
    let (x5qs, x5sc, x5sm) = (
        dev.empty_u32(b512 * 8),
        dev.empty_f32(b512),
        dev.empty_u32(b512),
    );
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &x512_g, &x5qs, &x5sc, &x5sm, hw_c);
    let x5qs_h = dev.read_u32(&x5qs).unwrap();
    let x5sc_h = dev.read_f32(&x5sc).unwrap();
    let out_hw = dev.empty_f32(hw_r);
    assert!(try_gemv_uprog45_sdot4(
        &dev, &hw_b4, &hw_b1, &hw_sc, &x5qs, &x5sc, &x5sm, &out_hw, hw_r, hw_c, false,
    ));
    let out_hw_ref = uprog45_ref(&hw_p, &x5qs_h, &x5sc_h, hw_r, hw_c);
    let hw_md = out_hw_ref
        .iter()
        .zip(dev.read_f32(&out_hw).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(hw_md < 1e-3, "gemv_uprog45_sdot4_w32 bpr=16 diff {hw_md}");

    // Multi-wave gate_up_swiglu_mw (rows=256, cols=2048)
    let (gu_r, gu_c) = (256usize, 2048usize);
    let gp45 =
        dubu_core::core::quantize_uprog45(&det_vec(gu_r * gu_c, 0x5201, 0.3), gu_r, gu_c).unwrap();
    let up45 =
        dubu_core::core::quantize_uprog45(&det_vec(gu_r * gu_c, 0x5202, 0.3), gu_r, gu_c).unwrap();
    let (gb4, gb1, gsc) = (
        dev.create_u32(&gp45.plane_b4),
        dev.create_u32(&gp45.plane_b1),
        dev.create_u32(&gp45.scales),
    );
    let (ub4, ub1, usc) = (
        dev.create_u32(&up45.plane_b4),
        dev.create_u32(&up45.plane_b1),
        dev.create_u32(&up45.scales),
    );
    let gu_hip = dev.empty_f32(gu_r);
    assert!(try_gemv_uprog45_gate_up_swiglu_sdot4(
        &dev, &gb4, &gb1, &gsc, &ub4, &ub1, &usc, &x2qs, &x2sc, &x2sm, &gu_hip, gu_r, gu_c,
    ));
    let g_v = uprog45_ref(&gp45, &x2qs_h, &x2sc_h, gu_r, gu_c);
    let u_v = uprog45_ref(&up45, &x2qs_h, &x2sc_h, gu_r, gu_c);
    let gu_ref: Vec<f32> = g_v
        .iter()
        .zip(&u_v)
        .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
        .collect();
    let gu_md = gu_ref
        .iter()
        .zip(dev.read_f32(&gu_hip).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        gu_md < 2e-3,
        "gemv_uprog45_gate_up_swiglu_mw_sdot4_w32 diff {gu_md}"
    );

    // 7. Multi-wave UProg45 wide-K (block=128, rows=260, cols=8192)
    let (wk_r, wk_c) = (260usize, 8192usize);
    let wk_p =
        dubu_core::core::quantize_uprog45(&det_vec(wk_r * wk_c, 0x5301, 0.25), wk_r, wk_c).unwrap();
    let (wk_b4, wk_b1, wk_sc) = (
        dev.create_u32(&wk_p.plane_b4),
        dev.create_u32(&wk_p.plane_b1),
        dev.create_u32(&wk_p.scales),
    );
    let x8k_g = dev.create_f32(&det_vec(wk_c, 0x5302, 0.6));
    let b8k = wk_c / 32;
    let (x8qs, x8sc, x8sm) = (
        dev.empty_u32(b8k * 8),
        dev.empty_f32(b8k),
        dev.empty_u32(b8k),
    );
    assert!(try_fwht32_q8_1_blocksum_w32(
        &dev, &x8k_g, &x8qs, &x8sc, &x8sm, wk_c
    ));
    let (x8qs_ref, x8sc_ref, x8sm_ref) = (
        dev.empty_u32(b8k * 8),
        dev.empty_f32(b8k),
        dev.empty_u32(b8k),
    );
    quant::fwht_rows_block32_q8_1_blocksum(&dev, &x8k_g, &x8qs_ref, &x8sc_ref, &x8sm_ref, wk_c);
    assert_eq!(
        dev.read_u32(&x8qs).unwrap(),
        dev.read_u32(&x8qs_ref).unwrap()
    );
    assert_eq!(
        dev.read_u32(&x8sm).unwrap(),
        dev.read_u32(&x8sm_ref).unwrap()
    );
    let x8qs_h = dev.read_u32(&x8qs).unwrap();
    let x8sc_h = dev.read_f32(&x8sc).unwrap();
    let out_wk = dev.empty_f32(wk_r);
    assert!(try_gemv_uprog45_sdot4(
        &dev, &wk_b4, &wk_b1, &wk_sc, &x8qs, &x8sc, &x8sm, &out_wk, wk_r, wk_c, false,
    ));
    let out_wk_ref = uprog45_ref(&wk_p, &x8qs_h, &x8sc_h, wk_r, wk_c);
    let wk_md = out_wk_ref
        .iter()
        .zip(dev.read_f32(&out_wk).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(wk_md < 2e-3, "gemv_uprog45_mw_sdot4_w32 8192 diff {wk_md}");

    // 8. Multi-wave F32 router GEMV (+ extra shared gate) & qsa_set_pos_b1_w32
    let (fr, fc) = (256usize, 2048usize);
    let fw = det_vec(fr * fc, 0x5401, 0.35);
    let fx = det_vec(fc, 0x5402, 0.65);
    let few = det_vec(fc, 0x5403, 0.35);
    let (fw_g, fx_g, few_g) = (
        dev.create_f32(&fw),
        dev.create_f32(&fx),
        dev.create_f32(&few),
    );
    let (fo_g, feo_g) = (dev.empty_f32(fr), dev.empty_f32(1));
    assert!(try_gemv_f32_mw_b1_w32(
        &dev,
        &fw_g,
        &fx_g,
        &fo_g,
        Some((&few_g, &feo_g)),
        fr,
        fc,
    ));
    let fo_h = dev.read_f32(&fo_g).unwrap();
    let feo_h = dev.read_f32(&feo_g).unwrap();
    let mut f_md = 0.0f32;
    for r in 0..fr {
        let expected: f64 = (0..fc)
            .map(|c| (fw[r * fc + c] as f64) * (fx[c] as f64))
            .sum();
        f_md = f_md.max((fo_h[r] - expected as f32).abs());
    }
    let ex_ref: f64 = (0..fc).map(|c| (few[c] as f64) * (fx[c] as f64)).sum();
    let ex_md = (feo_h[0] - ex_ref as f32).abs();
    assert!(
        f_md < 1e-3 && ex_md < 1e-3,
        "gemv_f32_mw_b1_w32 diff {f_md} extra {ex_md}"
    );

    let (pbuf, slbuf) = (dev.empty_u32(1), dev.empty_u32(1));
    assert!(try_qsa_set_pos_b1_w32(&dev, &pbuf, &slbuf, 777));
    assert_eq!(dev.read_u32(&pbuf).unwrap()[0], 777);
    assert_eq!(dev.read_u32(&slbuf).unwrap()[0], 778);

    // 9. Multi-wave uint4 UProg24 (rows=260, cols=8192 -> gemv_uprog24_mw_sdot4_w32)
    let (u24_r, u24_c) = (260usize, 8192usize);
    let u24_p =
        dubu_core::core::quantize_uprog24(&det_vec(u24_r * u24_c, 0x5501, 0.25), u24_r, u24_c)
            .unwrap();
    let (u24_hi, u24_lo, u24_sc) = (
        dev.create_u32(&u24_p.plane_hi),
        dev.create_u32(&u24_p.plane_lo),
        dev.create_u32(&u24_p.scales),
    );
    let out_u24_mw = dev.empty_f32(u24_r);
    assert!(try_gemv_uprog24_sdot4(
        &dev,
        &u24_hi,
        &u24_lo,
        &u24_sc,
        &x8qs,
        &x8sc,
        &x8sm,
        &out_u24_mw,
        u24_r,
        u24_c,
        0,
        0,
    ));
    let out_u24_mw_ref = uprog24_q8_matvec_ref(&u24_p, &x8qs_h, &x8sc_h, u24_r, u24_c);
    let u24_mw_md = out_u24_mw_ref
        .iter()
        .zip(dev.read_f32(&out_u24_mw).unwrap())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        u24_mw_md < 2e-3,
        "gemv_uprog24_mw_sdot4_w32 8192 diff {u24_mw_md}"
    );
}
