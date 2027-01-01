use super::*;
use dubu_core::core::DType;

use dubu_kernels::kernels::BackendPreference;

#[test]
fn row_chunked_q8_0_matches_unchunked_embed_and_linear() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let rows = 160usize;
    let cols = 64usize;
    let mut raw_q8_0 = Vec::with_capacity(rows * (cols / 32) * 34);
    for r in 0..rows {
        for b in 0..(cols / 32) {
            let d_bits = dubu_core::core::f32_to_f16_bits(0.0625 + ((r + b) % 5) as f32 * 0.015625);
            raw_q8_0.extend_from_slice(&d_bits.to_le_bytes());
            for j in 0..32usize {
                let q = (((r * 7 + b * 11 + j * 3) % 25) as i8) - 12;
                raw_q8_0.push(q as u8);
            }
        }
    }
    let rep = dubu_core::core::repack::repack_q8_0(&raw_q8_0, rows, cols).unwrap();
    let (qs_row_stride_u32, scales_per_row_u32) =
        dubu_core::core::repack::q8_0_row_strides(cols, false);
    let qs_bytes: Vec<u8> = bytemuck::cast_slice(&rep.qs).to_vec();
    let sc_bytes: Vec<u8> = bytemuck::cast_slice(&rep.scales).to_vec();

    let unchunked = WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_bytes(&qs_bytes),
        scales: dev.create_u32_from_bytes(&sc_bytes),
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
    };
    let r0 = 64usize;
    let r1 = rows - r0;
    let row_qs_bytes = qs_row_stride_u32 * 4;
    let row_sc_bytes = scales_per_row_u32 * 4;
    let chunked = WeightMatrix::RowChunked {
        chunks: vec![
            WeightMatrix::Q8_0SoA {
                qs: dev.create_u32_from_bytes(&qs_bytes[..r0 * row_qs_bytes]),
                scales: dev.create_u32_from_bytes(&sc_bytes[..r0 * row_sc_bytes]),
                rows: r0,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
            WeightMatrix::Q8_0SoA {
                qs: dev.create_u32_from_bytes(&qs_bytes[r0 * row_qs_bytes..]),
                scales: dev.create_u32_from_bytes(&sc_bytes[r0 * row_sc_bytes..]),
                rows: r1,
                cols,
                qs_row_stride_u32,
                scales_per_row_u32,
            },
        ],
        rows,
        cols,
        dtype: DType::Q8_0,
    };

    for toks in [&[12u32][..], &[120u32][..], &[3, 64, 95, 159][..]] {
        let b = toks.len();
        let o_ref = dev.empty_f32(b * cols);
        let o_chk = dev.empty_f32(b * cols);
        unchunked.embed_gather_tokens(&dev, toks, &o_ref);
        chunked.embed_gather_tokens(&dev, toks, &o_chk);
        let a = dev.read_f32(&o_ref).unwrap();
        let c = dev.read_f32(&o_chk).unwrap();
        for (x, y) in a.iter().zip(c.iter()) {
            assert!((x - y).abs() < 1e-4, "embed mismatch {x} vs {y}");
        }
    }

    let partial = dev.empty_f32(4 * rows);
    for batch in [1usize, 4usize] {
        let x_data: Vec<f32> = (0..batch * cols)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.1)
            .collect();
        let x = dev.create_f32(&x_data);
        let o_ref = dev.empty_f32(batch * rows);
        let o_chk = dev.empty_f32(batch * rows);
        unchunked.linear(&dev, &x, &o_ref, &partial, batch);
        chunked.linear(&dev, &x, &o_chk, &partial, batch);
        let a = dev.read_f32(&o_ref).unwrap();
        let c = dev.read_f32(&o_chk).unwrap();
        for (x, y) in a.iter().zip(c.iter()) {
            assert!(
                (x - y).abs() < 1e-3,
                "linear batch={batch} mismatch {x} vs {y}"
            );
        }
    }
}

#[test]
fn scratch_byte_len_includes_comm_and_hy4_buffers() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let mut frontier = crate::models::config::FrontierConfig::default();
    frontier.hy4.hc_mult = 4;
    frontier.hy4.kv_lora_rank = 64;
    frontier.hy4.q_lora_rank = 64;
    let cfg = ModelConfig {
        arch: crate::models::config::ModelArch::Hy4Flash,
        n_layers: 2,
        hidden_size: 128,
        intermediate_size: 256,
        expert_intermediate_size: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 32,
        vocab_size: 256,
        max_context_len: 512,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_neox: true,
        tie_word_embeddings: false,
        has_qkv_bias: false,
        has_qk_norm: false,
        n_experts: 8,
        n_experts_used: 2,
        frontier,
    };

    let scratch = ExecutionScratch::new(&dev, &cfg, 2);
    let min_expected = (scratch.mm_comm_bf16_rx.byte_len()
        + scratch.hy4_cur.byte_len()
        + scratch.hy4_block_out.byte_len()
        + scratch.hy4_engram_gate.byte_len()
        + scratch.hy4_mtp_h.byte_len()) as u64;
    assert!(scratch.byte_len() >= min_expected);
}

#[test]
fn host_spilled_dense_matrices_match_gpu_across_slot_reuse() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let rows = 64usize;
    let cols = 256usize;
    let batch = 2usize;

    let f32_w: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 13 + 7) % 97) as f32 - 48.0) * 0.015)
        .collect();
    let x_data: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
        .collect();
    let x = dev.create_f32(&x_data);
    let partial = dev.empty_f32(batch * rows * 16);

    // 1. F32
    let f32_bytes: Vec<u8> = bytemuck::cast_slice(&f32_w).to_vec();
    let gpu_f32 = WeightMatrix::F32 {
        buf: dev.create_u32_from_bytes(&f32_bytes),
        rows,
        cols,
    };
    let host_f32 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
        layout: HostMatrixLayout::F32,
        rows,
        cols,
        padded_rows: rows,
        planes: vec![f32_bytes],
    }));

    // 2. Q8_0SoA
    let mut raw_q8 = Vec::with_capacity(rows * (cols / 32) * 34);
    for r in 0..rows {
        let row_q8 = dubu_core::core::quantize_q8_0_row(&f32_w[r * cols..(r + 1) * cols]).unwrap();
        raw_q8.extend_from_slice(&row_q8);
    }
    let rep_q8 = dubu_core::core::repack_q8_0_multi_bytes(&[(&raw_q8, rows)], cols, false).unwrap();
    let gpu_q8 = WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_bytes(&rep_q8.qs),
        scales: dev.create_u32_from_bytes(&rep_q8.scales),
        rows,
        cols,
        qs_row_stride_u32: rep_q8.qs_row_stride_u32,
        scales_per_row_u32: rep_q8.scales_per_row_u32,
    };
    let host_q8 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
        layout: HostMatrixLayout::Q8_0SoA {
            qs_row_stride_u32: rep_q8.qs_row_stride_u32,
            scales_per_row_u32: rep_q8.scales_per_row_u32,
        },
        rows,
        cols,
        padded_rows: rows,
        planes: vec![rep_q8.qs, rep_q8.scales],
    }));

    // 3. Q4KSoA (valid synthetic BlockQ4K bytes: 144 bytes per 256-weight super-block)
    let mut raw_q4k = vec![0u8; rows * (cols / 256) * 144];
    for (i, b) in raw_q4k.as_chunks_mut::<144>().0.iter_mut().enumerate() {
        let d = dubu_core::core::f32_to_f16_bits(0.05 + ((i % 7) as f32) * 0.01).to_le_bytes();
        let dmin = dubu_core::core::f32_to_f16_bits(0.02).to_le_bytes();
        b[0..2].copy_from_slice(&d);
        b[2..4].copy_from_slice(&dmin);
        for (j, slot) in b.iter_mut().enumerate().take(16).skip(4) {
            *slot = ((i * 5 + j) % 63) as u8;
        }
        for (j, slot) in b.iter_mut().enumerate().skip(16) {
            *slot = ((i * 11 + j * 3) & 0xff) as u8;
        }
    }
    let rep_q4k = dubu_core::core::repack_q4_k(&raw_q4k, rows, cols).unwrap();
    let q4k_qs: Vec<u8> = bytemuck::cast_slice(&rep_q4k.qs).to_vec();
    let q4k_sm: Vec<u8> = bytemuck::cast_slice(&rep_q4k.scales_mins).to_vec();
    let gpu_q4k = WeightMatrix::Q4KSoA {
        qs: dev.create_u32_from_bytes(&q4k_qs),
        scales_mins: dev.create_u32_from_bytes(&q4k_sm),
        rows,
        cols,
    };
    let host_q4k = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
        layout: HostMatrixLayout::Q4KSoA,
        rows,
        cols,
        padded_rows: rows,
        planes: vec![q4k_qs, q4k_sm],
    }));

    // 4. UProg24
    let rep_up = dubu_core::core::quantize_uprog24(&f32_w, rows, cols).unwrap();
    let up_hi: Vec<u8> = bytemuck::cast_slice(&rep_up.plane_hi).to_vec();
    let up_lo: Vec<u8> = bytemuck::cast_slice(&rep_up.plane_lo).to_vec();
    let up_sc: Vec<u8> = bytemuck::cast_slice(&rep_up.scales).to_vec();
    let gpu_up = WeightMatrix::UProg24 {
        plane_hi: dev.create_u32_from_bytes(&up_hi),
        plane_lo: dev.create_u32_from_bytes(&up_lo),
        scales: dev.create_u32_from_bytes(&up_sc),
        rows,
        cols,
        padded_rows: rep_up.padded_rows,
    };
    let host_up = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
        layout: HostMatrixLayout::UProg24,
        rows,
        cols,
        padded_rows: rep_up.padded_rows,
        planes: vec![up_hi, up_lo, up_sc],
    }));

    // 5. U3Sliced
    let rep_u3 = dubu_core::core::quantize_u3_sliced(&f32_w, rows, cols).unwrap();
    let u3_b2: Vec<u8> = bytemuck::cast_slice(&rep_u3.plane_b2).to_vec();
    let u3_b1: Vec<u8> = bytemuck::cast_slice(&rep_u3.plane_b1).to_vec();
    let u3_sc: Vec<u8> = bytemuck::cast_slice(&rep_u3.scales).to_vec();
    let gpu_u3 = WeightMatrix::U3Sliced {
        plane_b2: dev.create_u32_from_bytes(&u3_b2),
        plane_b1: dev.create_u32_from_bytes(&u3_b1),
        scales: dev.create_u32_from_bytes(&u3_sc),
        rows,
        cols,
        padded_rows: rep_u3.padded_rows,
    };
    let host_u3 = WeightMatrix::HostSpilled(Box::new(HostSpilledMatrix {
        layout: HostMatrixLayout::U3Sliced,
        rows,
        cols,
        padded_rows: rep_u3.padded_rows,
        planes: vec![u3_b2, u3_b1, u3_sc],
    }));

    let cases = [
        ("F32", &gpu_f32, &host_f32),
        ("Q8_0SoA", &gpu_q8, &host_q8),
        ("Q4KSoA", &gpu_q4k, &host_q4k),
        ("UProg24", &gpu_up, &host_up),
        ("U3Sliced", &gpu_u3, &host_u3),
    ];

    // Cycle 8 consecutive linear dispatches across formats so staging slots are rewritten
    // repeatedly without corruption and match GPU-resident execution bit-for-bit/within 1e-4.
    let mut refs = Vec::with_capacity(cases.len());
    for (name, gpu, host) in &cases {
        assert_eq!(host.gpu_bytes(), 0, "{name} host_spilled gpu_bytes != 0");
        assert!(host.host_bytes() > 0, "{name} host_spilled host_bytes == 0");
        let out_gpu = dev.empty_f32(batch * rows);
        gpu.linear(&dev, &x, &out_gpu, &partial, batch);
        refs.push(dev.read_f32(&out_gpu).unwrap());
    }

    for iter in 0..8usize {
        let ci = iter % cases.len();
        let (name, _gpu, host) = &cases[ci];
        let out_host = dev.empty_f32(batch * rows);
        host.linear(&dev, &x, &out_host, &partial, batch);
        let got = dev.read_f32(&out_host).unwrap();
        let expected = &refs[ci];
        let max_err = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "{name} iter={iter} host-spilled linear drifted: max_err={max_err}"
        );
    }
}

#[test]
fn weight_matrix_to_host_f32_roundtrips_without_double_fwht() {
    let dev = Device::init(BackendPreference::Auto).unwrap();
    let rows = 8usize;
    let cols = 64usize;
    let vals: Vec<f32> = (0..rows * cols)
        .map(|i| ((i as f32) * 0.137).sin() * 0.8 + ((i as f32) * 0.041).cos() * 0.3)
        .collect();

    // F32 exact round-trip
    let m_f32 = WeightMatrix::F32 {
        buf: dev.create_f32(&vals),
        rows,
        cols,
    };
    let got_f32 = m_f32.to_host_f32(&dev).unwrap();
    let err_f32 = vals
        .iter()
        .zip(&got_f32)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_f32 < 1e-6, "F32 to_host_f32 err={err_f32}");

    // Q8_0SoA round-trip
    let mut raw_q8 = Vec::new();
    let mut expected_q8 = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let rb = dubu_core::core::quantize_q8_0_row(&vals[r * cols..(r + 1) * cols]).unwrap();
        dubu_core::core::dequantize_row(
            DType::Q8_0,
            &rb,
            &mut expected_q8[r * cols..(r + 1) * cols],
        )
        .unwrap();
        raw_q8.extend_from_slice(&rb);
    }
    let rep_q8 = dubu_core::core::repack::repack_q8_0(&raw_q8, rows, cols).unwrap();
    let (qstr, sstr) = dubu_core::core::repack::q8_0_row_strides(cols, false);
    let m_q8 = WeightMatrix::Q8_0SoA {
        qs: dev.create_u32_from_bytes(bytemuck::cast_slice(&rep_q8.qs)),
        scales: dev.create_u32_from_bytes(bytemuck::cast_slice(&rep_q8.scales)),
        rows,
        cols,
        qs_row_stride_u32: qstr,
        scales_per_row_u32: sstr,
    };
    let got_q8 = m_q8.to_host_f32(&dev).unwrap();
    let err_q8 = expected_q8
        .iter()
        .zip(&got_q8)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_q8 < 1e-5, "Q8_0SoA to_host_f32 err={err_q8}");

    // U8H round-trip: must return un-rotated standard-space weights (no double inverse FWHT).
    let rep_u8h = dubu_core::core::quantize_u8_h(&vals, rows, cols).unwrap();
    let m_u8h = WeightMatrix::U8H {
        qs: dev.create_u32(&rep_u8h.qs),
        scales: dev.create_u32(&rep_u8h.scales),
        rows,
        cols,
        padded_rows: rep_u8h.padded_rows,
    };
    let got_u8h = m_u8h.to_host_f32(&dev).unwrap();
    let err_u8h = vals
        .iter()
        .zip(&got_u8h)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(err_u8h < 0.05, "U8H to_host_f32 err={err_u8h}");
}
