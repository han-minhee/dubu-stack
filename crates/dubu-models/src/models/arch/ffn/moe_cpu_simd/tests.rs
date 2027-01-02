use super::*;
use dubu_core::core::quant::{
    dequantize_q4_0_row, dequantize_q4_k_row, quantize_q4_0_row, quantize_q4_k_row,
    quantize_q8_0_row,
};
use dubu_core::core::repack::repack_q8_0_multi_bytes;
use dubu_core::core::rowquad::{
    dequantize_u2_i8_row, dequantize_u3_sliced_row, dequantize_uprog24_row, quantize_u2_i8,
    quantize_u3_sliced, quantize_uprog24,
};

struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_f32(&mut self, scale: f32) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((self.0 >> 33) as f32) / (u32::MAX as f32 / 2.0) - 0.5;
        u * scale * 2.0
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32(scale)).collect()
    }
}

#[allow(clippy::too_many_arguments)]
fn scalar_moe_ref(
    gate_deq: &[f32],
    up_deq: &[f32],
    down_deq: &[f32],
    x: &[f32],
    top_idx: &[u32],
    top_w: &[f32],
    batch: usize,
    in_dim: usize,
    d_ff: usize,
    k: usize,
    act_kind: u32,
    p0: f32,
    p1: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * in_dim];
    for t in 0..batch {
        let xt = &x[t * in_dim..(t + 1) * in_dim];
        for s in 0..k {
            let e = top_idx[t * k + s] as usize;
            let w = top_w[t * k + s];
            let mut act = vec![0.0f32; d_ff];
            for j in 0..d_ff {
                let g_row = &gate_deq[(e * d_ff + j) * in_dim..][..in_dim];
                let u_row = &up_deq[(e * d_ff + j) * in_dim..][..in_dim];
                let g: f32 = g_row.iter().zip(xt).map(|(a, b)| a * b).sum();
                let u: f32 = u_row.iter().zip(xt).map(|(a, b)| a * b).sum();
                act[j] = moe_act_apply(g, u, p0, p1, act_kind);
            }
            for c in 0..in_dim {
                let d_row = &down_deq[(e * in_dim + c) * d_ff..][..d_ff];
                let y: f32 = d_row.iter().zip(&act).map(|(a, b)| a * b).sum();
                out[t * in_dim + c] += w * y;
            }
        }
    }
    out
}

fn make_f32_proj(src: &[f32], n_exp: usize, rows: usize, cols: usize) -> HostSpilledMoeProj {
    HostSpilledMoeProj {
        layout: HostMoeLayout::F32,
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: rows,
        planes: vec![bytemuck::cast_slice(src).to_vec()],
    }
}

fn make_q8_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let total_rows = n_exp * rows;
    let mut raw_q8 = Vec::new();
    let mut deq = vec![0.0f32; total_rows * cols];
    for r in 0..total_rows {
        let enc = quantize_q8_0_row(&src[r * cols..(r + 1) * cols]).unwrap();
        dubu_core::core::quant::dequantize_q8_0_row(&enc, &mut deq[r * cols..(r + 1) * cols])
            .unwrap();
        raw_q8.extend_from_slice(&enc);
    }
    let rep = repack_q8_0_multi_bytes(&[(&raw_q8, total_rows)], cols, false).unwrap();
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::Q8_0SoA {
            qs_row_stride_u32: rep.qs_row_stride_u32,
            scales_per_row_u32: rep.scales_per_row_u32,
        },
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: rows,
        planes: vec![rep.qs, rep.scales],
    };
    (proj, deq)
}

fn make_uprog_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let mut phi = Vec::new();
    let mut plo = Vec::new();
    let mut psc = Vec::new();
    let mut padded = 0usize;
    let mut deq = vec![0.0f32; n_exp * rows * cols];
    for e in 0..n_exp {
        let rep =
            quantize_uprog24(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols).unwrap();
        padded = rep.padded_rows;
        for r in 0..rows {
            dequantize_uprog24_row(
                &rep,
                r,
                &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
                false,
            )
            .unwrap();
        }
        phi.extend_from_slice(&rep.plane_hi);
        plo.extend_from_slice(&rep.plane_lo);
        psc.extend_from_slice(&rep.scales);
    }
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::UProg24,
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: padded,
        planes: vec![
            bytemuck::cast_slice(&phi).to_vec(),
            bytemuck::cast_slice(&plo).to_vec(),
            bytemuck::cast_slice(&psc).to_vec(),
        ],
    };
    (proj, deq)
}

fn make_u3_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let mut pb2 = Vec::new();
    let mut pb1 = Vec::new();
    let mut psc = Vec::new();
    let mut padded = 0usize;
    let mut deq = vec![0.0f32; n_exp * rows * cols];
    for e in 0..n_exp {
        let rep =
            quantize_u3_sliced(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols).unwrap();
        padded = rep.padded_rows;
        for r in 0..rows {
            dequantize_u3_sliced_row(
                &rep,
                r,
                &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
                false,
            )
            .unwrap();
        }
        pb2.extend_from_slice(&rep.plane_b2);
        pb1.extend_from_slice(&rep.plane_b1);
        psc.extend_from_slice(&rep.scales);
    }
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::U3Sliced,
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: padded,
        planes: vec![
            bytemuck::cast_slice(&pb2).to_vec(),
            bytemuck::cast_slice(&pb1).to_vec(),
            bytemuck::cast_slice(&psc).to_vec(),
        ],
    };
    (proj, deq)
}

fn make_u2_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let mut pb2 = Vec::new();
    let mut psc = Vec::new();
    let mut padded = 0usize;
    let mut deq = vec![0.0f32; n_exp * rows * cols];
    for e in 0..n_exp {
        let rep = quantize_u2_i8(&src[e * rows * cols..(e + 1) * rows * cols], rows, cols).unwrap();
        padded = rep.padded_rows;
        for r in 0..rows {
            dequantize_u2_i8_row(
                &rep,
                r,
                &mut deq[(e * rows + r) * cols..(e * rows + r + 1) * cols],
            )
            .unwrap();
        }
        pb2.extend_from_slice(&rep.plane_b2);
        psc.extend_from_slice(&rep.scales);
    }
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::U2I8,
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: padded,
        planes: vec![
            bytemuck::cast_slice(&pb2).to_vec(),
            bytemuck::cast_slice(&psc).to_vec(),
        ],
    };
    (proj, deq)
}

fn make_q4_0_raw_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let total_rows = n_exp * rows;
    let mut raw = Vec::new();
    let mut deq = vec![0.0f32; total_rows * cols];
    for r in 0..total_rows {
        let enc = quantize_q4_0_row(&src[r * cols..(r + 1) * cols]).unwrap();
        dequantize_q4_0_row(&enc, &mut deq[r * cols..(r + 1) * cols]).unwrap();
        raw.extend_from_slice(&enc);
    }
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::GgmlRaw { dtype: DType::Q4_0 },
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: rows,
        planes: vec![raw],
    };
    (proj, deq)
}

fn make_q4_k_raw_proj(
    src: &[f32],
    n_exp: usize,
    rows: usize,
    cols: usize,
) -> (HostSpilledMoeProj, Vec<f32>) {
    let total_rows = n_exp * rows;
    let mut raw = Vec::new();
    let mut deq = vec![0.0f32; total_rows * cols];
    for r in 0..total_rows {
        let enc = quantize_q4_k_row(&src[r * cols..(r + 1) * cols]).unwrap();
        dequantize_q4_k_row(&enc, &mut deq[r * cols..(r + 1) * cols]).unwrap();
        raw.extend_from_slice(&enc);
    }
    let proj = HostSpilledMoeProj {
        layout: HostMoeLayout::GgmlRaw { dtype: DType::Q4_K },
        n_experts: n_exp,
        rows_per_expert: rows,
        cols,
        padded_rows: rows,
        planes: vec![raw],
    };
    (proj, deq)
}

#[test]
fn hybrid_cpu_moe_env_policy() {
    assert!(!should_use_hybrid_cpu_moe_for(true, None));
    assert!(should_use_hybrid_cpu_moe_for(false, None));
    assert!(should_use_hybrid_cpu_moe_for(true, Some("1")));
    assert!(!should_use_hybrid_cpu_moe_for(false, Some("0")));

    // Roofline-gated auto mode: UMA stays on GPU; discrete RTX 5090 class
    // picks CPU for low batch (B=1, B=16) and flips to GPU for huge batch.
    assert!(!should_use_hybrid_cpu_moe_rooflined_for(
        true,
        215.0,
        59.0,
        1,
        2,
        "avx512f",
        Some("auto")
    ));
    assert!(should_use_hybrid_cpu_moe_rooflined_for(
        false,
        1790.0,
        290.0,
        1,
        2,
        "avx512f",
        Some("auto")
    ));
    assert!(should_use_hybrid_cpu_moe_rooflined_for(
        false,
        1790.0,
        290.0,
        16,
        2,
        "avx512f",
        Some("auto")
    ));
    assert!(!should_use_hybrid_cpu_moe_rooflined_for(
        false,
        1790.0,
        290.0,
        64,
        2,
        "avx512f",
        Some("auto")
    ));
    assert!(should_use_hybrid_cpu_moe_rooflined_for(
        true,
        215.0,
        59.0,
        64,
        2,
        "avx512f",
        Some("1")
    ));
    assert!(!should_use_hybrid_cpu_moe_rooflined_for(
        false,
        1790.0,
        290.0,
        1,
        2,
        "avx512f",
        Some("0")
    ));
    assert!(should_use_hybrid_cpu_moe_rooflined_for(
        false, 1790.0, 290.0, 64, 2, "avx512f", None
    ));
    assert!(!should_use_hybrid_cpu_moe_rooflined_for(
        true, 215.0, 59.0, 1, 2, "avx512f", None
    ));
    assert!(matches!(
        detected_cpu_isa(),
        "avx512f" | "avx2+fma+f16c" | "avx2+fma" | "neon+dotprod" | "neon" | "portable"
    ));
}

#[test]
fn cpu_moe_simd_parity_all_variants() {
    let (n_exp, in_dim, d_ff, k) = (6usize, 256usize, 256usize, 2usize);
    let mut rng = Lcg::new(20261230);
    let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.15);
    let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.15);
    let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.15);

    let f32_trio = (
        make_f32_proj(&gate_f32, n_exp, d_ff, in_dim),
        make_f32_proj(&up_f32, n_exp, d_ff, in_dim),
        make_f32_proj(&down_f32, n_exp, in_dim, d_ff),
    );
    let (q8_g, q8_gd) = make_q8_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (q8_u, q8_ud) = make_q8_proj(&up_f32, n_exp, d_ff, in_dim);
    let (q8_d, q8_dd) = make_q8_proj(&down_f32, n_exp, in_dim, d_ff);
    let (up24_g, up24_gd) = make_uprog_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (up24_u, up24_ud) = make_uprog_proj(&up_f32, n_exp, d_ff, in_dim);
    let (up24_d, up24_dd) = make_uprog_proj(&down_f32, n_exp, in_dim, d_ff);
    let (u3_g, u3_gd) = make_u3_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (u3_u, u3_ud) = make_u3_proj(&up_f32, n_exp, d_ff, in_dim);
    let (u3_d, u3_dd) = make_u3_proj(&down_f32, n_exp, in_dim, d_ff);
    let (u2_g, u2_gd) = make_u2_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (u2_u, u2_ud) = make_u2_proj(&up_f32, n_exp, d_ff, in_dim);
    let (u2_d, u2_dd) = make_u2_proj(&down_f32, n_exp, in_dim, d_ff);
    let (q4_g, q4_gd) = make_q4_0_raw_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (q4_u, q4_ud) = make_q4_0_raw_proj(&up_f32, n_exp, d_ff, in_dim);
    let (q4_d, q4_dd) = make_q4_0_raw_proj(&down_f32, n_exp, in_dim, d_ff);
    let (q4k_g, q4k_gd) = make_q4_k_raw_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (q4k_u, q4k_ud) = make_q4_k_raw_proj(&up_f32, n_exp, d_ff, in_dim);
    let (q4k_d, q4k_dd) = make_q4_k_raw_proj(&down_f32, n_exp, in_dim, d_ff);

    type TrioVariant<'a> = (
        &'a str,
        &'a HostSpilledMoeProj,
        &'a HostSpilledMoeProj,
        &'a HostSpilledMoeProj,
        &'a [f32],
        &'a [f32],
        &'a [f32],
        f32,
    );
    let variants: Vec<TrioVariant<'_>> = vec![
        (
            "F32",
            &f32_trio.0,
            &f32_trio.1,
            &f32_trio.2,
            &gate_f32,
            &up_f32,
            &down_f32,
            1e-4,
        ),
        ("Q8_0SoA", &q8_g, &q8_u, &q8_d, &q8_gd, &q8_ud, &q8_dd, 1e-2),
        (
            "UProg24", &up24_g, &up24_u, &up24_d, &up24_gd, &up24_ud, &up24_dd, 1e-2,
        ),
        (
            "U3Sliced", &u3_g, &u3_u, &u3_d, &u3_gd, &u3_ud, &u3_dd, 1e-2,
        ),
        ("U2I8", &u2_g, &u2_u, &u2_d, &u2_gd, &u2_ud, &u2_dd, 1e-2),
        (
            "GgmlRaw_Q4_0",
            &q4_g,
            &q4_u,
            &q4_d,
            &q4_gd,
            &q4_ud,
            &q4_dd,
            1e-2,
        ),
        (
            "GgmlRaw_Q4_K",
            &q4k_g,
            &q4k_u,
            &q4k_d,
            &q4k_gd,
            &q4k_ud,
            &q4k_dd,
            1e-2,
        ),
    ];

    for batch in [1usize, 4usize, 16usize] {
        let x = rng.vec(batch * in_dim, 0.25);
        let mut top_idx = Vec::with_capacity(batch * k);
        let mut top_w = Vec::with_capacity(batch * k);
        for t in 0..batch {
            top_idx.push(((t * 2 + 1) % n_exp) as u32);
            top_idx.push(((t * 2 + 4) % n_exp) as u32);
            top_w.push(0.65);
            top_w.push(0.35);
        }
        for (name, g, u, d, gd, ud, dd, tol) in &variants {
            let got = try_eval_host_spilled_moe_cpu(
                g, u, d, &x, &top_idx, &top_w, batch, in_dim, d_ff, k, 0, 0.0, 0.0,
            )
            .unwrap_or_else(|| panic!("{name} returned None"));
            let expected = scalar_moe_ref(
                gd, ud, dd, &x, &top_idx, &top_w, batch, in_dim, d_ff, k, 0, 0.0, 0.0,
            );
            let max_err = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < *tol,
                "{name} batch={batch} max_abs_err={max_err} >= {tol}"
            );
        }
    }

    // Verify all activation kinds on F32.
    let x = rng.vec(in_dim, 0.35);
    let top_idx = [1u32, 3u32];
    let top_w = [0.6f32, 0.4f32];
    let acts: &[(u32, f32, f32)] = &[
        (0, 0.0, 0.0),
        (1, 1.702, 7.0),
        (2, 2.0, 4.0),
        (3, 0.0, 5.0),
        (4, 0.0, 6.0),
        (5, 0.0, 4.0),
        (ACT_KIND_GEGLU, 0.0, 0.0),
    ];
    for &(act_kind, p0, p1) in acts {
        let got = try_eval_host_spilled_moe_cpu(
            &f32_trio.0,
            &f32_trio.1,
            &f32_trio.2,
            &x,
            &top_idx,
            &top_w,
            1,
            in_dim,
            d_ff,
            k,
            act_kind,
            p0,
            p1,
        )
        .unwrap();
        let expected = scalar_moe_ref(
            &gate_f32, &up_f32, &down_f32, &x, &top_idx, &top_w, 1, in_dim, d_ff, k, act_kind, p0,
            p1,
        );
        let max_err = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "act_kind={act_kind} max_abs_err={max_err}");
    }
}

#[test]
fn bench_hybrid_cpu_moe_vs_pcie_staging() {
    let (n_exp, in_dim, d_ff, k) = (8usize, 512usize, 512usize, 2usize);
    let iters = 5usize;
    let isa = detected_cpu_isa();
    let mut rng = Lcg::new(42);
    let gate_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
    let up_f32 = rng.vec(n_exp * d_ff * in_dim, 0.08);
    let down_f32 = rng.vec(n_exp * in_dim * d_ff, 0.08);
    let x1 = rng.vec(in_dim, 0.2);
    let top_idx1 = [1u32, 5u32];
    let top_w1 = [0.6f32, 0.4f32];

    let batch_p = 16usize;
    let x16 = rng.vec(batch_p * in_dim, 0.2);
    let mut top_idx16 = Vec::with_capacity(batch_p * k);
    let mut top_w16 = Vec::with_capacity(batch_p * k);
    let mut exp_counts = vec![0usize; n_exp];
    for t in 0..batch_p {
        let e0 = t % n_exp;
        let e1 = (t + 3) % n_exp;
        top_idx16.push(e0 as u32);
        top_idx16.push(e1 as u32);
        exp_counts[e0] += 1;
        exp_counts[e1] += 1;
        top_w16.push(0.6);
        top_w16.push(0.4);
    }
    let chunk_loads_16: usize = exp_counts.iter().map(|c| c.div_ceil(4)).sum();
    let reuse_16 = (batch_p * k) as f64 / chunk_loads_16.max(1) as f64;

    let (q8_g, _) = make_q8_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (q8_u, _) = make_q8_proj(&up_f32, n_exp, d_ff, in_dim);
    let (q8_d, _) = make_q8_proj(&down_f32, n_exp, in_dim, d_ff);
    let (up24_g, _) = make_uprog_proj(&gate_f32, n_exp, d_ff, in_dim);
    let (up24_u, _) = make_uprog_proj(&up_f32, n_exp, d_ff, in_dim);
    let (up24_d, _) = make_uprog_proj(&down_f32, n_exp, in_dim, d_ff);

    for (label, g, u, d) in [
        ("Q8_0SoA", &q8_g, &q8_u, &q8_d),
        ("UProg24", &up24_g, &up24_u, &up24_d),
    ] {
        let bytes_per_exp =
            ((g.host_bytes() + u.host_bytes() + d.host_bytes()) as f64) / (n_exp as f64);
        let active_bytes_1 = bytes_per_exp * (k as f64);
        let t0 = std::time::Instant::now();
        let mut acc1 = 0.0f32;
        for _ in 0..iters {
            let out = try_eval_host_spilled_moe_cpu(
                g, u, d, &x1, &top_idx1, &top_w1, 1, in_dim, d_ff, k, 0, 0.0, 0.0,
            )
            .unwrap();
            acc1 += out[0];
        }
        let ms1 = (t0.elapsed().as_secs_f64() * 1e3) / (iters as f64);
        let gbs1 = (active_bytes_1 / 1e9) / (ms1 / 1e3);
        let pcie4_ms1 = (active_bytes_1 / 16e9) * 1e3;

        let dram_bytes_16 = bytes_per_exp * (chunk_loads_16 as f64);
        let logical_bytes_16 = bytes_per_exp * ((batch_p * k) as f64);
        let t1 = std::time::Instant::now();
        let mut acc16 = 0.0f32;
        for _ in 0..iters {
            let out = try_eval_host_spilled_moe_cpu(
                g, u, d, &x16, &top_idx16, &top_w16, batch_p, in_dim, d_ff, k, 0, 0.0, 0.0,
            )
            .unwrap();
            acc16 += out[0];
        }
        let ms16 = (t1.elapsed().as_secs_f64() * 1e3) / (iters as f64);
        let dram_gbs16 = (dram_bytes_16 / 1e9) / (ms16 / 1e3);
        let eff_gbs16 = (logical_bytes_16 / 1e9) / (ms16 / 1e3);
        println!(
            "hybrid_cpu_moe [{label}] isa={isa} | B=1 active={:.2} MiB cpu={ms1:.3} ms ({gbs1:.1} GB/s, pcie4={pcie4_ms1:.3} ms) | B=16 grouped cpu={ms16:.3} ms (dram={dram_gbs16:.1} GB/s, eff={eff_gbs16:.1} GB/s, reuse={reuse_16:.2}x) | chk={acc1:.4}/{acc16:.4}",
            active_bytes_1 / (1024.0 * 1024.0),
        );
    }
}
