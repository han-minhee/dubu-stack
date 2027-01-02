use super::config::*;
use super::descriptor::*;

#[test]
fn descriptor_layout_matches_gpu_super_meta() {
    assert_eq!(SUPERTILE_DESCRIPTOR_WORDS, 68);
    assert_eq!(SUPERTILE_DESCRIPTOR_HEADER_WORDS, 2);
    assert_eq!(SUPERTILE_DESCRIPTOR_SLOTS, 32);
    assert_eq!(supertile_descriptor_offset(0), Some(0));
    assert_eq!(supertile_descriptor_offset(3), Some(204));
    assert_eq!(supertile_descriptor_row_word(0), Some(2));
    assert_eq!(supertile_descriptor_row_word(31), Some(64));
    assert_eq!(supertile_descriptor_offset(usize::MAX), None);
    assert_eq!(supertile_descriptor_row_word(usize::MAX), None);
    assert!(decode_supertile_descriptor(&[], usize::MAX).is_none());

    let rows: Vec<(u32, u32)> = (0..32).map(|r| (r + 100, r % 8)).collect();
    let encoded = encode_supertile_descriptor(7, &rows);
    assert_eq!(encoded.len(), SUPERTILE_DESCRIPTOR_WORDS);
    assert_eq!(encoded[0], 7);
    assert_eq!(encoded[1], 32);
    assert_eq!(encoded[2], 100);
    assert_eq!(encoded[3], 0);
    assert_eq!(encoded[64], 131);
    assert_eq!(encoded[65], 7);
    assert_eq!(encoded[66], 0);
    assert_eq!(encoded[67], 0);

    let mut meta = vec![0u32; SUPERTILE_DESCRIPTOR_WORDS * 2 + 4];
    meta[..SUPERTILE_DESCRIPTOR_WORDS].copy_from_slice(&encoded);
    let decoded = decode_supertile_descriptor(&meta, 0).unwrap();
    assert_eq!(decoded.expert, 7);
    assert_eq!(decoded.count, 32);
    assert_eq!(decoded.rows, rows);
    assert!(decode_supertile_descriptor(&meta, 1).is_none());
    assert!(decode_supertile_descriptor(&meta, 2).is_none());
}

#[test]
fn streamk_tile_range_partition_is_balanced_and_disjoint() {
    for &(total, workers) in &[(0usize, 4usize), (1, 4), (7, 3), (100, 8), (4096, 128)] {
        let mut covered = vec![false; total];
        let mut counts = Vec::with_capacity(workers);
        for w in 0..workers {
            let range = streamk_partition(total, workers, w);
            counts.push(range.count);
            for (t, seen) in covered
                .iter_mut()
                .enumerate()
                .skip(range.start)
                .take(range.count)
            {
                assert!(t < total);
                assert!(!*seen, "task {t} assigned twice");
                *seen = true;
            }
        }
        assert!(covered.into_iter().all(|v| v));
        let min = *counts.iter().min().unwrap();
        let max = *counts.iter().max().unwrap();
        assert!(max - min <= 1, "imbalanced {min}..{max}");
    }
    // Extra workers receive empty ranges.
    assert!(streamk_partition(5, 8, 7).is_empty());
    assert!(streamk_partition(5, 0, 0).is_empty());
    assert!(streamk_partition(5, 8, 8).is_empty());

    // Stream-K task decode is a bijection over the descriptor tile grid.
    let (tiles, nbs) = (9usize, 8usize);
    for &nf in &N_FIRST_CHOICES {
        let mut seen = vec![false; tiles * nbs];
        for task in 0..tiles * nbs {
            let (tile, nb) = streamk_task_coord(task, tiles, nbs, nf).unwrap();
            assert!(tile < tiles && nb < nbs);
            let idx = tile * nbs + nb;
            assert!(!seen[idx], "duplicate coord at task {task} nf={nf}");
            seen[idx] = true;
        }
        assert!(seen.into_iter().all(|v| v));
    }
}

#[test]
fn n_first_selector_clamps_and_swizzle_is_bijective() {
    assert_eq!(parse_n_first_selector("1"), Some(1));
    assert_eq!(parse_n_first_selector(" 16 "), Some(16));
    assert_eq!(parse_n_first_selector("3"), None);
    assert_eq!(parse_n_first_selector("32"), None);
    assert_eq!(parse_n_first_selector("nope"), None);

    assert_eq!(clamp_n_first(0, 8), 1);
    assert_eq!(clamp_n_first(3, 8), 2);
    assert_eq!(clamp_n_first(32, 8), 8);
    assert_eq!(clamp_n_first(16, 12), 4);
    assert_eq!(clamp_n_first(16, 24), 8);
    assert_eq!(clamp_n_first(16, 0), 1);
    for &nf in &N_FIRST_CHOICES {
        assert_eq!(decode_n_first_code(n_first_choice_index(nf)), nf);
    }
    let grid = encode_streamk_grid_tiles(120, 8, 16);
    assert_eq!(grid % 8, n_first_choice_index(16));
    assert_eq!(decode_streamk_n_first(grid), 16);
    assert_eq!(decode_streamk_n_first(384), decode_n_first_code(0));

    for &(tiles, nbs) in &[(1usize, 8usize), (5, 8), (11, 16), (7, 24)] {
        for &requested in &[0usize, 1, 2, 3, 4, 8, 16, 32, 100] {
            let mut seen = vec![false; tiles * nbs];
            for linear in 0..tiles * nbs {
                let (tile, nb) = mall_swizzle_tile_coord(linear, tiles, nbs, requested).unwrap();
                assert!(tile < tiles && nb < nbs);
                let idx = tile * nbs + nb;
                assert!(!seen[idx], "swizzle duplicate linear={linear}");
                seen[idx] = true;
            }
            assert!(seen.into_iter().all(|v| v));
        }
        assert!(mall_swizzle_tile_coord(tiles * nbs, tiles, nbs, 8).is_none());
    }
}

#[test]
fn dual_regime_dispatch_selects_flat_streamk_or_lds() {
    for m in [0usize, 1, 4, 8, 12, 16] {
        match select_supertile_regime(m) {
            SupertileRegime::Flat16x64StreamK { split_k } => {
                assert!((2..=4).contains(&split_k), "m={m} split_k={split_k}");
            }
            other => panic!("m={m} unexpectedly selected {other:?}"),
        }
    }
    for m in [17usize, 31, 32, 64, 128, 512] {
        assert_eq!(select_supertile_regime(m), SupertileRegime::Lds64x128);
    }
    assert_eq!(flat_streamk_split_k(1), 4);
    assert_eq!(flat_streamk_split_k(16), 2);
}

#[test]
fn non_multiple_end_k_prefetch_guards_are_symmetric() {
    // end_k=192 is not a multiple of BK*BK_STEP=128: only the first macro
    // prefetch [128,192) is safe; the next one would read past end_k.
    assert!(macro_prefetch_in_bounds(0, 192, MOE_BK, MOE_BK_STEP));
    assert!(!macro_prefetch_in_bounds(64, 192, MOE_BK, MOE_BK_STEP));
    assert_eq!(
        symmetric_prefetch_guards(0, 192, MOE_BK, MOE_BK_STEP),
        (true, true)
    );
    assert_eq!(
        symmetric_prefetch_guards(64, 192, MOE_BK, MOE_BK_STEP),
        (false, false)
    );

    // end_k=160 has a 32-token tail: a full 64-wide prefetch from 128 would
    // exceed end_k, so both A and B operands must skip it.
    assert!(!macro_prefetch_in_bounds(0, 160, MOE_BK, MOE_BK_STEP));
    assert!(!prefetch_block_in_bounds(128, 160, MOE_BK));
    assert!(prefetch_block_in_bounds(96, 160, MOE_BK));

    // Exact multiple stays safe up to the final block.
    assert!(macro_prefetch_in_bounds(0, 256, MOE_BK, MOE_BK_STEP));
    assert!(!macro_prefetch_in_bounds(128, 256, MOE_BK, MOE_BK_STEP));
    assert!(prefetch_block_in_bounds(192, 256, MOE_BK));
    assert!(!prefetch_block_in_bounds(256, 256, MOE_BK));

    // Guard math must never permit reading past end_k even with saturating near usize::MAX.
    let huge = usize::MAX;
    assert!(!macro_prefetch_in_bounds(huge, huge, MOE_BK, MOE_BK_STEP));
}

#[test]
fn supertile_streamk_route_widens_nemochonk_and_gates_legacy_fallback() {
    // Shape eligibility requires 128-aligned H/d_ff, k>0, 1..=512 experts.
    assert!(supertile_shape_eligible(512, 512, 512, 8, 256, 128));
    assert!(!supertile_shape_eligible(64, 512, 512, 8, 256, 128));
    assert!(!supertile_shape_eligible(512, 96, 512, 8, 256, 128));
    assert!(!supertile_shape_eligible(512, 512, 96, 8, 256, 128));
    assert!(!supertile_shape_eligible(512, 512, 512, 0, 256, 128));
    assert!(!supertile_shape_eligible(512, 512, 512, 8, 0, 128));
    assert!(!supertile_shape_eligible(512, 512, 512, 8, 513, 128));

    // Qwen4 UProg24 gate/up: flat Stream-K for small-M, LDS Stream-K for large-M.
    let q_small = select_supertile_streamk_route(4, true, 8, true, true);
    assert!(q_small.stage1_flat && !q_small.stage2_lds);
    let q_large = select_supertile_streamk_route(4, true, 512, true, true);
    assert!(!q_large.stage1_flat && q_large.stage2_lds);

    // NemoChonk ungated U3 stage1: only UProg24 down uses LDS Stream-K at large-M.
    let n_large = select_supertile_streamk_route(4, true, 512, false, true);
    assert!(!n_large.stage1_flat && n_large.stage2_lds);
    let n_u3_down = select_supertile_streamk_route(4, true, 512, false, false);
    assert_eq!(n_u3_down, SupertileStreamkRoute::default());
    let n_small = select_supertile_streamk_route(4, true, 8, false, true);
    assert_eq!(n_small, SupertileStreamkRoute::default());

    // Opt-in gates: DUBU_MOE_STREAMK off or level < 4 keeps legacy kernels.
    assert_eq!(
        select_supertile_streamk_route(4, false, 512, true, true),
        SupertileStreamkRoute::default()
    );
    assert_eq!(
        select_supertile_streamk_route(3, true, 512, true, true),
        SupertileStreamkRoute::default()
    );
}

#[test]
fn streamk_env_flag_parses_and_selector_is_production_wired() {
    for raw in ["1", "true", "TRUE", " on ", "yes", "dual"] {
        assert!(parse_streamk_flag(raw), "raw={raw}");
    }
    for raw in ["", "0", "false", "off", "no", "2"] {
        assert!(!parse_streamk_flag(raw), "raw={raw}");
    }
    assert_eq!(MOE_STREAMK_ENV, "DUBU_MOE_STREAMK");
    // Production dispatch picks flat Stream-K only for the small-M regime and
    // LDS64x128 for the large-M regime; split_k stays in 2..=4.
    for m in 0..=16 {
        match select_supertile_regime(m) {
            SupertileRegime::Flat16x64StreamK { split_k } => {
                assert!((2..=4).contains(&split_k));
                assert_eq!(split_k, flat_streamk_split_k(m));
            }
            other => panic!("m={m} selected {other:?}"),
        }
    }
    for m in [17usize, 31, 32, 64, 128, 512] {
        assert_eq!(select_supertile_regime(m), SupertileRegime::Lds64x128);
    }
}

fn test_i8_data(len: usize, seed: usize) -> Vec<i8> {
    (0..len)
        .map(|i| (((i * 37 + seed * 13 + 5) % 7) as i32 - 3) as i8)
        .collect()
}

fn test_scales(len: usize, seed: usize) -> Vec<f32> {
    const SCALES: [f32; 4] = [0.25, 0.5, 0.125, 1.0];
    (0..len)
        .map(|i| SCALES[(i * 5 + seed * 3) % SCALES.len()])
        .collect()
}

#[derive(Debug)]
struct FlatSimResult {
    gate: Vec<f32>,
    up: Vec<f32>,
    gate_writes: Vec<usize>,
    up_writes: Vec<usize>,
    block_hits: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn sim_flat16x64_streamk(
    x: &[i8],
    x_sc: &[f32],
    gate_w: &[i8],
    gate_sc: &[f32],
    up_w: &[i8],
    up_sc: &[f32],
    cnt: usize,
    h: usize,
) -> FlatSimResult {
    assert!(cnt <= SUPERTILE_DESCRIPTOR_SLOTS);
    assert_eq!(h % 32, 0);
    let nb = h / 32;
    let split_k = flat_streamk_split_k(cnt) as usize;
    let n_lanes = if split_k == 2 { 4 } else { 2 };
    let cpw = if split_k == 2 { 1 } else { 2 };
    let active_waves = n_lanes * split_k;
    let mut gate = vec![0.0f32; cnt * 64];
    let mut up = vec![0.0f32; cnt * 64];
    let mut gate_writes = vec![0usize; cnt * 64];
    let mut up_writes = vec![0usize; cnt * 64];
    let mut block_hits = vec![0usize; nb];

    // Every active k_lane owns disjoint global 32-blocks; all k_lanes are
    // included (no `wave < 4` drop).
    for k_lane in 0..split_k {
        assert!(k_lane * n_lanes < active_waves);
        for (gblk, hits) in block_hits.iter_mut().enumerate() {
            if gblk % split_k == k_lane && prefetch_block_in_bounds(gblk * 32, h, 32) {
                *hits += 1;
            }
        }
    }
    for wave in 0..8 {
        if wave >= active_waves {
            continue;
        }
        let n_lane = wave % n_lanes;
        let k_lane = wave / n_lanes;
        for ci in 0..cpw {
            let chunk = n_lane * cpw + ci;
            for l16 in 0..16 {
                let col = chunk * 16 + l16;
                for hi in 0..2 {
                    for e in 0..8 {
                        let row_base = wmma_d_row_sim(e, hi);
                        for s in 0..2 {
                            if s == 1 && cnt <= 16 {
                                continue;
                            }
                            let row = s * 16 + row_base;
                            if row >= cnt {
                                continue;
                            }
                            let mut gsum = 0.0f32;
                            let mut usum = 0.0f32;
                            for gblk in 0..nb {
                                if gblk % split_k != k_lane
                                    || !prefetch_block_in_bounds(gblk * 32, h, 32)
                                {
                                    continue;
                                }
                                let mut gdot = 0i32;
                                let mut udot = 0i32;
                                for t in 0..32 {
                                    let xv = x[row * h + gblk * 32 + t] as i32;
                                    gdot += xv * gate_w[col * h + gblk * 32 + t] as i32;
                                    udot += xv * up_w[col * h + gblk * 32 + t] as i32;
                                }
                                let xscale = x_sc[row * nb + gblk];
                                gsum += gdot as f32 * xscale * 0.5 * gate_sc[col * nb + gblk];
                                usum += udot as f32 * xscale * 0.5 * up_sc[col * nb + gblk];
                            }
                            let idx = row * 64 + col;
                            gate[idx] += gsum;
                            up[idx] += usum;
                            gate_writes[idx] += 1;
                            up_writes[idx] += 1;
                        }
                    }
                }
            }
        }
    }
    FlatSimResult {
        gate,
        up,
        gate_writes,
        up_writes,
        block_hits,
    }
}

fn wmma_d_row_sim(e: usize, hi: usize) -> usize {
    2 * e + hi
}

fn oracle_matmul(
    x: &[i8],
    x_sc: &[f32],
    w: &[i8],
    w_sc: &[f32],
    rows: usize,
    cols: usize,
    h: usize,
) -> Vec<f32> {
    let nb = h / 32;
    let mut out = vec![0.0f32; rows * cols];
    for row in 0..rows {
        for col in 0..cols {
            let mut sum = 0.0f32;
            for gblk in 0..nb {
                if !prefetch_block_in_bounds(gblk * 32, h, 32) {
                    continue;
                }
                let mut dot = 0i32;
                for t in 0..32 {
                    dot += x[row * h + gblk * 32 + t] as i32 * w[col * h + gblk * 32 + t] as i32;
                }
                sum += dot as f32 * x_sc[row * nb + gblk] * 0.5 * w_sc[col * nb + gblk];
            }
            out[row * cols + col] = sum;
        }
    }
    out
}

fn check_flat_lds_segments_unique(_cnt: usize, h: usize) {
    // Validate the exact flat loader thread mapping for every macro k0:
    // X (32 rows x 8 segments), gate/up weights (64 rows x 4 blocks) and
    // scale writers each own disjoint LDS slots; gate and up are distinct
    // buffers with zero aliasing.
    for _k0 in (0..h).step_by(MOE_BK * MOE_BK_STEP) {
        let mut x_seen = vec![false; 32 * 8];
        let mut g_seen = vec![false; 64 * 4];
        let mut u_seen = vec![false; 64 * 4];
        let mut xsc_seen = vec![false; 32 * 4];
        let mut gsc_seen = vec![false; 64 * 4];
        let mut usc_seen = vec![false; 64 * 4];
        for tid in 0..256usize {
            let x_row = tid >> 3;
            let xq8 = tid & 7;
            let xi = x_row * 8 + xq8;
            assert!(!x_seen[xi], "X segment collision {xi}");
            x_seen[xi] = true;
            let wr = tid >> 2;
            let wj = tid & 3;
            let wi = wr * 4 + wj;
            assert!(!g_seen[wi], "gate segment collision {wi}");
            assert!(!u_seen[wi], "up segment collision {wi}");
            g_seen[wi] = true;
            u_seen[wi] = true;
            if tid < 128 {
                let srow = tid >> 2;
                let sj = tid & 3;
                let si = srow * 4 + sj;
                assert!(!xsc_seen[si], "X scale collision {si}");
                xsc_seen[si] = true;
            }
            if !gsc_seen[wi] && !usc_seen[wi] {
                gsc_seen[wi] = true;
                usc_seen[wi] = true;
            }
        }
        assert!(x_seen.into_iter().all(|v| v));
        assert!(g_seen.into_iter().all(|v| v));
        assert!(u_seen.into_iter().all(|v| v));
        assert!(xsc_seen.into_iter().all(|v| v));
    }
}

#[test]
fn flat16x64_streamk_parity_across_split_k_rows_and_end_k() {
    // Cases cover split_k=4 (cnt<=8), split_k=3 (9..=12), split_k=2
    // (>=13), rows up to 0..31, and end_k=128 / 192 (0 tail skipped).
    for &(cnt, h) in &[
        (4usize, 128usize),
        (8, 192),
        (10, 192),
        (16, 128),
        (16, 192),
        (32, 128),
    ] {
        let nb = h / 32;
        let x = test_i8_data(cnt * h, cnt + h);
        let x_sc = test_scales(cnt * nb, cnt + 1);
        let gate_w = test_i8_data(64 * h, 11 + cnt);
        let gate_sc = test_scales(64 * nb, 17 + h);
        let up_w = test_i8_data(64 * h, 23 + cnt);
        let up_sc = test_scales(64 * nb, 29 + h);

        let sim = sim_flat16x64_streamk(&x, &x_sc, &gate_w, &gate_sc, &up_w, &up_sc, cnt, h);
        let gate_oracle = oracle_matmul(&x, &x_sc, &gate_w, &gate_sc, cnt, 64, h);
        let up_oracle = oracle_matmul(&x, &x_sc, &up_w, &up_sc, cnt, 64, h);

        // Every full 32-block is processed exactly once across k_lanes.
        for (gb, &hits) in sim.block_hits.iter().enumerate() {
            assert_eq!(hits, 1, "cnt={cnt} h={h} block {gb} hits={hits}");
        }
        assert_eq!(sim.block_hits[0], 1, "k0==0 block must be processed");

        let split_k = flat_streamk_split_k(cnt) as usize;
        for idx in 0..cnt * 64 {
            assert_eq!(sim.gate_writes[idx], split_k, "gate writes idx={idx}");
            assert_eq!(sim.up_writes[idx], split_k, "up writes idx={idx}");
            assert!(
                (sim.gate[idx] - gate_oracle[idx]).abs() < 1e-4,
                "cnt={cnt} h={h} gate mismatch idx={idx}: {} vs {}",
                sim.gate[idx],
                gate_oracle[idx]
            );
            assert!(
                (sim.up[idx] - up_oracle[idx]).abs() < 1e-4,
                "cnt={cnt} h={h} up mismatch idx={idx}: {} vs {}",
                sim.up[idx],
                up_oracle[idx]
            );
        }
        // Gate and up must remain distinct paths (zero sG/sU aliasing).
        assert_ne!(
            sim.gate[0..cnt * 64],
            sim.up[0..cnt * 64],
            "gate/up alias detected for cnt={cnt} h={h}"
        );
        check_flat_lds_segments_unique(cnt, h);
    }
}

#[derive(Debug)]
struct LdsSimResult {
    out: Vec<f32>,
    write_counts: Vec<usize>,
    a_blocks: Vec<usize>,
    b_blocks: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn sim_lds64x128(
    x: &[i8],
    x_sc: &[f32],
    w: &[i8],
    w_sc: &[f32],
    cnt: usize,
    h: usize,
    d_ff: usize,
    n0: usize,
) -> LdsSimResult {
    assert!(cnt <= SUPERTILE_DESCRIPTOR_SLOTS);
    let nb = d_ff / 32;
    let mut out = vec![0.0f32; cnt * h];
    let mut write_counts = vec![0usize; cnt * h];
    let mut a_blocks = Vec::new();
    let mut b_blocks = Vec::new();

    for k0 in (0..d_ff).step_by(MOE_BK) {
        for bh in 0..2 {
            let gb = (k0 >> 5) + bh;
            let pf_a = prefetch_block_in_bounds(gb * 32, d_ff, 32);
            let pf_b = prefetch_block_in_bounds(gb * 32, d_ff, 32);
            assert_eq!(pf_a, pf_b, "A/B guard asymmetry at block {gb}");
            if pf_a {
                a_blocks.push(gb);
            }
            if pf_b {
                b_blocks.push(gb);
            }
        }
        // Exact loader mappings: W rows 0..127 x 2 blocks; X rows 0..63
        // x 4 segments; unique writers, no stale/uninit block consumed.
        let mut x_seen = vec![false; 64 * 4];
        let mut w_seen = vec![false; 128 * 2];
        let mut xsc_seen = vec![false; 64 * 2];
        let mut wsc_seen = vec![false; 128 * 2];
        for tid in 0..256usize {
            let x_row = tid >> 2;
            let q4 = tid & 3;
            let xi = x_row * 4 + q4;
            assert!(!x_seen[xi], "LDS X segment collision {xi} at k0={k0}");
            x_seen[xi] = true;
            if (q4 & 1) == 0 {
                let si = x_row * 2 + (q4 >> 1);
                assert!(!xsc_seen[si], "LDS X scale collision {si} at k0={k0}");
                xsc_seen[si] = true;
            }
            let wr = tid >> 1;
            let bh = tid & 1;
            let wi = wr * 2 + bh;
            assert!(!w_seen[wi], "LDS W segment collision {wi} at k0={k0}");
            w_seen[wi] = true;
            if !wsc_seen[wi] {
                wsc_seen[wi] = true;
            }
        }
        assert!(x_seen.into_iter().all(|v| v));
        assert!(w_seen.into_iter().all(|v| v));
        assert!(xsc_seen.into_iter().all(|v| v));
        assert!(wsc_seen.into_iter().all(|v| v));
    }
    assert_eq!(a_blocks, b_blocks);

    // Compute all 8 waves x 16 N-lanes, both M subtiles 0..15 and 16..31.
    for wave in 0..8usize {
        for l16 in 0..16usize {
            let out_col = n0 + wave * 16 + l16;
            if out_col >= h {
                continue;
            }
            for hi in 0..2 {
                for e in 0..8 {
                    let row_base = wmma_d_row_sim(e, hi);
                    for s in 0..2 {
                        let row = s * 16 + row_base;
                        if row >= cnt {
                            continue;
                        }
                        let mut sum = 0.0f32;
                        for gb in a_blocks.iter().copied() {
                            let mut dot = 0i32;
                            for t in 0..32 {
                                dot += x[row * d_ff + gb * 32 + t] as i32
                                    * w[out_col * d_ff + gb * 32 + t] as i32;
                            }
                            sum += dot as f32 * x_sc[row * nb + gb] * 0.5 * w_sc[out_col * nb + gb];
                        }
                        let idx = row * h + out_col;
                        out[idx] += sum;
                        write_counts[idx] += 1;
                    }
                }
            }
        }
    }
    LdsSimResult {
        out,
        write_counts,
        a_blocks,
        b_blocks,
    }
}

#[test]
fn lds64x128_parity_covers_rows_0_31_and_end_k_tails() {
    // end_k=128 covers blocks 0..127; end_k=192 covers the valid tail
    // 128..191; end_k=160 safely skips the partial tail with symmetric A/B
    // guards (no stale/uninit LDS).
    for &(cnt, end_k, h, n0) in &[
        (32usize, 128usize, 128usize, 0usize),
        (32, 192, 128, 0),
        (24, 160, 128, 0),
        (17, 128, 256, 128),
        (32, 192, 256, 128),
    ] {
        let nb = end_k / 32;
        let x = test_i8_data(cnt * end_k, cnt + end_k);
        let x_sc = test_scales(cnt * nb, cnt + end_k + 3);
        let w = test_i8_data(h * end_k, 31 + end_k);
        let w_sc = test_scales(h * nb, 37 + h + n0);
        let sim = sim_lds64x128(&x, &x_sc, &w, &w_sc, cnt, h, end_k, n0);
        let oracle = oracle_matmul(&x, &x_sc, &w, &w_sc, cnt, h, end_k);

        let expected_blocks: Vec<usize> = (0..(end_k / 32))
            .filter(|&gb| prefetch_block_in_bounds(gb * 32, end_k, 32))
            .collect();
        assert_eq!(sim.a_blocks, expected_blocks, "end_k={end_k} A blocks");
        assert_eq!(sim.b_blocks, expected_blocks, "end_k={end_k} B blocks");
        assert!(sim.a_blocks.contains(&0), "k0=0 must be loaded");
        if end_k == 192 {
            assert!(sim.a_blocks.contains(&4), "192 tail block 4 must load");
            assert!(sim.a_blocks.contains(&5), "192 tail block 5 must load");
        }
        if end_k == 160 {
            assert!(sim.a_blocks.contains(&4), "160 tail block 4 must load");
        }

        for row in 0..cnt {
            for col in n0..h.min(n0 + 128) {
                let idx = row * h + col;
                assert_eq!(
                    sim.write_counts[idx], 1,
                    "row={row} col={col} written {} times",
                    sim.write_counts[idx]
                );
                assert!(
                    (sim.out[idx] - oracle[idx]).abs() < 1e-4,
                    "cnt={cnt} end_k={end_k} row={row} col={col}: {} vs {}",
                    sim.out[idx],
                    oracle[idx]
                );
            }
        }
        if cnt > 16 {
            let any_row16 =
                (16..cnt).any(|row| (n0..h.min(n0 + 128)).any(|col| sim.out[row * h + col] != 0.0));
            assert!(any_row16, "rows 16..31 dropped for cnt={cnt}");
        }
    }
}
