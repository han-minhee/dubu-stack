//! Host-side planner, permutation codec, and roofline accounting for the Qwen4
//! DQ4/DQ3 MoE prefill "expert super-tile" schedule.
//!
//! The current prefill path (`moe_build_tiles16_gpu` + the `tile16` WMMA kernels)
//! packs routed slots into 16-row tiles per expert. At `pp512` (512 tokens x top-8
//! over 256 experts = 4096 slots, mean 16 slots/expert) Poisson variance makes the
//! average expert spill into a second 16-row tile, so `~1.44x` of the expert weight
//! bytes are re-read per layer and every activation tile is re-read by all
//! `d_ff / 64 = 8` (stage 1) or `h / 64 = 32` (stage 2) N-block CTAs.
//!
//! Super-tiles group up to 32 routed slots of one expert in a single metadata unit.
//! The consuming kernels iterate `ceil(cnt / 16)` M16 sub-tiles inside the CTA while
//! loading/dequantizing each weight block once per super-tile, so weight reads drop
//! to `~1.00x` at `pp512`; widening the per-CTA N tile to 128 (4 CTAs for stage 1,
//! 16 for stage 2) cuts activation re-reads 2x. This module is pure host logic: no
//! GPU types, no device calls. Unit tests pin the routing-permutation parity and the
//! roofline arithmetic against the measured `qwen4-35b-a3b` `dubu-20gb` profile.

/// Slots per super-tile (two M16 WMMA row sub-tiles).
pub const SUPER_TILE_SLOTS: usize = 32;
/// Rows per M16 WMMA sub-tile.
pub const SUPER_SUBTILE_ROWS: usize = 16;
/// `u32` words per super-tile metadata record: `[expert_id, cnt, (tok, slot) * 32, pad * 2]`.
pub const SUPER_META_STRIDE: usize = 2 + SUPER_TILE_SLOTS * 2 + 2;
/// Slots per legacy tile16 record.
pub const LEGACY_TILE_SLOTS: usize = 16;
/// `u32` words per legacy tile16 metadata record: `[expert_id, cnt, (tok, slot) * 16]`.
pub const LEGACY_META_STRIDE: usize = 2 + LEGACY_TILE_SLOTS * 2;
/// Same expert ceiling as the existing tile16 builder (`MAX_EXPERTS_GPU`).
pub const MAX_EXPERTS: usize = 512;

/// One expert super-tile: up to [`SUPER_TILE_SLOTS`] routed slots in scatter order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuperTile {
    pub expert: u32,
    /// `(token, slot)` pairs, `1..=SUPER_TILE_SLOTS` entries.
    pub rows: Vec<(u32, u32)>,
}

/// Collection of super-tiles ordered by tile index (ascending expert id).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SuperTilePlan {
    pub tiles: Vec<SuperTile>,
}

/// Legacy tile16 statistics used by the current CubeCL WMMA path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LegacyTile16Stats {
    pub tiles: usize,
    pub padded_rows: usize,
    pub subtiles: usize,
}

impl SuperTilePlan {
    /// CPU reference builder: slots are visited in `top_idx` order (`g = tok * k + slot`),
    /// expert ids ascending, each expert chunked into up to 32-slot super-tiles.
    pub fn from_top_idx(top_idx: &[u32], k_used: usize, n_experts: usize) -> Self {
        assert!(k_used > 0, "k_used must be > 0");
        assert!(n_experts <= MAX_EXPERTS, "n_experts exceeds {MAX_EXPERTS}");
        let n_slots = top_idx.len();
        assert!(n_slots.is_multiple_of(k_used));
        let mut per_expert: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_experts];
        for (g, &e) in top_idx.iter().enumerate() {
            let e = e as usize;
            assert!(e < n_experts, "expert id {e} out of range {n_experts}");
            per_expert[e].push(((g / k_used) as u32, (g % k_used) as u32));
        }
        let mut tiles = Vec::new();
        for (e, rows) in per_expert.into_iter().enumerate() {
            for chunk in rows.chunks(SUPER_TILE_SLOTS) {
                tiles.push(SuperTile {
                    expert: e as u32,
                    rows: chunk.to_vec(),
                });
            }
        }
        Self { tiles }
    }

    /// Emulates the GPU parallel builder: histogram -> prefix scan -> global atomic
    /// scatter. `arrival_order` permutes slot indices `0..n_slots` to model arbitrary
    /// atomic interleavings; grouping and tile counts must be invariant.
    pub fn from_parallel_scatter(
        top_idx: &[u32],
        k_used: usize,
        n_experts: usize,
        arrival_order: &[usize],
    ) -> Self {
        assert!(k_used > 0);
        assert!(n_experts <= MAX_EXPERTS);
        let n_slots = top_idx.len();
        assert_eq!(arrival_order.len(), n_slots);
        let mut seen = vec![false; n_slots];
        for &g in arrival_order {
            assert!(g < n_slots, "arrival slot {g} out of range");
            assert!(!seen[g], "duplicate arrival slot {g}");
            seen[g] = true;
        }
        assert!(seen.into_iter().all(|v| v));

        // Pass 1: histogram (block-shared + global atomic add, order independent).
        let mut counts = vec![0u32; n_experts];
        for &e in top_idx {
            let e = e as usize;
            assert!(e < n_experts);
            counts[e] += 1;
        }
        // Pass 2: exclusive prefix sum of per-expert super-tile counts + tile headers.
        let mut tile_offsets = vec![0u32; n_experts];
        let mut total_tiles = 0u32;
        for e in 0..n_experts {
            tile_offsets[e] = total_tiles;
            total_tiles += counts[e].div_ceil(SUPER_TILE_SLOTS as u32);
        }
        let mut tile_expert = vec![0u32; total_tiles as usize];
        let mut tile_cnt = vec![0u32; total_tiles as usize];
        let mut cursor = vec![0u32; n_experts];
        for e in 0..n_experts {
            let c = counts[e];
            let n_tiles = c.div_ceil(SUPER_TILE_SLOTS as u32);
            for j in 0..n_tiles {
                let idx = (tile_offsets[e] + j) as usize;
                tile_expert[idx] = e as u32;
                tile_cnt[idx] = (c - j * SUPER_TILE_SLOTS as u32).min(SUPER_TILE_SLOTS as u32);
            }
        }
        // Pass 3: scatter with atomic cursor increments in arbitrary arrival order.
        let mut placed: Vec<Vec<(u32, u32)>> = vec![Vec::new(); total_tiles as usize];
        for &g in arrival_order {
            let e = top_idx[g] as usize;
            let pos = cursor[e] as usize;
            cursor[e] += 1;
            assert!(pos < counts[e] as usize);
            let tile = tile_offsets[e] as usize + pos / SUPER_TILE_SLOTS;
            placed[tile].push(((g / k_used) as u32, (g % k_used) as u32));
        }
        let mut tiles = Vec::with_capacity(total_tiles as usize);
        for (idx, rows) in placed.into_iter().enumerate() {
            assert_eq!(
                rows.len(),
                tile_cnt[idx] as usize,
                "super-tile {idx} row count disagrees with header"
            );
            tiles.push(SuperTile {
                expert: tile_expert[idx],
                rows,
            });
        }
        Self { tiles }
    }

    pub fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    /// Total M16 sub-tiles executed by the kernels (`sum ceil(cnt / 16)`).
    pub fn subtile_count(&self) -> usize {
        self.tiles
            .iter()
            .map(|t| subtile_rows_for(t.rows.len()))
            .sum()
    }

    pub fn padded_rows(&self) -> usize {
        self.subtile_count() * SUPER_SUBTILE_ROWS
    }

    /// Each super-tile reads its expert's weight block exactly once.
    pub fn expert_weight_reads(&self) -> usize {
        self.tile_count()
    }

    /// Encodes metadata in the kernel layout: `SUPER_META_STRIDE` `u32` words per tile,
    /// `[expert, cnt, tok0, slot0, ..., tok31, slot31, 0, 0]`.
    pub fn encode_meta(&self) -> Vec<u32> {
        let mut out = vec![0u32; self.tiles.len() * SUPER_META_STRIDE];
        for (i, tile) in self.tiles.iter().enumerate() {
            let base = i * SUPER_META_STRIDE;
            assert!(!tile.rows.is_empty() && tile.rows.len() <= SUPER_TILE_SLOTS);
            out[base] = tile.expert;
            out[base + 1] = tile.rows.len() as u32;
            for (r, &(tok, slot)) in tile.rows.iter().enumerate() {
                out[base + 2 + r * 2] = tok;
                out[base + 3 + r * 2] = slot;
            }
        }
        out
    }

    /// Upper bound on super-tile count for any routing distribution: every active
    /// expert contributes at least one tile and every extra tile needs 32 slots.
    pub fn max_tiles(n_slots: usize, n_experts: usize) -> usize {
        (n_experts.min(n_slots) + n_slots / SUPER_TILE_SLOTS)
            .min(n_slots)
            .max(1)
    }
}

/// Number of M16 sub-tiles a super-tile with `cnt` rows executes (`1` or `2`).
pub const fn subtile_rows_for(cnt: usize) -> usize {
    if cnt == 0 {
        0
    } else if cnt <= SUPER_SUBTILE_ROWS {
        1
    } else {
        2
    }
}

/// `u32` offset of the `(token, slot)` pair for row `row` inside a super-tile record.
pub const fn super_meta_row_offset(row: usize) -> usize {
    2 + row * 2
}

/// Legacy tile16 grouping statistics (the current CubeCL WMMA path).
pub fn legacy_tile16_stats(top_idx: &[u32], n_experts: usize) -> LegacyTile16Stats {
    let mut counts = vec![0usize; n_experts];
    for &e in top_idx {
        counts[e as usize] += 1;
    }
    let tiles: usize = counts.iter().map(|&c| c.div_ceil(LEGACY_TILE_SLOTS)).sum();
    LegacyTile16Stats {
        tiles,
        padded_rows: tiles * LEGACY_TILE_SLOTS,
        subtiles: tiles,
    }
}

/// Upper bound used by the current kernel's `max_tiles` allocation.
pub fn legacy_max_tiles(n_slots: usize, n_experts: usize) -> usize {
    (n_slots / LEGACY_TILE_SLOTS + n_experts)
        .min(n_slots)
        .max(1)
}

/// WMMA stage grid: one CTA per `(N block of 128, super-tile)`. `blockIdx.x` varies
/// fastest so the 4 (stage 1) / 16 (stage 2) CTAs of one super-tile are co-scheduled
/// and share its activation rows through L2.
pub fn wmma_n128_grid(n_total: usize, max_tiles: usize) -> (u32, u32) {
    (n_total.div_ceil(128).max(1) as u32, max_tiles as u32)
}

/// Qwen4-35B-A3B (`dubu-20gb`) prefill dimensions.
#[derive(Debug, Clone, Copy)]
pub struct Qwen4PrefillShape {
    pub batch: usize,
    pub k_used: usize,
    pub n_experts: usize,
    pub h: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    pub dq4_down_layers: usize,
    pub dq3_down_layers: usize,
}

impl Qwen4PrefillShape {
    /// Exact geometry of the published `qwen4-35b-a3b-20gb.dubu` artifact:
    /// 40 layers, h=2048, d_ff=512, 256 experts, top-8; gate/up DQ4 on all 40
    /// layers; down DQ4 on 34 layers and DQ3 on 6 layers.
    pub const fn qwen4_20gb(batch: usize) -> Self {
        Self {
            batch,
            k_used: 8,
            n_experts: 256,
            h: 2048,
            d_ff: 512,
            n_layers: 40,
            dq4_down_layers: 34,
            dq3_down_layers: 6,
        }
    }

    pub const fn n_slots(&self) -> usize {
        self.batch * self.k_used
    }
}

/// Sustained HBM read ceiling on Strix Halo `gfx1151` (`dubu bench hardware`).
pub const STREAM_READ_GBS: f64 = 238.1;
/// Measured `qwen4-35b-a3b` `dubu-20gb` `pp512` MoE-experts profile time (ms).
pub const MEASURED_MOE_EXPERTS_MS: f64 = 243.61;

/// Per-layer DRAM traffic model for the routed-expert stages.
#[derive(Debug, Clone, Copy)]
pub struct TrafficModel {
    /// `false` charges every N-block CTA for a full activation re-read; `true`
    /// assumes the co-scheduled CTAs of one super-tile hit in L2 so each activation
    /// slot is read from DRAM once.
    pub stage1_act_l2_hit: bool,
    pub stage2_act_l2_hit: bool,
}

impl TrafficModel {
    /// Pessimistic upper bound: no L2 reuse across N-block CTAs.
    pub const NO_L2: Self = Self {
        stage1_act_l2_hit: false,
        stage2_act_l2_hit: false,
    };
    /// Expected behaviour when the 4/16 CTAs of one super-tile are co-scheduled and
    /// their 128 KB / 32 KB activation slices survive in the 32 MiB L2/MALL.
    pub const L2_ADJACENT: Self = Self {
        stage1_act_l2_hit: true,
        stage2_act_l2_hit: true,
    };
}

/// Bytes and bandwidth time for one routed-expert layer (gate/up + down + reduce).
#[derive(Debug, Clone, Copy, Default)]
pub struct LayerTraffic {
    pub weight_bytes: f64,
    pub act_bytes: f64,
    pub total_bytes: f64,
    /// Time at 100% of [`STREAM_READ_GBS`].
    pub ms_at_stream: f64,
}

/// DQ4/DQ3 row-quad weight bytes: `cols * rows * bpw / 8`.
pub fn rq_weight_bytes(rows: usize, cols: usize, bpw: f64) -> f64 {
    (rows as f64) * (cols as f64) * bpw / 8.0
}

fn layer_traffic(
    shape: &Qwen4PrefillShape,
    tiles: usize,
    down_bpw: f64,
    stage1_n_ctas: usize,
    stage2_n_ctas: usize,
    model: TrafficModel,
) -> LayerTraffic {
    let h = shape.h as f64;
    let dff = shape.d_ff as f64;
    let batch = shape.batch as f64;
    let n_slots = shape.n_slots() as f64;

    let gu_expert = 2.0 * rq_weight_bytes(shape.d_ff, shape.h, 4.25);
    let down_expert = rq_weight_bytes(shape.h, shape.d_ff, down_bpw);
    let weight_bytes = (tiles as f64) * (gu_expert + down_expert);

    // x FWHT: read q4_cur, write x_rot (both f32).
    let fwht = 2.0 * batch * h * 4.0;
    // Stage 1 x reads: each of the stage1_n_ctas N-blocks reads every routed row.
    let stage1_x = if model.stage1_act_l2_hit {
        batch * h * 4.0
    } else {
        (stage1_n_ctas as f64) * n_slots * h * 4.0
    };
    // Stage 1 fused SwiGLU+FWHT activation write (slot-major f32).
    let act_write = n_slots * dff * 4.0;
    // Stage 2 activation reads.
    let stage2_act = if model.stage2_act_l2_hit {
        n_slots * dff * 4.0
    } else {
        (stage2_n_ctas as f64) * n_slots * dff * 4.0
    };
    // Stage 2 slot-major partial output write + slot reduce (read slots + shared + write out).
    let slot_write = n_slots * h * 4.0;
    let reduce = n_slots * h * 4.0 + batch * h * 4.0 + batch * h * 4.0;

    let act_bytes = fwht + stage1_x + act_write + stage2_act + slot_write + reduce;
    let total_bytes = weight_bytes + act_bytes;
    LayerTraffic {
        weight_bytes,
        act_bytes,
        total_bytes,
        ms_at_stream: total_bytes / (STREAM_READ_GBS * 1e6),
    }
}

/// Traffic of the current `tile16` path (stage 1: N=64 grid.x=8; stage 2: grid.x=32).
pub fn current_layer_traffic(
    shape: &Qwen4PrefillShape,
    tiles16: usize,
    down_bpw: f64,
    model: TrafficModel,
) -> LayerTraffic {
    layer_traffic(shape, tiles16, down_bpw, 8, 32, model)
}

/// Traffic of the super-tile path (stage 1: N=128 grid.x=4; stage 2: N=128 grid.x=16).
pub fn supertile_layer_traffic(
    shape: &Qwen4PrefillShape,
    supertiles: usize,
    down_bpw: f64,
    model: TrafficModel,
) -> LayerTraffic {
    layer_traffic(shape, supertiles, down_bpw, 4, 16, model)
}

/// Aggregated traffic over all 40 routed-expert layers of `qwen4-35b-a3b-20gb`.
#[derive(Debug, Clone, Copy, Default)]
pub struct TotalTraffic {
    pub weight_gb: f64,
    pub act_gb: f64,
    pub total_gb: f64,
    pub ms_at_stream: f64,
    pub weight_padding: f64,
}

fn total_over_layers(
    shape: &Qwen4PrefillShape,
    per_layer: impl Fn(&Qwen4PrefillShape, f64) -> LayerTraffic,
    nominal_weight_bytes: f64,
) -> TotalTraffic {
    let mut total = LayerTraffic::default();
    for _ in 0..shape.dq4_down_layers {
        let t = per_layer(shape, 4.25);
        total.weight_bytes += t.weight_bytes;
        total.act_bytes += t.act_bytes;
        total.total_bytes += t.total_bytes;
        total.ms_at_stream += t.ms_at_stream;
    }
    for _ in 0..shape.dq3_down_layers {
        let t = per_layer(shape, 3.25);
        total.weight_bytes += t.weight_bytes;
        total.act_bytes += t.act_bytes;
        total.total_bytes += t.total_bytes;
        total.ms_at_stream += t.ms_at_stream;
    }
    TotalTraffic {
        weight_gb: total.weight_bytes / 1e9,
        act_gb: total.act_bytes / 1e9,
        total_gb: total.total_bytes / 1e9,
        ms_at_stream: total.ms_at_stream,
        weight_padding: total.weight_bytes / nominal_weight_bytes,
    }
}

/// Exact weight bytes of all 40 routed-expert layers at 1.0x reads.
pub fn qwen4_20gb_nominal_weight_bytes(shape: &Qwen4PrefillShape) -> f64 {
    let ne = shape.n_experts as f64;
    let gu = 2.0 * rq_weight_bytes(shape.d_ff, shape.h, 4.25) * ne;
    let down4 = rq_weight_bytes(shape.h, shape.d_ff, 4.25) * ne;
    let down3 = rq_weight_bytes(shape.h, shape.d_ff, 3.25) * ne;
    shape.dq4_down_layers as f64 * (gu + down4) + shape.dq3_down_layers as f64 * (gu + down3)
}

/// Current-path totals given routing-derived tile16 count (same tile count all layers).
pub fn current_total(
    shape: &Qwen4PrefillShape,
    tiles16: usize,
    model: TrafficModel,
) -> TotalTraffic {
    let nominal = qwen4_20gb_nominal_weight_bytes(shape);
    total_over_layers(
        shape,
        |s, bpw| current_layer_traffic(s, tiles16, bpw, model),
        nominal,
    )
}

/// Super-tile-path totals given routing-derived super-tile count (same all layers).
pub fn supertile_total(
    shape: &Qwen4PrefillShape,
    supertiles: usize,
    model: TrafficModel,
) -> TotalTraffic {
    let nominal = qwen4_20gb_nominal_weight_bytes(shape);
    total_over_layers(
        shape,
        |s, bpw| supertile_layer_traffic(s, supertiles, bpw, model),
        nominal,
    )
}

/// Deterministic xorshift64* stream for host routing-distribution tests.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

/// Synthetic token routing with distinct experts per token: draws from an
/// exponential rank-weight distribution (`weight ~ 1 / (rank + skew)`), which is
/// monotone in skew and converges to uniform as `skew -> inf`.
pub fn synthetic_top_idx(
    batch: usize,
    k_used: usize,
    n_experts: usize,
    seed: u64,
    skew: f64,
) -> Vec<u32> {
    assert!(k_used <= n_experts);
    let mut rng = XorShift64::new(seed);
    // Cumulative inverse-CDF over expert probabilities p_r ~ (r + skew)^-1.
    let mut weights = Vec::with_capacity(n_experts);
    let mut total = 0.0f64;
    for r in 0..n_experts {
        let w = 1.0 / (r as f64 + skew);
        weights.push(w);
        total += w;
    }
    let mut cdf = Vec::with_capacity(n_experts);
    let mut acc = 0.0f64;
    for w in weights {
        acc += w / total;
        cdf.push(acc);
    }
    let mut out = Vec::with_capacity(batch * k_used);
    let mut picked: Vec<u32> = Vec::with_capacity(k_used);
    for _ in 0..batch {
        picked.clear();
        while picked.len() < k_used {
            let u = (rng.next_u64() as f64) / (u64::MAX as f64 + 1.0);
            let mut lo = 0usize;
            let mut hi = n_experts - 1;
            while lo < hi {
                let mid = (lo + hi) / 2;
                if cdf[mid] < u {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let e = lo as u32;
            if !picked.contains(&e) {
                picked.push(e);
            }
        }
        out.extend_from_slice(&picked);
    }
    out
}

/// Deterministic permutation of `0..n` for the parallel-builder scatter-order test.
pub fn shuffled_order(n: usize, seed: u64) -> Vec<usize> {
    let mut rng = XorShift64::new(seed);
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = (rng.next_u32() as usize) % (i + 1);
        order.swap(i, j);
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_slots(plan: &SuperTilePlan) -> Vec<(u32, u32, u32)> {
        let mut all: Vec<(u32, u32, u32)> = Vec::new();
        for (idx, tile) in plan.tiles.iter().enumerate() {
            assert!(!tile.rows.is_empty() && tile.rows.len() <= SUPER_TILE_SLOTS);
            for &(tok, slot) in &tile.rows {
                all.push((tile.expert, tok, slot));
            }
            // Tiles must be ordered by ascending expert id.
            if idx > 0 {
                assert!(plan.tiles[idx - 1].expert <= tile.expert);
            }
        }
        all
    }

    fn assert_plan_parity(plan: &SuperTilePlan, top_idx: &[u32], k_used: usize, n_experts: usize) {
        let mut got = collect_slots(plan);
        let n_slots = top_idx.len();
        assert_eq!(got.len(), n_slots, "slot count mismatch");
        // Every (token, slot) appears exactly once and carries its routed expert.
        let mut expected: Vec<(u32, u32, u32)> = (0..n_slots)
            .map(|g| (top_idx[g], (g / k_used) as u32, (g % k_used) as u32))
            .collect();
        got.sort_unstable();
        expected.sort_unstable();
        assert_eq!(got, expected, "permutation parity failed");

        // Per-expert tile count must equal ceil(cnt / 32).
        let mut counts = vec![0usize; n_experts];
        for &e in top_idx {
            counts[e as usize] += 1;
        }
        for (e, &count) in counts.iter().enumerate() {
            let tiles = plan.tiles.iter().filter(|t| t.expert == e as u32).count();
            assert_eq!(tiles, count.div_ceil(SUPER_TILE_SLOTS));
            if count > 0 {
                // Every tile except the last of an expert must be full (32).
                let mut seen = 0usize;
                for t in plan.tiles.iter().filter(|t| t.expert == e as u32) {
                    seen += t.rows.len();
                    if seen < count {
                        assert_eq!(t.rows.len(), SUPER_TILE_SLOTS);
                    }
                }
                assert_eq!(seen, count);
            }
        }
        // Metadata encoding round-trips.
        let meta = plan.encode_meta();
        assert_eq!(meta.len(), plan.tile_count() * SUPER_META_STRIDE);
        for (i, tile) in plan.tiles.iter().enumerate() {
            let base = i * SUPER_META_STRIDE;
            assert_eq!(meta[base], tile.expert);
            assert_eq!(meta[base + 1] as usize, tile.rows.len());
            for (r, &(tok, slot)) in tile.rows.iter().enumerate() {
                let off = super_meta_row_offset(r);
                assert_eq!(meta[base + off], tok);
                assert_eq!(meta[base + off + 1], slot);
            }
            // Padding words stay zero.
            assert_eq!(meta[base + 66], 0);
            assert_eq!(meta[base + 67], 0);
        }
    }

    #[test]
    fn qwen4_pp512_compaction_kills_tile16_padding() {
        let shape = Qwen4PrefillShape::qwen4_20gb(512);
        // Near-uniform routing (Poisson(16) slots/expert): the cleanest case for
        // the super-tile bound. (Real router weights add hot-expert skew; see the
        // skewed case below.)
        let top_idx = synthetic_top_idx(shape.batch, shape.k_used, shape.n_experts, 0x512, 1.0e9);
        assert_eq!(top_idx.len(), 4096);
        let plan = SuperTilePlan::from_top_idx(&top_idx, shape.k_used, shape.n_experts);
        assert_plan_parity(&plan, &top_idx, shape.k_used, shape.n_experts);
        let legacy = legacy_tile16_stats(&top_idx, shape.n_experts);

        // Compute padding is identical (same M16 sub-tile count)...
        assert_eq!(plan.subtile_count(), legacy.subtiles);
        assert_eq!(plan.padded_rows(), legacy.padded_rows);
        // ...but weight reads collapse from ~1.44x to ~1.00x.
        let st = plan.tile_count() as f64 / shape.n_experts as f64;
        let t16 = legacy.tiles as f64 / shape.n_experts as f64;
        assert!(st < 1.02, "super-tile weight factor {st} too high");
        assert!(
            (1.35..1.55).contains(&t16),
            "legacy tile16 weight factor {t16} outside expected Poisson(16) band"
        );
        assert!(legacy.tiles <= legacy_max_tiles(shape.n_slots(), shape.n_experts));
        assert!(plan.tile_count() <= SuperTilePlan::max_tiles(shape.n_slots(), shape.n_experts));

        // Skewed routing (hot experts get a large share of slots, like a real
        // router): super-tiles still cut weight reads, though hot experts split.
        let skew_idx = synthetic_top_idx(shape.batch, shape.k_used, shape.n_experts, 0x777, 0.6);
        let skew_plan = SuperTilePlan::from_top_idx(&skew_idx, shape.k_used, shape.n_experts);
        assert_plan_parity(&skew_plan, &skew_idx, shape.k_used, shape.n_experts);
        let skew_legacy = legacy_tile16_stats(&skew_idx, shape.n_experts);
        assert_eq!(skew_plan.subtile_count(), skew_legacy.subtiles);
        let skew_st = skew_plan.tile_count() as f64 / shape.n_experts as f64;
        let skew_t16 = skew_legacy.tiles as f64 / shape.n_experts as f64;
        assert!(
            skew_st < skew_t16 * 0.9,
            "skewed supertile {skew_st} vs tile16 {skew_t16}"
        );
        assert!(skew_t16 > 1.5);

        eprintln!(
            "pp512 uniform: legacy tiles16={} (x{:.3}) subtiles={} | supertiles={} (x{:.3}) subtiles={}",
            legacy.tiles,
            t16,
            legacy.subtiles,
            plan.tile_count(),
            st,
            plan.subtile_count()
        );
        eprintln!(
            "pp512 skewed : legacy tiles16={} (x{:.3}) subtiles={} | supertiles={} (x{:.3}) subtiles={}",
            skew_legacy.tiles,
            skew_t16,
            skew_legacy.subtiles,
            skew_plan.tile_count(),
            skew_st,
            skew_plan.subtile_count()
        );
    }

    #[test]
    fn supertile_subtile_parity_across_batches_and_skews() {
        for &batch in &[8usize, 16, 32, 64, 128, 256, 512, 1024] {
            let shape = Qwen4PrefillShape::qwen4_20gb(batch);
            for &(seed, skew) in &[(0x101u64, 64.0f64), (0x202, 2.0), (0x303, 0.5)] {
                let top_idx = synthetic_top_idx(batch, shape.k_used, shape.n_experts, seed, skew);
                let plan = SuperTilePlan::from_top_idx(&top_idx, shape.k_used, shape.n_experts);
                assert_plan_parity(&plan, &top_idx, shape.k_used, shape.n_experts);
                let legacy = legacy_tile16_stats(&top_idx, shape.n_experts);
                // Compute work (M16 sub-tiles) must be unchanged vs tile16; because 32
                // is a multiple of 16, splitting an expert into 32-slot super-tiles
                // preserves sum(ceil(cnt/16)).
                assert_eq!(
                    plan.subtile_count(),
                    legacy.subtiles,
                    "sub-tile parity broken at batch={batch} skew={skew}"
                );
                assert!(plan.tile_count() <= legacy.tiles);
                assert!(
                    plan.tile_count() <= SuperTilePlan::max_tiles(shape.n_slots(), shape.n_experts)
                );
                for tile in &plan.tiles {
                    assert!(subtile_rows_for(tile.rows.len()) <= 2);
                }
            }
        }
    }

    #[test]
    fn worst_case_single_expert_split() {
        let top_idx = vec![7u32; 4096];
        let plan = SuperTilePlan::from_top_idx(&top_idx, 8, 256);
        assert_plan_parity(&plan, &top_idx, 8, 256);
        // 4096 slots -> 128 full 32-slot super-tiles, 256 M16 sub-tiles.
        assert_eq!(plan.tile_count(), 128);
        assert_eq!(plan.subtile_count(), 256);
        assert_eq!(plan.padded_rows(), 4096);
        assert_eq!(legacy_tile16_stats(&top_idx, 256).tiles, 256);
        assert_eq!(plan.tile_count(), SuperTilePlan::max_tiles(4096, 256) - 256);
    }

    #[test]
    fn parallel_builder_is_invariant_to_atomic_arrival_order() {
        let k_used = 8usize;
        let n_experts = 256usize;
        let top_idx = synthetic_top_idx(512, k_used, n_experts, 0xABC, 2.0);
        let serial = SuperTilePlan::from_top_idx(&top_idx, k_used, n_experts);
        let n = top_idx.len();
        let orders: Vec<Vec<usize>> = vec![
            (0..n).collect(),
            (0..n).rev().collect(),
            (0..n)
                .filter(|i| i % 2 == 0)
                .chain((0..n).filter(|i| i % 2 == 1))
                .collect(),
            shuffled_order(n, 0xDEAD_BEEF),
            shuffled_order(n, 0xCAFE_F00D),
        ];
        let baseline_meta = serial.encode_meta();
        for (k, order) in orders.iter().enumerate() {
            let plan = SuperTilePlan::from_parallel_scatter(&top_idx, k_used, n_experts, order);
            assert_plan_parity(&plan, &top_idx, k_used, n_experts);
            // Grouping, tile count, header words, and sub-tile count are order invariant.
            assert_eq!(plan.tile_count(), serial.tile_count(), "order {k}");
            assert_eq!(plan.subtile_count(), serial.subtile_count(), "order {k}");
            assert_eq!(plan.padded_rows(), serial.padded_rows(), "order {k}");
            let meta = plan.encode_meta();
            assert_eq!(meta.len(), baseline_meta.len());
            for t in 0..plan.tile_count() {
                let b = t * SUPER_META_STRIDE;
                assert_eq!(meta[b], baseline_meta[b], "tile {t} expert (order {k})");
                assert_eq!(
                    meta[b + 1],
                    baseline_meta[b + 1],
                    "tile {t} cnt (order {k})"
                );
                // Expert id and row count per tile are invariant; for experts with
                // more than one super-tile the atomic arrival order decides which
                // slots land in which tile (numerically equivalent: every row writes
                // its own slot-indexed output). The per-expert union below pins the
                // slot set exactly.
            }
            // Per-expert union of slots is invariant under arrival order.
            for e in 0..n_experts as u32 {
                let mut union_plan: Vec<(u32, u32)> = plan
                    .tiles
                    .iter()
                    .filter(|t| t.expert == e)
                    .flat_map(|t| t.rows.iter().copied())
                    .collect();
                let mut union_serial: Vec<(u32, u32)> = serial
                    .tiles
                    .iter()
                    .filter(|t| t.expert == e)
                    .flat_map(|t| t.rows.iter().copied())
                    .collect();
                union_plan.sort_unstable();
                union_serial.sort_unstable();
                assert_eq!(
                    union_plan, union_serial,
                    "expert {e} slot union (order {k})"
                );
            }
        }
    }

    #[test]
    fn grid_and_lds_schedule_invariants() {
        let (gx1, gy1) = wmma_n128_grid(512, 384);
        assert_eq!((gx1, gy1), (4, 384));
        let (gx2, gy2) = wmma_n128_grid(2048, 384);
        assert_eq!((gx2, gy2), (16, 384));
        assert_eq!(SuperTilePlan::max_tiles(4096, 256), 384);
        assert_eq!(legacy_max_tiles(4096, 256), 512);
        assert_eq!(subtile_rows_for(1), 1);
        assert_eq!(subtile_rows_for(16), 1);
        assert_eq!(subtile_rows_for(17), 2);
        assert_eq!(subtile_rows_for(32), 2);
        assert_eq!(super_meta_row_offset(0), 2);
        assert_eq!(super_meta_row_offset(31), 64);
        // Super-tile WMMA N=128/BK=64 LDS budget with LDK = BK + 8 f16:
        // sA = 32 * 72 * 2 B, sB = 128 * 72 * 2 B -> <= 32 KiB so 2 WGs/CU fit.
        let lds = 32 * 72 * 2 + 128 * 72 * 2;
        assert_eq!(lds, 23_040);
        assert!(lds <= 32_768);
        // Epilogue aliases sB: 32 rows * 144 f32 * 4 B == sB bytes.
        assert_eq!(32 * 144 * 4, 128 * 72 * 2);
    }

    #[test]
    fn roofline_matches_measured_profile_and_bounds_supertile() {
        let shape = Qwen4PrefillShape::qwen4_20gb(512);
        let top_idx = synthetic_top_idx(shape.batch, shape.k_used, shape.n_experts, 0x512, 1.0e9);
        let legacy = legacy_tile16_stats(&top_idx, shape.n_experts);
        let plan = SuperTilePlan::from_top_idx(&top_idx, shape.k_used, shape.n_experts);

        let nominal_gb = qwen4_20gb_nominal_weight_bytes(&shape) / 1e9;
        assert!(
            (nominal_gb - 16.911).abs() < 0.01,
            "nominal weights {nominal_gb}"
        );

        let cur = current_total(&shape, legacy.tiles, TrafficModel::NO_L2);
        let cur_l2 = current_total(&shape, legacy.tiles, TrafficModel::L2_ADJACENT);
        let st_nol2 = supertile_total(&shape, plan.tile_count(), TrafficModel::NO_L2);
        let st_l2 = supertile_total(&shape, plan.tile_count(), TrafficModel::L2_ADJACENT);

        // Weight traffic milestones.
        assert!(
            (cur.weight_gb - 24.57).abs() < 0.2,
            "cur weights {}",
            cur.weight_gb
        );
        assert!(
            (st_nol2.weight_gb - 16.92).abs() < 0.02,
            "st weights {}",
            st_nol2.weight_gb
        );
        assert!((cur.weight_gb - st_nol2.weight_gb) > 7.0);

        // The no-L2 prefill traffic model must land in the measured profile's
        // neighbourhood once a realistic 85-90% of STREAM is applied.
        let cur_ms_at_85pct = cur.ms_at_stream / 0.85;
        assert!(
            (195.0..225.0).contains(&cur.ms_at_stream),
            "baseline traffic floor {} ms vs measured {} ms",
            cur.ms_at_stream,
            MEASURED_MOE_EXPERTS_MS
        );
        // The no-L2 traffic model divided by the measured 243.61 ms implies the
        // current tile16 kernels sustain ~85% of the 238.1 GB/s STREAM ceiling.
        assert!(
            (cur_ms_at_85pct - MEASURED_MOE_EXPERTS_MS).abs() < 15.0,
            "85% STREAM baseline {cur_ms_at_85pct:.1} ms vs measured {MEASURED_MOE_EXPERTS_MS:.2} ms"
        );

        // Both super-tile models must beat the measured baseline substantially.
        assert!(
            st_nol2.ms_at_stream < 145.0,
            "supertile no-L2 {}",
            st_nol2.ms_at_stream
        );
        assert!(
            st_l2.ms_at_stream < 100.0,
            "supertile L2 {}",
            st_l2.ms_at_stream
        );
        assert!(st_nol2.ms_at_stream < 0.68 * cur.ms_at_stream);
        assert!(st_l2.ms_at_stream < 0.46 * cur.ms_at_stream);
        // Weight floor at 100% STREAM is 71 ms.
        assert!((nominal_gb / 238.1 * 1000.0 - 71.0).abs() < 1.0);

        eprintln!(
            "qwen4-35b-a3b dubu-20gb pp512 routed-expert traffic (40 layers, tiles16={}, supertiles={})",
            legacy.tiles,
            plan.tile_count()
        );
        for (name, t) in [
            ("current (tile16, N64, no-L2)", cur),
            ("current (tile16, N64, L2-adj)", cur_l2),
            ("supertile (N128, no-L2)    ", st_nol2),
            ("supertile (N128, L2-adj)   ", st_l2),
        ] {
            eprintln!(
                "  {name}: weights {:6.2} GB (x{:.3}) | act {:6.2} GB | total {:6.2} GB | {:6.1} ms @238.1GB/s",
                t.weight_gb, t.weight_padding, t.act_gb, t.total_gb, t.ms_at_stream
            );
        }
    }
}
