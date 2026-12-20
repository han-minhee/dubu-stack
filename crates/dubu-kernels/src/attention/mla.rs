#[allow(unused_imports)]
use super::decode::*;
#[allow(unused_imports)]
use super::prefill::*;
#[allow(unused_imports)]
use super::sparse_csa2_relpos::*;

use crate::backend::{GpuBuffer, UmaDevice};

#[allow(unused_imports)]
use super::*;

// ============================================================================
// HY4-Flash Zero-Duplicate-Load Absorbed MLA Attention (`K_dim=576, V_dim=512`)
// ============================================================================

/// 4-head GQA Split-KV FlashMLA absorbed-KV kernel (`k_dim = 576`, `v_dim = 512`, Wave32, `n_kv_heads = 1`).
/// Loads each key row `[512 latent | 64 rope]` ONCE per 4 query heads and reuses the `512`-dim
/// prefix directly from registers as `V` (`0` duplicate reads).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn mla_flash_attention_576_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    split_buf: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let k_dim = 576usize;
    let v_dim = 512usize;
    let pos_q = (pos_start as usize) + b;
    let win = window_size as usize;
    let start_t = if win > 0usize && pos_q >= win {
        pos_q + 1usize - win
    } else {
        0usize
    };
    let vis_len = pos_q + 1usize - start_t;
    let chunk = vis_len.div_ceil(n_splits);
    let t_start = start_t + split_id * chunk;
    let t_end_raw = t_start + chunk;
    let t_end = select(t_end_raw < pos_q + 1usize, t_end_raw, pos_q + 1usize);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;
    let has_pe = lane < 16usize;
    let d_pe = v_dim + select(has_pe, lane, 0usize) * 4usize;

    let qb0 = (b * nh + h0) * k_dim;
    let qb1 = (b * nh + h1) * k_dim;
    let qb2 = (b * nh + h2) * k_dim;
    let qb3 = (b * nh + h3) * k_dim;

    let q0_0 = load_sh_vec4(q, qb0 + d0);
    let q0_1 = load_sh_vec4(q, qb0 + d1);
    let q0_2 = load_sh_vec4(q, qb0 + d2);
    let q0_3 = load_sh_vec4(q, qb0 + d3);
    let q1_0 = load_sh_vec4(q, qb1 + d0);
    let q1_1 = load_sh_vec4(q, qb1 + d1);
    let q1_2 = load_sh_vec4(q, qb1 + d2);
    let q1_3 = load_sh_vec4(q, qb1 + d3);
    let q2_0 = load_sh_vec4(q, qb2 + d0);
    let q2_1 = load_sh_vec4(q, qb2 + d1);
    let q2_2 = load_sh_vec4(q, qb2 + d2);
    let q2_3 = load_sh_vec4(q, qb2 + d3);
    let q3_0 = load_sh_vec4(q, qb3 + d0);
    let q3_1 = load_sh_vec4(q, qb3 + d1);
    let q3_2 = load_sh_vec4(q, qb3 + d2);
    let q3_3 = load_sh_vec4(q, qb3 + d3);

    let q0_pe = if has_pe {
        load_sh_vec4(q, qb0 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1_pe = if has_pe {
        load_sh_vec4(q, qb1 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2_pe = if has_pe {
        load_sh_vec4(q, qb2 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3_pe = if has_pe {
        load_sh_vec4(q, qb3 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;
    let sub2 = d2 / 32usize;
    let in_sub_w2 = (d2 % 32usize) / 4usize;
    let q8_off2 = sub2 * 9usize;
    let sub3 = d3 / 32usize;
    let in_sub_w3 = (d3 % 32usize) / 4usize;
    let q8_off3 = sub3 * 9usize;
    let sub_pe = d_pe / 32usize;
    let in_sub_wpe = (d_pe % 32usize) / 4usize;
    let q8_off_pe = sub_pe * 9usize;

    if t_start < t_end {
        for t in t_start..t_end {
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);

            let mut dot0 =
                vec4_dot(q0_0, k0) + vec4_dot(q0_1, k1) + vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3);
            let mut dot1 =
                vec4_dot(q1_0, k0) + vec4_dot(q1_1, k1) + vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3);
            let mut dot2 =
                vec4_dot(q2_0, k0) + vec4_dot(q2_1, k1) + vec4_dot(q2_2, k2) + vec4_dot(q2_3, k3);
            let mut dot3 =
                vec4_dot(q3_0, k0) + vec4_dot(q3_1, k1) + vec4_dot(q3_2, k2) + vec4_dot(q3_3, k3);

            if has_pe {
                let kpe = read_kv_vec4(k_cache, row_base, d_pe, q8_off_pe, in_sub_wpe, kv_q8);
                dot0 += vec4_dot(q0_pe, kpe);
                dot1 += vec4_dot(q1_pe, kpe);
                dot2 += vec4_dot(q2_pe, kpe);
                dot3 += vec4_dot(q3_pe, kpe);
            }

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);
            l0 = l0 * al0 + p0;
            m0 = m0n;

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);
            l1 = l1 * al1 + p1;
            m1 = m1n;

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);
            l2 = l2 * al2 + p2;
            m2 = m2n;

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
            let va3 = Vector::new(al3);
            let vp3 = Vector::new(p3);
            l3 = l3 * al3 + p3;
            m3 = m3n;

            a0_0 = fma(vp0, k0, a0_0 * va0);
            a0_1 = fma(vp0, k1, a0_1 * va0);
            a0_2 = fma(vp0, k2, a0_2 * va0);
            a0_3 = fma(vp0, k3, a0_3 * va0);

            a1_0 = fma(vp1, k0, a1_0 * va1);
            a1_1 = fma(vp1, k1, a1_1 * va1);
            a1_2 = fma(vp1, k2, a1_2 * va1);
            a1_3 = fma(vp1, k3, a1_3 * va1);

            a2_0 = fma(vp2, k0, a2_0 * va2);
            a2_1 = fma(vp2, k1, a2_1 * va2);
            a2_2 = fma(vp2, k2, a2_2 * va2);
            a2_3 = fma(vp2, k3, a2_3 * va2);

            a3_0 = fma(vp3, k0, a3_0 * va3);
            a3_1 = fma(vp3, k1, a3_1 * va3);
            a3_2 = fma(vp3, k2, a3_2 * va3);
            a3_3 = fma(vp3, k3, a3_3 * va3);
        }
    }

    if direct_out {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
        let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
        let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
        let ob0 = (b * nh + h0) * v_dim;
        let ob1 = (b * nh + h1) * v_dim;
        let ob2 = (b * nh + h2) * v_dim;
        let ob3 = (b * nh + h3) * v_dim;
        let v_inv0 = Vector::<f32, Const<4>>::new(inv_l0);
        let v_inv1 = Vector::<f32, Const<4>>::new(inv_l1);
        let v_inv2 = Vector::<f32, Const<4>>::new(inv_l2);
        let v_inv3 = Vector::<f32, Const<4>>::new(inv_l3);
        store_sh_vec4(split_buf, ob0 + d0, a0_0 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d1, a0_1 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d2, a0_2 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d3, a0_3 * v_inv0);
        store_sh_vec4(split_buf, ob1 + d0, a1_0 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d1, a1_1 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d2, a1_2 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d3, a1_3 * v_inv1);
        store_sh_vec4(split_buf, ob2 + d0, a2_0 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d1, a2_1 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d2, a2_2 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d3, a2_3 * v_inv2);
        store_sh_vec4(split_buf, ob3 + d0, a3_0 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d1, a3_1 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d2, a3_2 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d3, a3_3 * v_inv3);
    } else {
        let split_stride = v_dim + 2usize;
        let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
        let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
        let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
        let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

        store_sh_vec4(split_buf, sl0 + d0, a0_0);
        store_sh_vec4(split_buf, sl0 + d1, a0_1);
        store_sh_vec4(split_buf, sl0 + d2, a0_2);
        store_sh_vec4(split_buf, sl0 + d3, a0_3);
        store_sh_vec4(split_buf, sl1 + d0, a1_0);
        store_sh_vec4(split_buf, sl1 + d1, a1_1);
        store_sh_vec4(split_buf, sl1 + d2, a1_2);
        store_sh_vec4(split_buf, sl1 + d3, a1_3);
        store_sh_vec4(split_buf, sl2 + d0, a2_0);
        store_sh_vec4(split_buf, sl2 + d1, a2_1);
        store_sh_vec4(split_buf, sl2 + d2, a2_2);
        store_sh_vec4(split_buf, sl2 + d3, a2_3);
        store_sh_vec4(split_buf, sl3 + d0, a3_0);
        store_sh_vec4(split_buf, sl3 + d1, a3_1);
        store_sh_vec4(split_buf, sl3 + d2, a3_2);
        store_sh_vec4(split_buf, sl3 + d3, a3_3);
        if lane == 0usize {
            split_buf[sl0 + v_dim] = m0;
            split_buf[sl0 + v_dim + 1usize] = l0;
            split_buf[sl1 + v_dim] = m1;
            split_buf[sl1 + v_dim + 1usize] = l1;
            split_buf[sl2 + v_dim] = m2;
            split_buf[sl2 + v_dim + 1usize] = l2;
            split_buf[sl3 + v_dim] = m3;
            split_buf[sl3 + v_dim + 1usize] = l3;
        }
    }
}

/// 4-head GQA Split-KV Sparse FlashMLA absorbed-KV kernel (`k_dim = 576`, `v_dim = 512`, Wave32).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn mla_sparse_flash_attention_576_split_kv_gqa4_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    split_buf: &mut [f32],
    n_heads: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
    #[comptime] split_kv: u32,
    #[comptime] direct_out: bool,
) {
    let n_splits = split_kv as usize;
    let h0 = (CUBE_POS_X as usize) * 4usize;
    let h1 = h0 + 1usize;
    let h2 = h0 + 2usize;
    let h3 = h0 + 3usize;
    let split_id = CUBE_POS_Y as usize;
    let b = CUBE_POS_Z as usize;
    let lane = UNIT_POS_X as usize;
    let nh = n_heads as usize;
    let k_dim = 576usize;
    let v_dim = 512usize;
    let count = selected_counts[b] as usize;
    let sel_base = b * (max_selected as usize);
    let chunk = count.div_ceil(n_splits);
    let s_start = split_id * chunk;
    let s_end_raw = s_start + chunk;
    let s_end = select(s_end_raw < count, s_end_raw, count);

    let d0 = lane * 4usize;
    let d1 = (lane + 32usize) * 4usize;
    let d2 = (lane + 64usize) * 4usize;
    let d3 = (lane + 96usize) * 4usize;
    let has_pe = lane < 16usize;
    let d_pe = v_dim + select(has_pe, lane, 0usize) * 4usize;

    let qb0 = (b * nh + h0) * k_dim;
    let qb1 = (b * nh + h1) * k_dim;
    let qb2 = (b * nh + h2) * k_dim;
    let qb3 = (b * nh + h3) * k_dim;

    let q0_0 = load_sh_vec4(q, qb0 + d0);
    let q0_1 = load_sh_vec4(q, qb0 + d1);
    let q0_2 = load_sh_vec4(q, qb0 + d2);
    let q0_3 = load_sh_vec4(q, qb0 + d3);
    let q1_0 = load_sh_vec4(q, qb1 + d0);
    let q1_1 = load_sh_vec4(q, qb1 + d1);
    let q1_2 = load_sh_vec4(q, qb1 + d2);
    let q1_3 = load_sh_vec4(q, qb1 + d3);
    let q2_0 = load_sh_vec4(q, qb2 + d0);
    let q2_1 = load_sh_vec4(q, qb2 + d1);
    let q2_2 = load_sh_vec4(q, qb2 + d2);
    let q2_3 = load_sh_vec4(q, qb2 + d3);
    let q3_0 = load_sh_vec4(q, qb3 + d0);
    let q3_1 = load_sh_vec4(q, qb3 + d1);
    let q3_2 = load_sh_vec4(q, qb3 + d2);
    let q3_3 = load_sh_vec4(q, qb3 + d3);

    let q0_pe = if has_pe {
        load_sh_vec4(q, qb0 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q1_pe = if has_pe {
        load_sh_vec4(q, qb1 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q2_pe = if has_pe {
        load_sh_vec4(q, qb2 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };
    let q3_pe = if has_pe {
        load_sh_vec4(q, qb3 + d_pe)
    } else {
        Vector::<f32, Const<4>>::new(0.0f32)
    };

    let mut m0 = f32::new(-1.0e30_f32);
    let mut l0 = f32::new(0.0f32);
    let mut m1 = f32::new(-1.0e30_f32);
    let mut l1 = f32::new(0.0f32);
    let mut m2 = f32::new(-1.0e30_f32);
    let mut l2 = f32::new(0.0f32);
    let mut m3 = f32::new(-1.0e30_f32);
    let mut l3 = f32::new(0.0f32);
    if has_sinks && split_id == 0usize {
        m0 = sinks[h0];
        l0 = f32::new(1.0f32);
        m1 = sinks[h1];
        l1 = f32::new(1.0f32);
        m2 = sinks[h2];
        l2 = f32::new(1.0f32);
        m3 = sinks[h3];
        l3 = f32::new(1.0f32);
    }

    let mut a0_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a0_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a1_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a2_3 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_0 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_1 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_2 = Vector::<f32, Const<4>>::new(0.0f32);
    let mut a3_3 = Vector::<f32, Const<4>>::new(0.0f32);

    let sub0 = d0 / 32usize;
    let in_sub_w0 = (d0 % 32usize) / 4usize;
    let q8_off0 = sub0 * 9usize;
    let sub1 = d1 / 32usize;
    let in_sub_w1 = (d1 % 32usize) / 4usize;
    let q8_off1 = sub1 * 9usize;
    let sub2 = d2 / 32usize;
    let in_sub_w2 = (d2 % 32usize) / 4usize;
    let q8_off2 = sub2 * 9usize;
    let sub3 = d3 / 32usize;
    let in_sub_w3 = (d3 % 32usize) / 4usize;
    let q8_off3 = sub3 * 9usize;
    let sub_pe = d_pe / 32usize;
    let in_sub_wpe = (d_pe % 32usize) / 4usize;
    let q8_off_pe = sub_pe * 9usize;

    if s_start < s_end {
        for s in s_start..s_end {
            let t = selected_pos[sel_base + s] as usize;
            let blk_idx = t / (block_size as usize);
            let slot = t % (block_size as usize);
            let phys_blk = block_table[blk_idx] as usize;
            let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

            let k0 = read_kv_vec4(k_cache, row_base, d0, q8_off0, in_sub_w0, kv_q8);
            let k1 = read_kv_vec4(k_cache, row_base, d1, q8_off1, in_sub_w1, kv_q8);
            let k2 = read_kv_vec4(k_cache, row_base, d2, q8_off2, in_sub_w2, kv_q8);
            let k3 = read_kv_vec4(k_cache, row_base, d3, q8_off3, in_sub_w3, kv_q8);

            let mut dot0 =
                vec4_dot(q0_0, k0) + vec4_dot(q0_1, k1) + vec4_dot(q0_2, k2) + vec4_dot(q0_3, k3);
            let mut dot1 =
                vec4_dot(q1_0, k0) + vec4_dot(q1_1, k1) + vec4_dot(q1_2, k2) + vec4_dot(q1_3, k3);
            let mut dot2 =
                vec4_dot(q2_0, k0) + vec4_dot(q2_1, k1) + vec4_dot(q2_2, k2) + vec4_dot(q2_3, k3);
            let mut dot3 =
                vec4_dot(q3_0, k0) + vec4_dot(q3_1, k1) + vec4_dot(q3_2, k2) + vec4_dot(q3_3, k3);

            if has_pe {
                let kpe = read_kv_vec4(k_cache, row_base, d_pe, q8_off_pe, in_sub_wpe, kv_q8);
                dot0 += vec4_dot(q0_pe, kpe);
                dot1 += vec4_dot(q1_pe, kpe);
                dot2 += vec4_dot(q2_pe, kpe);
                dot3 += vec4_dot(q3_pe, kpe);
            }

            let sc0 = plane_sum(dot0) * scale;
            let sc1 = plane_sum(dot1) * scale;
            let sc2 = plane_sum(dot2) * scale;
            let sc3 = plane_sum(dot3) * scale;

            let m0n = f32::max(m0, sc0);
            let al0 = f32::exp(m0 - m0n);
            let p0 = f32::exp(sc0 - m0n);
            let va0 = Vector::new(al0);
            let vp0 = Vector::new(p0);
            l0 = l0 * al0 + p0;
            m0 = m0n;

            let m1n = f32::max(m1, sc1);
            let al1 = f32::exp(m1 - m1n);
            let p1 = f32::exp(sc1 - m1n);
            let va1 = Vector::new(al1);
            let vp1 = Vector::new(p1);
            l1 = l1 * al1 + p1;
            m1 = m1n;

            let m2n = f32::max(m2, sc2);
            let al2 = f32::exp(m2 - m2n);
            let p2 = f32::exp(sc2 - m2n);
            let va2 = Vector::new(al2);
            let vp2 = Vector::new(p2);
            l2 = l2 * al2 + p2;
            m2 = m2n;

            let m3n = f32::max(m3, sc3);
            let al3 = f32::exp(m3 - m3n);
            let p3 = f32::exp(sc3 - m3n);
            let va3 = Vector::new(al3);
            let vp3 = Vector::new(p3);
            l3 = l3 * al3 + p3;
            m3 = m3n;

            a0_0 = fma(vp0, k0, a0_0 * va0);
            a0_1 = fma(vp0, k1, a0_1 * va0);
            a0_2 = fma(vp0, k2, a0_2 * va0);
            a0_3 = fma(vp0, k3, a0_3 * va0);

            a1_0 = fma(vp1, k0, a1_0 * va1);
            a1_1 = fma(vp1, k1, a1_1 * va1);
            a1_2 = fma(vp1, k2, a1_2 * va1);
            a1_3 = fma(vp1, k3, a1_3 * va1);

            a2_0 = fma(vp2, k0, a2_0 * va2);
            a2_1 = fma(vp2, k1, a2_1 * va2);
            a2_2 = fma(vp2, k2, a2_2 * va2);
            a2_3 = fma(vp2, k3, a2_3 * va2);

            a3_0 = fma(vp3, k0, a3_0 * va3);
            a3_1 = fma(vp3, k1, a3_1 * va3);
            a3_2 = fma(vp3, k2, a3_2 * va3);
            a3_3 = fma(vp3, k3, a3_3 * va3);
        }
    }

    if direct_out {
        let inv_l0 = select(l0 > 0.0f32, 1.0f32 / l0, 0.0f32);
        let inv_l1 = select(l1 > 0.0f32, 1.0f32 / l1, 0.0f32);
        let inv_l2 = select(l2 > 0.0f32, 1.0f32 / l2, 0.0f32);
        let inv_l3 = select(l3 > 0.0f32, 1.0f32 / l3, 0.0f32);
        let ob0 = (b * nh + h0) * v_dim;
        let ob1 = (b * nh + h1) * v_dim;
        let ob2 = (b * nh + h2) * v_dim;
        let ob3 = (b * nh + h3) * v_dim;
        let v_inv0 = Vector::<f32, Const<4>>::new(inv_l0);
        let v_inv1 = Vector::<f32, Const<4>>::new(inv_l1);
        let v_inv2 = Vector::<f32, Const<4>>::new(inv_l2);
        let v_inv3 = Vector::<f32, Const<4>>::new(inv_l3);
        store_sh_vec4(split_buf, ob0 + d0, a0_0 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d1, a0_1 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d2, a0_2 * v_inv0);
        store_sh_vec4(split_buf, ob0 + d3, a0_3 * v_inv0);
        store_sh_vec4(split_buf, ob1 + d0, a1_0 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d1, a1_1 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d2, a1_2 * v_inv1);
        store_sh_vec4(split_buf, ob1 + d3, a1_3 * v_inv1);
        store_sh_vec4(split_buf, ob2 + d0, a2_0 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d1, a2_1 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d2, a2_2 * v_inv2);
        store_sh_vec4(split_buf, ob2 + d3, a2_3 * v_inv2);
        store_sh_vec4(split_buf, ob3 + d0, a3_0 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d1, a3_1 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d2, a3_2 * v_inv3);
        store_sh_vec4(split_buf, ob3 + d3, a3_3 * v_inv3);
    } else {
        let split_stride = v_dim + 2usize;
        let sl0 = ((b * nh + h0) * n_splits + split_id) * split_stride;
        let sl1 = ((b * nh + h1) * n_splits + split_id) * split_stride;
        let sl2 = ((b * nh + h2) * n_splits + split_id) * split_stride;
        let sl3 = ((b * nh + h3) * n_splits + split_id) * split_stride;

        store_sh_vec4(split_buf, sl0 + d0, a0_0);
        store_sh_vec4(split_buf, sl0 + d1, a0_1);
        store_sh_vec4(split_buf, sl0 + d2, a0_2);
        store_sh_vec4(split_buf, sl0 + d3, a0_3);
        store_sh_vec4(split_buf, sl1 + d0, a1_0);
        store_sh_vec4(split_buf, sl1 + d1, a1_1);
        store_sh_vec4(split_buf, sl1 + d2, a1_2);
        store_sh_vec4(split_buf, sl1 + d3, a1_3);
        store_sh_vec4(split_buf, sl2 + d0, a2_0);
        store_sh_vec4(split_buf, sl2 + d1, a2_1);
        store_sh_vec4(split_buf, sl2 + d2, a2_2);
        store_sh_vec4(split_buf, sl2 + d3, a2_3);
        store_sh_vec4(split_buf, sl3 + d0, a3_0);
        store_sh_vec4(split_buf, sl3 + d1, a3_1);
        store_sh_vec4(split_buf, sl3 + d2, a3_2);
        store_sh_vec4(split_buf, sl3 + d3, a3_3);
        if lane == 0usize {
            split_buf[sl0 + v_dim] = m0;
            split_buf[sl0 + v_dim + 1usize] = l0;
            split_buf[sl1 + v_dim] = m1;
            split_buf[sl1 + v_dim + 1usize] = l1;
            split_buf[sl2 + v_dim] = m2;
            split_buf[sl2 + v_dim + 1usize] = l2;
            split_buf[sl3 + v_dim] = m3;
            split_buf[sl3 + v_dim + 1usize] = l3;
        }
    }
}

/// Generic absorbed-KV FlashMLA kernel supporting arbitrary `k_dim = v_dim + rope_dim <= 1024`,
/// causal window (`window_size`), and sinks (`k_cache` read once for both `K` and `V = K[..v_dim]`).
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments, clippy::implicit_saturating_sub)]
pub(super) fn mla_flash_attention_generic_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    out: &mut [f32],
    pos_start: u32,
    n_heads: u32,
    k_dim: u32,
    v_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    window_size: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = n_heads as usize;
    let kd = k_dim as usize;
    let vd = v_dim as usize;
    let q_base = (b * nh + h) * kd;
    let out_base = (b * nh + h) * vd;
    let pos_q = (pos_start as usize) + b;
    let win = window_size as usize;
    let start_t = if win > 0usize && pos_q >= win {
        pos_q + 1usize - win
    } else {
        0usize
    };

    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for it in 0..4usize {
        acc[it] = 0.0f32;
    }
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = 0.0f32;
    if has_sinks {
        m_i = sinks[h];
        l_i = 1.0f32;
    }

    for t in start_t..=pos_q {
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut d = tid;
        while d < kd {
            let k_val = read_kv_elem(k_cache, row_base, d, kv_q8);
            local_dot += q[q_base + d] * k_val;
            d += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_dot[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for pl in 0..n_planes {
            full_dot += sh_dot[pl];
        }
        let score = full_dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        #[unroll]
        for it in 0..4usize {
            let dv = tid + it * cdim;
            if dv < vd {
                let v_val = read_kv_elem(k_cache, row_base, dv, kv_q8);
                acc[it] = fma(p, v_val, acc[it] * alpha);
            }
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
        sync_cube();
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    #[unroll]
    for it in 0..4usize {
        let dv = tid + it * cdim;
        if dv < vd {
            out[out_base + dv] = acc[it] * inv_l;
        }
    }
}

/// Generic sparse absorbed-KV FlashMLA kernel supporting arbitrary `k_dim = v_dim + rope_dim <= 1024`.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
pub(super) fn mla_sparse_flash_attention_generic_kernel(
    q: &[f32],
    block_table: &[u32],
    k_cache: &[u32],
    sinks: &[f32],
    selected_pos: &[u32],
    selected_counts: &[u32],
    out: &mut [f32],
    n_heads: u32,
    k_dim: u32,
    v_dim: u32,
    block_size: u32,
    row_stride_u32: u32,
    max_selected: u32,
    scale: f32,
    #[comptime] has_sinks: bool,
    #[comptime] kv_q8: bool,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let nh = n_heads as usize;
    let kd = k_dim as usize;
    let vd = v_dim as usize;
    let q_base = (b * nh + h) * kd;
    let out_base = (b * nh + h) * vd;
    let count = selected_counts[b] as usize;
    let sel_base = b * (max_selected as usize);

    let mut acc = Array::<f32>::new(4usize);
    #[unroll]
    for it in 0..4usize {
        acc[it] = 0.0f32;
    }
    let mut sh_dot = Shared::<[f32]>::new_slice(MAX_PLANES);
    let n_planes = cdim / (PLANE_DIM as usize);

    let mut m_i = f32::new(-1.0e30_f32);
    let mut l_i = 0.0f32;
    if has_sinks {
        m_i = sinks[h];
        l_i = 1.0f32;
    }

    for s in 0..count {
        let t = selected_pos[sel_base + s] as usize;
        let blk_idx = t / (block_size as usize);
        let slot = t % (block_size as usize);
        let phys_blk = block_table[blk_idx] as usize;
        let row_base = (phys_blk * (block_size as usize) + slot) * (row_stride_u32 as usize);

        let mut local_dot = 0.0f32;
        let mut d = tid;
        while d < kd {
            let k_val = read_kv_elem(k_cache, row_base, d, kv_q8);
            local_dot += q[q_base + d] * k_val;
            d += cdim;
        }
        let pdot = plane_sum(local_dot);
        if UNIT_POS_PLANE == 0u32 {
            sh_dot[PLANE_POS as usize] = pdot;
        }
        sync_cube();
        let mut full_dot = 0.0f32;
        for pl in 0..n_planes {
            full_dot += sh_dot[pl];
        }
        let score = full_dot * scale;
        let m_new = f32::max(m_i, score);
        let alpha = f32::exp(m_i - m_new);
        let p = f32::exp(score - m_new);

        #[unroll]
        for it in 0..4usize {
            let dv = tid + it * cdim;
            if dv < vd {
                let v_val = read_kv_elem(k_cache, row_base, dv, kv_q8);
                acc[it] = fma(p, v_val, acc[it] * alpha);
            }
        }
        l_i = l_i * alpha + p;
        m_i = m_new;
        sync_cube();
    }

    let inv_l = select(l_i > 0.0f32, 1.0f32 / l_i, 0.0f32);
    #[unroll]
    for it in 0..4usize {
        let dv = tid + it * cdim;
        if dv < vd {
            out[out_base + dv] = acc[it] * inv_l;
        }
    }
}

/// Dispatch dense/SWA absorbed-KV FlashMLA (`K` `[1, k_dim]`, `V = K[..v_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_mla_absorbed(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    let max_vis = if cfg.window_size > 0 {
        cfg.window_size.min(pos_start + batch)
    } else {
        pos_start + batch
    };
    if dev.profile.plane_dim == 32 && k_dim == 576 && v_dim == 512 && n_heads.is_multiple_of(4) {
        let use_split = (1..=4).contains(&batch) && max_vis >= 64;
        if use_split {
            let split_kv = 16usize;
            let needed = batch * n_heads * split_kv * (v_dim + 2);
            let owned;
            let split_buf = match split_scratch {
                Some(sb) if sb.len >= needed => sb,
                _ => {
                    owned = dev.empty_f32(needed);
                    &owned
                }
            };
            unsafe {
                mla_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    split_buf.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    split_kv as u32,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, batch as u32, 1),
                    CubeDim::new_1d(32),
                    split_buf.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    v_dim as u32,
                    4,
                    split_kv as u32,
                );
            }
            dev.record_launch();
            dev.record_launch();
        } else {
            unsafe {
                mla_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, 1, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    out.as_arg(),
                    pos_start as u32,
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    cfg.window_size as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    1,
                    true,
                );
            }
            dev.record_launch();
        }
        return;
    }

    let p = dev.profile.plane_dim.max(32);
    let desired = (v_dim.max(k_dim) as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        mla_flash_attention_generic_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            sinks_buf.as_arg(),
            out.as_arg(),
            pos_start as u32,
            n_heads as u32,
            k_dim as u32,
            v_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            cfg.window_size as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

#[cube(launch_unchecked)]
pub(super) fn vha_head_mix_kernel(
    x: &[f32],
    mix_w: &[f32],
    out: &mut [f32],
    out_heads: u32,
    in_heads: u32,
    head_dim: u32,
) {
    let b = CUBE_POS_X as usize;
    let h = CUBE_POS_Y as usize;
    let tid = UNIT_POS_X as usize;
    let cdim = CUBE_DIM_X as usize;
    let oh = out_heads as usize;
    let ih = in_heads as usize;
    let hd = head_dim as usize;

    let mut d = tid;
    while d < hd {
        let mut acc = 0.0f32;
        for g in 0..ih {
            acc += mix_w[h * ih + g] * x[(b * ih + g) * hd + d];
        }
        out[(b * oh + h) * hd + d] = acc;
        d += cdim;
    }
}

/// Dispatch sparse absorbed-KV FlashMLA over `(selected_pos, selected_counts)`.
#[allow(clippy::too_many_arguments)]
pub fn sparse_flash_attention_mla_absorbed(
    dev: &UmaDevice,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    selected_pos: &GpuBuffer,
    selected_counts: &GpuBuffer,
    out: &GpuBuffer,
    split_scratch: Option<&GpuBuffer>,
    batch: usize,
    n_heads: usize,
    k_dim: usize,
    v_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    max_selected: usize,
    kv_q8: bool,
    cfg: AttnConfig<'_>,
) {
    let has_sinks = cfg.sinks.is_some();
    let sinks_buf = cfg.sinks.unwrap_or(q);
    if dev.profile.plane_dim == 32 && k_dim == 576 && v_dim == 512 && n_heads.is_multiple_of(4) {
        let use_split = (1..=4).contains(&batch) && max_selected >= 64;
        if use_split {
            let split_kv = 16usize;
            let needed = batch * n_heads * split_kv * (v_dim + 2);
            let owned;
            let split_buf = match split_scratch {
                Some(sb) if sb.len >= needed => sb,
                _ => {
                    owned = dev.empty_f32(needed);
                    &owned
                }
            };
            unsafe {
                mla_sparse_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, split_kv as u32, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    selected_pos.as_arg(),
                    selected_counts.as_arg(),
                    split_buf.as_arg(),
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    max_selected as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    split_kv as u32,
                    false,
                );
                flash_attention_split_reduce_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static(n_heads as u32, batch as u32, 1),
                    CubeDim::new_1d(32),
                    split_buf.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    v_dim as u32,
                    4,
                    split_kv as u32,
                );
            }
            dev.record_launch();
            dev.record_launch();
        } else {
            unsafe {
                mla_sparse_flash_attention_576_split_kv_gqa4_kernel::launch_unchecked(
                    &dev.client,
                    CubeCount::Static((n_heads / 4) as u32, 1, batch as u32),
                    CubeDim::new_1d(32),
                    q.as_arg(),
                    block_table.as_arg(),
                    k_cache.as_arg(),
                    sinks_buf.as_arg(),
                    selected_pos.as_arg(),
                    selected_counts.as_arg(),
                    out.as_arg(),
                    n_heads as u32,
                    block_size as u32,
                    row_stride_u32 as u32,
                    max_selected as u32,
                    cfg.scale,
                    has_sinks,
                    kv_q8,
                    1,
                    true,
                );
            }
            dev.record_launch();
        }
        return;
    }

    let p = dev.profile.plane_dim.max(32);
    let desired = (v_dim.max(k_dim) as u32).clamp(p, 256);
    let cube_dim = desired.div_ceil(p).saturating_mul(p).clamp(p, 256);
    unsafe {
        mla_sparse_flash_attention_generic_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, n_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            q.as_arg(),
            block_table.as_arg(),
            k_cache.as_arg(),
            sinks_buf.as_arg(),
            selected_pos.as_arg(),
            selected_counts.as_arg(),
            out.as_arg(),
            n_heads as u32,
            k_dim as u32,
            v_dim as u32,
            block_size as u32,
            row_stride_u32 as u32,
            max_selected as u32,
            cfg.scale,
            has_sinks,
            kv_q8,
        );
    }
    dev.record_launch();
}

/// Mix attention heads along the head axis (`ERNIE 5.5` VHA):
/// `out[b, h, d] = sum_{g=0..in_heads} mix_w[h, g] * x[b, g, d]`.
#[allow(clippy::too_many_arguments)]
pub fn vha_head_mix(
    dev: &UmaDevice,
    x: &GpuBuffer,
    mix_w: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    out_heads: usize,
    in_heads: usize,
    head_dim: usize,
) {
    if batch == 0 || out_heads == 0 || in_heads == 0 || head_dim == 0 {
        return;
    }
    let cube_dim = (head_dim as u32).max(dev.profile.plane_dim).min(256);
    unsafe {
        vha_head_mix_kernel::launch_unchecked(
            &dev.client,
            CubeCount::Static(batch as u32, out_heads as u32, 1),
            CubeDim::new_1d(cube_dim),
            x.as_arg(),
            mix_w.as_arg(),
            out.as_arg(),
            out_heads as u32,
            in_heads as u32,
            head_dim as u32,
        );
    }
    dev.record_launch();
}
