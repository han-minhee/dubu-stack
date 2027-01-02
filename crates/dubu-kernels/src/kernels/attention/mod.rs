use crate::kernels::backend::GpuBuffer;
use crate::kernels::fp16_util::{sign_extend_i8, unpack_f16_lo, unpack_f16_pair};
use cubecl::prelude::*;

mod bidirectional;
mod decode;
mod mla;
#[cfg(test)]
pub use prefill::wmma_flash_attn_required_lds;
mod prefill;
mod sol_attn2;
mod sparse;

pub use bidirectional::bidirectional_flash_attention;
pub use decode::SPLIT_KV_MIN_KV_SPAN;
pub use decode::flash_attention;
pub use decode::flash_attention_decode_batched;
pub use decode::flash_attention_decode_q8_1;
pub use decode::flash_attention_ex;
pub use decode::flash_attention_ex_with_split;
pub use decode::flash_attention_with_split;
pub use decode::flash_attention_with_split_indirect;
pub use mla::flash_attention_mla_absorbed;
pub use mla::sparse_flash_attention_mla_absorbed;
pub use mla::vha_head_mix;
pub use sol_attn2::{
    SOL_ATTN2_DEFAULT_BLOCK_K, sol_attn2_bidirectional_attention, sol_attn2_shape_supported,
};
pub use sparse::csa2_flash_attention;
pub use sparse::csa2_flash_attention_with_split;
pub use sparse::relpos_flash_attention;
pub use sparse::relpos_flash_attention_with_split;
pub use sparse::sparse_flash_attention;
pub use sparse::sparse_flash_attention_with_split;
pub use sparse::tied_flash_attention_512_with_split;

#[cube]
fn read_kv_pair(
    cache: &[u32],
    row_base: usize,
    d_even: usize,
    q8_off: usize,
    in_sub_w: usize,
    shift_bits: u32,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<2>> {
    let mut out = Vector::<f32, Const<2>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sc * sign_extend_i8(w >> shift_bits));
        out.insert(1usize, sc * sign_extend_i8(w >> (shift_bits + 8u32)));
        out
    } else {
        unpack_f16_pair(cache[row_base + d_even / 2usize])
    }
}

#[cube]
fn read_kv_vec4(
    cache: &[u32],
    row_base: usize,
    d_base: usize,
    q8_off: usize,
    in_sub_w: usize,
    #[comptime] kv_q8: bool,
) -> Vector<f32, Const<4>> {
    let mut out = Vector::<f32, Const<4>>::empty();
    if kv_q8 {
        let sc = unpack_f16_lo(cache[row_base + q8_off]);
        let w = cache[row_base + q8_off + 1usize + in_sub_w];
        out.insert(0usize, sign_extend_i8(w));
        out.insert(1usize, sign_extend_i8(w >> 8u32));
        out.insert(2usize, sign_extend_i8(w >> 16u32));
        out.insert(3usize, sign_extend_i8(w >> 24u32));
        out * Vector::new(sc)
    } else {
        let pa = unpack_f16_pair(cache[row_base + d_base / 2usize]);
        let pb = unpack_f16_pair(cache[row_base + d_base / 2usize + 1usize]);
        out.insert(0usize, pa.extract(0usize));
        out.insert(1usize, pa.extract(1usize));
        out.insert(2usize, pb.extract(0usize));
        out.insert(3usize, pb.extract(1usize));
        out
    }
}

#[cube]
fn cube_dot_reduce(local_dot: f32, sh_planes: &mut Shared<[f32]>, n_planes: usize) -> f32 {
    let p_sum = plane_sum(local_dot);
    if UNIT_POS_PLANE == 0u32 {
        sh_planes[PLANE_POS as usize] = p_sum;
    }
    sync_cube();
    let mut dot = 0.0f32;
    for p in 0..n_planes {
        dot += sh_planes[p];
    }
    sync_cube();
    dot
}

/// Configuration for FlashAttention variants (custom scale, SWA window, per-head attention sinks).
#[derive(Clone, Copy)]
pub struct AttnConfig<'a> {
    pub scale: f32,
    /// `0` = full causal attention; `> 0` = sliding window over `[pos.saturating_sub(window - 1)..=pos]`.
    pub window_size: usize,
    /// Optional per-head learned sink logits `[n_heads]` added as `exp(sink)` to softmax denominator.
    pub sinks: Option<&'a GpuBuffer>,
}

impl<'a> AttnConfig<'a> {
    pub fn standard(head_dim: usize) -> Self {
        Self {
            scale: 1.0f32 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        }
    }
}

#[cube]
fn read_kv_elem(cache: &[u32], row_base: usize, d: usize, #[comptime] kv_q8: bool) -> f32 {
    if !kv_q8 {
        let word = cache[row_base + d / 2usize];
        let p = unpack_f16_pair(word);
        select((d % 2usize) == 0usize, p.extract(0usize), p.extract(1usize))
    } else {
        let sub = d / 32usize;
        let in_sub = d % 32usize;
        let sub_off = row_base + sub * 9usize;
        let scale = unpack_f16_lo(cache[sub_off]);
        let q_word = cache[sub_off + 1usize + in_sub / 4usize];
        let q8 = sign_extend_i8(q_word >> (((in_sub % 4usize) * 8usize) as u32));
        scale * q8
    }
}

#[cube]
fn write_q8_1_vec4(
    out_qs: &mut [u32],
    out_scales: &mut [f32],
    elem_off: usize,
    lane: usize,
    v: Vector<f32, Const<4>>,
) {
    let mut m = f32::max(
        f32::max(f32::abs(v.extract(0usize)), f32::abs(v.extract(1usize))),
        f32::max(f32::abs(v.extract(2usize)), f32::abs(v.extract(3usize))),
    );
    m = f32::max(m, plane_shuffle_xor(m, 1u32));
    m = f32::max(m, plane_shuffle_xor(m, 2u32));
    m = f32::max(m, plane_shuffle_xor(m, 4u32));

    let d = m / 127.0f32;
    let inv_d = select(m > 0.0f32, 127.0f32 / m, 0.0f32);
    if (lane % 8usize) == 0usize {
        out_scales[elem_off / 32usize] = d;
    }

    let q0 = i32::cast_from(f32::clamp(
        f32::round(v.extract(0usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q1 = i32::cast_from(f32::clamp(
        f32::round(v.extract(1usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q2 = i32::cast_from(f32::clamp(
        f32::round(v.extract(2usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let q3 = i32::cast_from(f32::clamp(
        f32::round(v.extract(3usize) * inv_d),
        -127.0f32,
        127.0f32,
    ));
    let packed = (u32::reinterpret(q0) & 0xFFu32)
        | ((u32::reinterpret(q1) & 0xFFu32) << 8u32)
        | ((u32::reinterpret(q2) & 0xFFu32) << 16u32)
        | ((u32::reinterpret(q3) & 0xFFu32) << 24u32);
    out_qs[elem_off / 4usize] = packed;
}

#[cube]
fn load_sh_vec4(buf: &[f32], off: usize) -> Vector<f32, Const<4>> {
    let mut v = Vector::<f32, Const<4>>::empty();
    v.insert(0usize, buf[off]);
    v.insert(1usize, buf[off + 1usize]);
    v.insert(2usize, buf[off + 2usize]);
    v.insert(3usize, buf[off + 3usize]);
    v
}

#[cube]
fn write_out_vec4(out: &mut [f32], off: usize, v: Vector<f32, Const<4>>) {
    out[off] = v.extract(0usize);
    out[off + 1usize] = v.extract(1usize);
    out[off + 2usize] = v.extract(2usize);
    out[off + 3usize] = v.extract(3usize);
}

#[cube]
fn store_sh_vec4(buf: &mut [f32], off: usize, v: Vector<f32, Const<4>>) {
    buf[off] = v.extract(0usize);
    buf[off + 1usize] = v.extract(1usize);
    buf[off + 2usize] = v.extract(2usize);
    buf[off + 3usize] = v.extract(3usize);
}

#[cube]
fn vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    let prod = a * b;
    prod.extract(0usize) + prod.extract(1usize) + prod.extract(2usize) + prod.extract(3usize)
}

const MAX_PLANES: usize = 32;
