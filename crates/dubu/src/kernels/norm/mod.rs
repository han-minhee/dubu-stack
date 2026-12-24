use cubecl::prelude::*;

mod adaln;
mod rms;
mod variants;

pub use adaln::layer_norm_adaln_modulate;
pub use adaln::residual_gated_add;

pub use rms::fused_add_comm_bf16_rms_norm;
pub use rms::fused_add_comm_bf16_rms_norm_fwht;
pub use rms::fused_add_comm_bf16_rms_norm_fwht_q8_1;
pub use rms::fused_add_comm_bf16_rms_norm_fwht_q8_1_blocksum;
pub use rms::fused_add_comm_bf16_rms_norm_inplace;
pub use rms::fused_add_rms_norm;
pub use rms::fused_add_rms_norm_fwht;
pub use rms::fused_add_rms_norm_fwht_q8_1;
pub use rms::fused_add_rms_norm_fwht_q8_1_blocksum;
pub use rms::fused_post_add_comm_bf16_scale_pre_rms_norm;
pub use rms::fused_post_add_comm_bf16_scale_pre_rms_norm_q8_1;
pub use rms::fused_post_add_pre_rms_norm;
pub use rms::fused_post_add_scale_pre_rms_norm;
pub use rms::fused_post_add_scale_pre_rms_norm_q8_1;
pub use rms::rms_norm;
pub use rms::rms_norm_add_residual;
pub use rms::rms_norm_add_residual_and_scale;
pub use rms::rms_norm_fwht;
pub use rms::rms_norm_fwht_q8_1;
pub use rms::rms_norm_fwht_q8_1_blocksum;
pub use rms::rms_norm_no_weight_fwht_q8_1_blocksum;
pub use rms::rms_norm_scaled_add_residual;
pub use variants::gated_rms_norm;
pub use variants::gated_rms_norm_sigmoid;
pub use variants::gated_rms_norm_sigmoid_q8_1;
pub use variants::l2_clip_rows;
pub use variants::l2_clip_rows_tau;
pub use variants::l2_norm_rows;
pub use variants::layer_norm;
pub use variants::rms_norm_no_weight;
pub use variants::rms_norm_no_weight_additive_eps;
pub use variants::rms_norm_to_q8_1_offset;
pub use variants::rms_norm_to_q8_1_sums;

#[cube]
fn read_bf16_u32_elem(peer_bf16: &[u32], elem_idx: usize) -> f32 {
    let p_word = peer_bf16[elem_idx / 2usize];
    select(
        (elem_idx & 1usize) == 0usize,
        f32::reinterpret((p_word & 0xFFFFu32) << 16u32),
        f32::reinterpret(p_word & 0xFFFF_0000u32),
    )
}

#[cube]
pub(crate) fn shuffle_fwht32_lane(mut v: f32, lane32: u32) -> f32 {
    let p1 = plane_shuffle_xor(v, 1u32);
    v = select((lane32 & 1u32) != 0u32, p1 - v, v + p1);
    let p2 = plane_shuffle_xor(v, 2u32);
    v = select((lane32 & 2u32) != 0u32, p2 - v, v + p2);
    let p4 = plane_shuffle_xor(v, 4u32);
    v = select((lane32 & 4u32) != 0u32, p4 - v, v + p4);
    let p8 = plane_shuffle_xor(v, 8u32);
    v = select((lane32 & 8u32) != 0u32, p8 - v, v + p8);
    let p16 = plane_shuffle_xor(v, 16u32);
    v = select((lane32 & 16u32) != 0u32, p16 - v, v + p16);
    v * 0.176_776_7_f32
}

const MAX_PLANES_PER_CUBE: usize = 32;
