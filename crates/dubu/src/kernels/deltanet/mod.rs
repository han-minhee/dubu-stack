use cubecl::prelude::*;

mod gdp;
mod kda;
mod prefill_wy;
mod step;

pub use gdp::gdp_conv1d_split_l2norm_expand_b1;
pub use gdp::gdp_extract_gate_rmsnorm;
pub use gdp::gdp_extract_gate_rmsnorm_fwht_q8_1_blocksum_b1;
pub use gdp::gdp_extract_gate_rmsnorm_q8_1_sums_b1;
pub use gdp::gdp_split_l2norm_expand;
pub use kda::kda_recurrent_step;
pub use prefill_wy::gated_delta_rule_prefill_4col;
pub use prefill_wy::gated_delta_rule_prefill_4col_strided;
pub use prefill_wy::gated_delta_rule_prefill_chunked_wy;
pub use prefill_wy::gated_delta_rule_prefill_chunked_wy_fused_gates;
pub use prefill_wy::gated_delta_rule_prefill_chunked_wy_fused_gates_strided;
pub use prefill_wy::gated_delta_rule_prefill_chunked_wy_with_m;
pub use step::deltanet_conv1d_split_l2norm;
pub use step::deltanet_conv1d_split_l2norm_slot;
pub use step::deltanet_conv1d_split_l2norm_slots;
pub use step::deltanet_gates;
pub use step::gated_delta_rule_step;
pub use step::gated_delta_rule_step_fused_gates;
pub use step::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_blocksum_strided_b1;
pub use step::gated_delta_rule_step_fused_gates_gated_rms_fwht_q8_1_strided_b1;
pub use step::gated_delta_rule_step_fused_gates_gated_rms_q8_1_strided_b1;
pub use step::gated_delta_rule_step_fused_gates_slot;
pub use step::gated_delta_rule_step_fused_gates_slots;
pub use step::gated_delta_rule_step_fused_gates_strided;
pub use step::gated_delta_rule_step_slot;
pub use step::ssm_conv1d;
pub use step::ssm_conv1d_slot;
pub use step::ssm_conv1d_slots;
pub use step::ssm_conv1d_strided;

#[cube]
fn shuffle_sum_8(val: f32) -> f32 {
    let mut x = val;
    x += plane_shuffle_xor(x, 4u32);
    x += plane_shuffle_xor(x, 2u32);
    x += plane_shuffle_xor(x, 1u32);
    x
}

#[cube]
pub(crate) fn shuffle_sum_16(val: f32) -> f32 {
    let mut x = val;
    x += plane_shuffle_xor(x, 8u32);
    x += plane_shuffle_xor(x, 4u32);
    x += plane_shuffle_xor(x, 2u32);
    x += plane_shuffle_xor(x, 1u32);
    x
}

#[cube]
fn shuffle_max_16(val: f32) -> f32 {
    let mut x = val;
    x = f32::max(x, plane_shuffle_xor(x, 8u32));
    x = f32::max(x, plane_shuffle_xor(x, 4u32));
    x = f32::max(x, plane_shuffle_xor(x, 2u32));
    x = f32::max(x, plane_shuffle_xor(x, 1u32));
    x
}

#[cube]
fn dn_vec4_dot(a: Vector<f32, Const<4>>, b: Vector<f32, Const<4>>) -> f32 {
    fma(
        a.extract(0usize),
        b.extract(0usize),
        fma(
            a.extract(1usize),
            b.extract(1usize),
            fma(
                a.extract(2usize),
                b.extract(2usize),
                a.extract(3usize) * b.extract(3usize),
            ),
        ),
    )
}

const MAX_CHANNELS_PER_CUBE: usize = 128;
const MAX_CONV_HIST: usize = 16;
