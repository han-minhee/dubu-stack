use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::prelude::*;

mod nd_rope;
mod q4h;
mod standard;

pub use nd_rope::qk_rms_norm_rope_cos_sin;
pub use nd_rope::rope_apply_cos_sin_inplace;

pub use q4h::fused_msa_ik_norm_rope_q4h_write;
pub use q4h::fused_msa_ik_rope_q4h_write;
pub use q4h::fused_rope_fwht_kv_asym_write;
pub use q4h::fused_rope_fwht_kv_asym_write_ex;
pub use q4h::fused_rope_fwht_kv_asym_write_packed_qkv;
pub use q4h::fused_rope_fwht_kv_q4h_write;
pub use q4h::fused_rope_fwht_kv_q4h_write_ex;
pub use q4h::fused_rope_fwht_kv_q4h_write_packed_qkv;
pub use standard::fused_qwen4_qsa_qkv_norm_rope_kv_write;
pub use standard::fused_qwen4_qsa_qkv_norm_rope_kv_write_batched;
pub use standard::fused_rope_kv_write;
pub use standard::fused_rope_kv_write_ex;
pub use standard::fused_rope_kv_write_ex_batched;
pub use standard::fused_rope_kv_write_indirect;
pub use standard::fused_rope_kv_write_packed_qkv;
pub use standard::fused_rope_kv_write_packed_qkv_batched;
pub use standard::kv_write_only;
pub use standard::kv_write_tied_only;
pub use standard::rms_norm_rope_inplace;
pub use standard::rms_norm_rope_inplace_batched;
pub use standard::rope_apply_inplace;
pub use standard::rope_apply_inplace_strided;

fn aligned_rope_cube_dim(dev: &Device, head_dim: usize) -> u32 {
    let p = dev.profile.plane_dim.max(1);
    let desired = (head_dim as u32).min(256).max(p);
    let aligned = desired.div_ceil(p) * p;
    aligned.min(256).max(p)
}

/// Configuration for frontier RoPE variants: partial RoPE, offset RoPE,
/// inverse RoPE (`derope`), proportional RoPE (`custom_freqs`), weightless V-RMSNorm,
/// tied `K == V`, and KV-shared layer skip (`write_kv = false`).
#[derive(Clone, Copy)]
pub struct RopeConfig<'a> {
    pub rot_dim: usize,
    pub rope_offset: usize,
    pub theta: f32,
    pub neox: bool,
    pub inverse: bool,
    pub custom_freqs: Option<&'a GpuBuffer>,
    pub v_rms_norm: bool,
    pub tie_k_v: bool,
    pub write_kv: bool,
}

impl<'a> RopeConfig<'a> {
    pub fn standard(head_dim: usize, theta: f32, neox: bool) -> Self {
        Self {
            rot_dim: head_dim,
            rope_offset: 0,
            theta,
            neox,
            inverse: false,
            custom_freqs: None,
            v_rms_norm: false,
            tie_k_v: false,
            write_kv: true,
        }
    }
}

#[cube]
fn apply_rope_elem(
    d: usize,
    val: f32,
    sh: &Shared<[f32]>,
    pos: u32,
    rot_dim: u32,
    rope_offset: u32,
    theta: f32,
    custom_freqs: &[f32],
    #[comptime] neox: bool,
    #[comptime] inverse: bool,
    #[comptime] has_custom_freqs: bool,
) -> f32 {
    let ro = rope_offset as usize;
    let rdim = rot_dim as usize;
    if d >= ro && d < ro + rdim {
        let rd = d - ro;
        let half_r = rdim / 2usize;
        let pair_idx = if neox {
            select(rd < half_r, rd, rd - half_r)
        } else {
            rd / 2usize
        };
        let base_freq = f32::powf(
            theta,
            -2.0f32 * f32::cast_from(pair_idx as u32) / f32::cast_from(rot_dim),
        );
        let inv_freq = if has_custom_freqs {
            let ff = custom_freqs[pair_idx];
            select(ff > 1.0e20_f32, 0.0f32, base_freq / ff)
        } else {
            base_freq
        };
        let angle = f32::cast_from(pos) * inv_freq;
        let cos_a = f32::cos(angle);
        let raw_sin = f32::sin(angle);
        let sin_a = if inverse { -raw_sin } else { raw_sin };
        let partner_rd = if neox {
            select(rd < half_r, rd + half_r, rd - half_r)
        } else {
            select((rd % 2usize) == 0usize, rd + 1usize, rd - 1usize)
        };
        let is_first = if neox {
            rd < half_r
        } else {
            (rd % 2usize) == 0usize
        };
        let vp = sh[ro + partner_rd];
        select(is_first, val * cos_a - vp * sin_a, vp * sin_a + val * cos_a)
    } else {
        val
    }
}

const MAX_HD: usize = 1024;
const MAX_PLANES_PER_CUBE: usize = 32;
