use cubecl::prelude::*;

mod csa2_msa;
mod qsa_hy4_ernie;

pub use csa2_msa::csa2_compress_block;
pub use csa2_msa::csa2_compress_block_perdim;
pub use csa2_msa::csa2_lightning_score;
pub use csa2_msa::csa2_select_topk;
pub use csa2_msa::msa_expand_topk_blocks_to_pos;
pub use csa2_msa::msa_score_blocks;
pub use csa2_msa::msa_score_blocks_q4h;
pub use csa2_msa::msa_topk_blocks_gpu;
pub use csa2_msa::msa_topk_blocks_gpu_ex;
pub use qsa_hy4_ernie::csa_kpool_finalize;
pub use qsa_hy4_ernie::ernie_dsa_lightning_score;
pub use qsa_hy4_ernie::hca_add_ape_rows;
pub use qsa_hy4_ernie::hca_compress_blocks_elemwise;
pub use qsa_hy4_ernie::hy4_kpool_finalize;
pub use qsa_hy4_ernie::hy4_lightning_score_pools;
pub use qsa_hy4_ernie::hy4_select_topk_blocks;
pub use qsa_hy4_ernie::qsa_pool_keys;
pub use qsa_hy4_ernie::qsa_pool_norm_rope_keys;
pub use qsa_hy4_ernie::qsa_score_blocks;
pub use qsa_hy4_ernie::qsa_select_topk_blocks;

/// Helper: select top-k indices descending from `scores` (only considering entries `> -1e20`).
pub fn select_top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut valid: Vec<(usize, f32)> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v > -1.0e20)
        .collect();
    valid.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    valid.truncate(k);
    valid.sort_by_key(|&(idx, _)| idx);
    valid.into_iter().map(|(idx, _)| idx).collect()
}

#[cube]
fn f32_to_ordered_u32(v: f32) -> u32 {
    let bits = u32::reinterpret(v);
    let xor_mask = select(
        (bits & 0x8000_0000u32) != 0u32,
        0xFFFF_FFFFu32,
        0x8000_0000u32,
    );
    bits ^ xor_mask
}

const MAX_QSA_IDX_DIM: usize = 512;
const MAX_PLANES: usize = 32;
