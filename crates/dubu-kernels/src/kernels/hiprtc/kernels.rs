//! Concatenated HIPRTC kernel source assembled in exact compilation order.
//!
//! Split by domain under `src/` for maintainability; `concat!` keeps the
//! resulting translation unit byte-for-byte identical across builds.

pub const HIPRTC_KERNEL_SRC: &str = concat!(
    include_str!("src/01_prelude.hip"),
    include_str!("src/02_gemm_base.hip"),
    include_str!("src/03_bidir_attn.hip"),
    include_str!("src/04_dist_moe_gemv.hip"),
    include_str!("src/05_gemm_q8_t1_rq.hip"),
    include_str!("src/06_paged_attn_pack.hip"),
    include_str!("src/07_gemm_int8_wmma.hip"),
    include_str!("src/10_paged_lds_fa.hip"),
    include_str!("src/11_moe_supertile.hip"),
    include_str!("src/12_t1_diet_fused.hip"),
    include_str!("src/13_dist_rdma_fused.hip"),
    include_str!("src/14_cdna_mfma.hip"),
    include_str!("src/15_deltanet_b1.hip"),
    include_str!("src/16_xdna_bfp16.hip"),
    include_str!("src/17_w4a4_arcquant.hip"),
    include_str!("src/18_sol_attn2_wmma.hip"),
);
