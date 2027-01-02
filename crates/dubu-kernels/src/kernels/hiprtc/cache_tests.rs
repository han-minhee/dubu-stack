use super::cache::{
    evict_hsaco_cache_lru, hsaco_cache_key, hsaco_cache_path, read_hsaco_cache, write_hsaco_cache,
};
use super::*;

#[test]
fn hsaco_cache_key_elf_and_lru() {
    let k1 = hsaco_cache_key(
        "gfx1151",
        "7.2",
        "-std=c++17 -O3 -ffast-math",
        "int x;",
        "none",
    );
    let k2 = hsaco_cache_key(
        "gfx1151",
        "7.2",
        "-std=c++17 -O3 -ffast-math",
        "int x;",
        "none",
    );
    let k3 = hsaco_cache_key(
        "gfx1150",
        "7.2",
        "-std=c++17 -O3 -ffast-math",
        "int x;",
        "none",
    );
    let k4 = hsaco_cache_key("gfx1151", "7.2", "-std=c++17 -O3", "int x;", "none");
    assert_eq!(k1, k2);
    assert_ne!(k1, k3);
    assert_ne!(k1, k4);
    assert_eq!(k1.len(), 64);

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let mut fake_elf = vec![0u8; 2048];
    fake_elf[..4].copy_from_slice(b"\x7fELF");
    fake_elf[4] = 2; // ELFCLASS64
    fake_elf[5] = 1; // ELFDATA2LSB
    fake_elf[18..20].copy_from_slice(&0x00E0u16.to_le_bytes()); // EM_AMDGPU

    let p1 = hsaco_cache_path(root, &k1);
    write_hsaco_cache(root, &p1, &k1, &fake_elf);
    assert_eq!(
        read_hsaco_cache(&p1, &k1).as_deref(),
        Some(fake_elf.as_slice())
    );

    // Reject corrupt non-ELF payload and delete it on read.
    let bad = hsaco_cache_path(root, &k3);
    std::fs::create_dir_all(bad.parent().unwrap()).unwrap();
    std::fs::write(&bad, vec![0x42u8; 2048]).unwrap();
    assert!(read_hsaco_cache(&bad, &k3).is_none());
    assert!(!bad.exists());

    // Evict oldest file when over budget.
    let p4 = hsaco_cache_path(root, &k4);
    write_hsaco_cache(root, &p4, &k4, &fake_elf);
    evict_hsaco_cache_lru(root, 3000);
    assert!(!p1.exists() || !p4.exists());
    assert!(p1.exists() || p4.exists());
}

#[test]
fn rdna_hiprtc_dispatch_guards_rdna3_rdna4_and_excludes_cdna() {
    use dubu_core::core::DeviceProfile;

    let strix_halo = DeviceProfile::detect(
        "AMD Radeon 8060S Graphics (gfx1151)",
        "rocm-hip",
        32,
        65536,
        true,
        true,
    );
    assert!(profile_supports_rdna_hiprtc(&strix_halo, true));
    assert!(!profile_supports_rdna_hiprtc(&strix_halo, false));

    let rdna3_dgpu = DeviceProfile::detect(
        "AMD Radeon RX 7900 XTX (gfx1100)",
        "rocm-hip",
        32,
        65536,
        true,
        false,
    );
    assert!(profile_supports_rdna_hiprtc(&rdna3_dgpu, true));

    let rdna4_dgpu = DeviceProfile::detect(
        "AMD Radeon RX 9070 XT (gfx1201)",
        "rocm-hip",
        32,
        65536,
        true,
        false,
    );
    assert!(profile_supports_rdna_hiprtc(&rdna4_dgpu, true));
    assert!(!profile_supports_cdna_mfma(&rdna4_dgpu, false));

    let rdna_next = DeviceProfile::detect(
        "AMD Radeon Graphics (gfx1250)",
        "rocm-hip",
        32,
        65536,
        true,
        false,
    );
    assert!(profile_supports_rdna_hiprtc(&rdna_next, true));
    assert!(!profile_supports_cdna_mfma(&rdna_next, false));

    let cdna3 = DeviceProfile::detect(
        "AMD Instinct MI300X (gfx942)",
        "rocm-hip",
        64,
        65536,
        true,
        false,
    );
    assert!(!profile_supports_rdna_hiprtc(&cdna3, false));
    assert!(!profile_supports_rdna_hiprtc(&cdna3, true));
    assert!(profile_supports_cdna_mfma(&cdna3, true));
    assert!(!profile_supports_cdna_mfma(&cdna3, false));

    let cdna4 = DeviceProfile::detect(
        "AMD Instinct MI350X (gfx950)",
        "rocm-hip",
        64,
        163840,
        true,
        false,
    );
    assert!(!profile_supports_rdna_hiprtc(&cdna4, false));
    assert!(!profile_supports_rdna_hiprtc(&cdna4, true));
    assert!(profile_supports_cdna_mfma(&cdna4, true));
    assert!(!profile_supports_cdna_mfma(&cdna4, false));
}

#[test]
fn gfx1250_filters_out_wmma_stub_symbols() {
    for wmma_sym in [
        "gemm_f16_128x128_bk64",
        "gemm_bf16_128x128_bk64",
        "gemm_q8_0_soa_64x128_bk64",
        "gemm_q4k_direct_128x128_bk64",
        "gemm_q6k_soa_128x128_bk64",
        "gemm_uprog24_64x128_bk64",
        "gemm_rq_fmt0_64x128_bk64",
        "bidirectional_flash_attn_wmma_d64",
        "causal_flash_attn_wmma_d128",
        "causal_flash_attn_paged_wmma_d256",
        "moe_supertile_stage1_u3_ungated_wmma_i8",
        "moe_supertile_stage2_uprog24_k256_wmma_i8",
    ] {
        assert!(
            is_rdna_wmma_kernel_name(wmma_sym),
            "expected {wmma_sym} to be filtered on non-WMMA gfx1250+"
        );
    }
    for wave32_sym in [
        "cvt_f32_to_f16_vec4",
        "quantize_f32_to_q8_1_w32",
        "quantize_f32_to_q8_1_sums_w32",
        "gemv_q4k_direct_q8_1_sums_b1_sdot4_w32",
        "gemv_q6k_soa_q8_1_b1_sdot4_w32",
        "moe_stage1_u3_u2_sdot4_w32",
        "moe_supertile_build_kernel",
        "pack_f32_to_bf16_u32_fast",
    ] {
        assert!(
            !is_rdna_wmma_kernel_name(wave32_sym),
            "expected non-WMMA Wave32 kernel {wave32_sym} to remain available on gfx1250+"
        );
    }
}

#[test]
fn hip_arch_capabilities_distinguishes_rdna3_rdna4_cdna3_cdna4() {
    let g1151 = HipArchCapabilities::from_gfx_arch("gfx1151").expect("gfx1151");
    assert!(g1151.is_gfx11 && g1151.supports_wmma_f16 && g1151.supports_wmma_i8);
    assert!(!g1151.supports_native_fp8_wmma && !g1151.is_cdna());
    assert_eq!(g1151.wave_size, 32);

    let g1201 = HipArchCapabilities::from_gfx_arch("gfx1201").expect("gfx1201");
    assert!(g1201.is_gfx12_wmma && g1201.supports_native_fp8_wmma);
    assert!(g1201.supports_async_ds_barrier && !g1201.is_cdna());
    assert_eq!(g1201.wave_size, 32);

    let g942 = HipArchCapabilities::from_gfx_arch("gfx942").expect("gfx942");
    assert!(g942.is_cdna3 && g942.supports_mfma_f16 && !g942.supports_mxfp4_mfma);
    assert!(!g942.is_rdna_wmma());
    assert_eq!(g942.wave_size, 64);

    let g950 = HipArchCapabilities::from_gfx_arch("gfx950").expect("gfx950");
    assert!(g950.is_cdna4 && g950.supports_mxfp4_mfma && g950.supports_mxfp6_mfma);
    assert!(!g950.is_rdna_wmma());
    assert_eq!(g950.wave_size, 64);

    assert!(HipArchCapabilities::from_gfx_arch("gfx1030").is_none());
}
