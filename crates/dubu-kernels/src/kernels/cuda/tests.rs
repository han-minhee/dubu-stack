use super::*;
use crate::kernels::backend::{BackendPreference, Device};
use crate::kernels::gemm::{gemm_bf16_packed, gemm_q4k_direct};
use crate::kernels::gemv::{gemv_q4k_direct, gemv_q4k_soa, gemv_q6k_soa, quantize_f32_to_q8_1};
use crate::kernels::moe::quantize_f32_to_q8_1_sums;
use crate::kernels::quant::{
    fwht_rows_block32_q8_1_blocksum, gemv_uprog24_full_q8_1_blocksum_dp4a,
};
use dubu_core::core::quant::{
    dequantize_f8_e4m3_byte, quantize_q4_k_row, quantize_q6_k_row, quantize_q8_0_row,
};
use dubu_core::core::repack::{repack_q4_k, repack_q6_k, repack_q8_0};
use dubu_core::core::rowquad::quantize_uprog24;
use half::bf16;

#[test]
fn cuda_sm_parser_and_capabilities_scale_through_blackwell_and_sm130_plus() {
    assert_eq!(parse_cuda_sm_version("ptx_sm75"), Some(75));
    assert_eq!(parse_cuda_sm_version("ptx_sm80"), Some(80));
    assert_eq!(parse_cuda_sm_version("ptx_sm89"), Some(89));
    assert_eq!(parse_cuda_sm_version("sm_90a"), Some(90));
    assert_eq!(parse_cuda_sm_version("ptx_sm100"), Some(100));
    assert_eq!(parse_cuda_sm_version("ptx_sm120"), Some(120));
    assert_eq!(parse_cuda_sm_version("sm_121a"), Some(121));
    assert_eq!(parse_cuda_sm_version("ptx_sm130"), Some(130));
    assert_eq!(parse_cuda_sm_version("ptx_sm140"), Some(140));
    assert_eq!(parse_cuda_sm_version("spirv_adreno"), None);

    // Turing T4 (sm_75): no cp.async, no BF16 WMMA, no FP8.
    let t4 = CudaCapabilities::from_sm(75, 65_536, false, true, false, false);
    assert!(!t4.has_cp_async);
    assert!(!t4.has_bf16_wmma);
    assert!(!t4.has_fp8_tensor_core);
    let t4_cfg = t4.select_wmma_tile(128, 4096, 4096, false);
    assert!(!t4_cfg.use_cp_async);
    assert!(!t4_cfg.use_bf16);
    assert_eq!(t4_cfg.stages, 1);

    // Ampere A100 (sm_80, 164 KiB SMEM): 64x64x64 cp.async at B=128 (high SM saturation),
    // promoting to 128x128x32 at B=256.
    let a100 = CudaCapabilities::from_sm(80, 167_936, false, true, true, true);
    assert!(a100.has_cp_async && a100.has_bf16_wmma && !a100.has_fp8_tensor_core);
    let a100_128 = a100.select_wmma_tile(128, 4096, 4096, false);
    assert!(a100_128.use_cp_async && a100_128.use_bf16);
    assert_eq!(
        (a100_128.tile_m, a100_128.tile_n, a100_128.tile_k),
        (64, 64, 64)
    );
    let a100_big = a100.select_wmma_tile(256, 4096, 4096, false);
    assert_eq!(
        (a100_big.tile_m, a100_big.tile_n, a100_big.tile_k),
        (128, 128, 32)
    );
    assert_eq!(a100_big.smem_stride_elems, 40);

    // Ada L4 / L40S / RTX 4090 (sm_89, 100 KiB SMEM): 64x64x64 at B<=128 (saturates all 58 SMs),
    // 128x128x64 at B>=256 (opt-in 100 KiB SMEM).
    let l4 = CudaCapabilities::from_sm(89, 101_376, false, true, true, true);
    assert!(l4.has_cp_async && l4.has_bf16_wmma && l4.has_fp8_tensor_core && !l4.has_tma);
    let l4_small = l4.select_wmma_tile(64, 4096, 4096, false);
    assert_eq!(
        (l4_small.tile_m, l4_small.tile_n, l4_small.tile_k),
        (64, 64, 64)
    );
    assert_eq!(l4_small.smem_stride_elems, 72);
    assert!(l4_small.smem_bytes <= 49_152);
    let l4_big = l4.select_wmma_tile(256, 4096, 4096, false);
    assert_eq!(
        (l4_big.tile_m, l4_big.tile_n, l4_big.tile_k),
        (128, 128, 64)
    );
    assert!(l4_big.smem_bytes <= l4.max_shared_mem_bytes);
    let l4_fp8 = l4.select_wmma_tile(128, 4096, 4096, true);
    assert!(
        l4_fp8.use_cp_async
            && l4_fp8.use_fp8_weights
            && l4_fp8.tile_m == 64
            && l4_fp8.tile_n == 64
            && l4_fp8.tile_k == 64
            && l4_fp8.smem_bytes <= 49_152
    );

    // Hopper H100 (sm_90, 228 KiB SMEM): 64x64x64 at B=96, 128x128x64 at B=256.
    let h100 = CudaCapabilities::from_sm(90, 232_448, false, true, true, true);
    assert!(h100.has_tma && !h100.has_blackwell_plus);
    let h100_256 = h100.select_wmma_tile(256, 4096, 4096, false);
    assert_eq!((h100_256.tile_m, h100_256.tile_k), (128, 64));

    // Blackwell DGX Spark GB10 (sm_121, UMA, 100 KiB SMEM): promotes 128x128 at batch=96 on wide rows.
    // Crucially keeps tcgen05=false and tmem=0 (uses mma.sync NVFP4/MXFP4, NOT datacenter tcgen05).
    let gb10 = CudaCapabilities::from_sm(121, 101_376, true, true, true, true);
    assert!(gb10.has_blackwell_plus && !gb10.has_future_sm130_plus);
    assert!(gb10.supports_nvfp4_mma && gb10.supports_mxfp4_mma);
    assert!(!gb10.supports_tcgen05 && gb10.tmem_bytes_per_sm == 0);
    assert_eq!(gb10.fp4_path(), CudaFp4Path::MmaSyncBlockScaled);
    assert_eq!(
        gb10.preferred_low_bit_format(true, false, false),
        CudaLowBitFormat::Nvfp4
    );
    let gb10_96 = gb10.select_wmma_tile(96, 4096, 4096, false);
    assert_eq!((gb10_96.tile_m, gb10_96.tile_k), (128, 64));

    // Blackwell B200/B300 (sm_100/103), GB20x (sm_120), & future Rubin+ (sm_130, sm_140):
    // orthogonal datacenter tcgen05/TMEM vs workstation mma.sync FP4 without name allowlists.
    for sm in [100u32, 103, 120, 130, 140] {
        let cap = CudaCapabilities::from_sm(sm, 232_448, false, true, true, true);
        assert!(
            cap.has_cp_async
                && cap.has_bf16_wmma
                && cap.has_fp8_tensor_core
                && cap.has_blackwell_plus
                && cap.supports_nvfp4_mma
                && cap.supports_mxfp4_mma
        );
        assert_eq!(cap.has_future_sm130_plus, sm >= 130);
        let expect_tcgen05 = sm != 120;
        assert_eq!(cap.supports_tcgen05, expect_tcgen05, "sm={sm}");
        assert_eq!(
            cap.tmem_bytes_per_sm,
            if expect_tcgen05 { 512 * 1024 } else { 0 },
            "sm={sm}"
        );
        assert_eq!(
            cap.fp4_path(),
            if expect_tcgen05 {
                CudaFp4Path::Tcgen05Tmem
            } else {
                CudaFp4Path::MmaSyncBlockScaled
            }
        );
        let cfg = cap.select_wmma_tile(256, 4096, 4096, true);
        assert!(cfg.use_cp_async && cfg.use_bf16 && cfg.tile_k == 64);
        assert!(cfg.smem_stride_elems % 8 == 0);
        assert!(cfg.smem_bytes <= cap.max_shared_mem_bytes);
    }
    assert!(!h100.supports_nvfp4_mma && !h100.supports_mxfp4_mma && !h100.supports_tcgen05);
    assert_eq!(h100.tmem_bytes_per_sm, 0);
    assert_eq!(h100.fp4_path(), CudaFp4Path::Unsupported);
    assert_eq!(
        h100.preferred_low_bit_format(true, false, true),
        CudaLowBitFormat::Fp8E4M3
    );

    // Tight 48 KiB SMEM budget cleanly selects 64x64x64 double-buffered cp.async (40 KiB <= 48 KiB).
    let tight = CudaCapabilities::from_sm(89, 49_152, false, true, true, true);
    let tight_cfg = tight.select_wmma_tile(128, 4096, 4096, false);
    assert_eq!(
        (tight_cfg.tile_m, tight_cfg.tile_n, tight_cfg.tile_k),
        (64, 64, 64)
    );
    assert!(tight_cfg.use_cp_async && tight_cfg.smem_bytes <= 49_152);
}

#[test]
fn cuda_graph_decode_policy_covers_standard_gemma4_and_moe() {
    let cuda_on = graph::resolve_cuda_graph_policy("cuda", true, None, None, None);
    assert!(cuda_on.standard_full);
    assert!(cuda_on.gemma4_dense_ffn);
    assert!(cuda_on.gemma4_attn_post);
    assert!(cuda_on.gemma4_moe_ffn);
    assert!(cuda_on.minimax_moe_ffn);
    assert_eq!(cuda_on.max_batched_decode_graph_batch, CUDA_DP4A_MAX_BATCH);

    // Env overrides cleanly disable individual model families and tune batch bucket ceiling.
    let cuda_off = graph::resolve_cuda_graph_policy("cuda", true, Some("0"), Some("0"), Some("0"));
    assert!(!cuda_off.standard_full);
    assert!(!cuda_off.gemma4_dense_ffn);
    assert!(!cuda_off.gemma4_attn_post);
    assert!(!cuda_off.gemma4_moe_ffn);
    assert!(!cuda_off.minimax_moe_ffn);
    assert_eq!(cuda_off.max_batched_decode_graph_batch, 0);

    let cuda_b32 =
        graph::resolve_cuda_graph_policy_with_batch("cuda", true, None, None, None, Some("32"));
    assert_eq!(cuda_b32.max_batched_decode_graph_batch, 32);
    assert_eq!(cuda_graph_decode_bucket(0, 16), None);
    assert_eq!(cuda_graph_decode_bucket(1, 16), Some(1));
    assert_eq!(cuda_graph_decode_bucket(2, 16), Some(4));
    assert_eq!(cuda_graph_decode_bucket(4, 16), Some(4));
    assert_eq!(cuda_graph_decode_bucket(5, 16), Some(8));
    assert_eq!(cuda_graph_decode_bucket(8, 16), Some(8));
    assert_eq!(cuda_graph_decode_bucket(9, 16), Some(16));
    assert_eq!(cuda_graph_decode_bucket(16, 16), Some(16));
    assert_eq!(cuda_graph_decode_bucket(17, 16), None);
    assert_eq!(cuda_graph_decode_bucket(17, 32), Some(32));

    // Non-CUDA HIP preserves existing standard + gemma4 dense defaults without enabling CUDA-only hooks.
    let hip = graph::resolve_cuda_graph_policy("rocm-hip", true, None, None, None);
    assert!(hip.standard_full);
    assert!(hip.gemma4_dense_ffn);
    assert!(!hip.gemma4_attn_post);
    assert!(!hip.gemma4_moe_ffn);
    assert!(!hip.minimax_moe_ffn);
    assert_eq!(hip.max_batched_decode_graph_batch, 0);

    // Backends without graph capture keep every flag off.
    let metal = graph::resolve_cuda_graph_policy("metal-native", false, Some("1"), None, None);
    assert!(!metal.standard_full && !metal.gemma4_dense_ffn && !metal.minimax_moe_ffn);
}

fn silu_ref(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn geglu_ref(g: f32, u: f32) -> f32 {
    let inner = 0.797_884_6_f32 * (g + 0.044715f32 * g * g * g);
    0.5f32 * g * (1.0f32 + inner.tanh()) * u
}

fn try_cuda_device() -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    // All CUDA unit tests share the process-wide cached CubeCL stream (`StreamId::current()`).
    // Serialize GPU tests so parallel `cargo test` threads cannot invalidate an active
    // `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` graph capture via `read_f32`/`create_f32`/`sync`.
    static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = CUDA_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::init(BackendPreference::Cuda) {
        Ok(dev) if dev.profile.backend_name == "cuda" => Some((dev, guard)),
        Ok(dev) => {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!(
                    "DUBU_REQUIRE_GPU_TESTS=1 but Device::init(Cuda) returned backend={}",
                    dev.profile.backend_name
                );
            }
            None
        }
        Err(err) => {
            if std::env::var("DUBU_REQUIRE_GPU_TESTS").as_deref() == Ok("1") {
                panic!("DUBU_REQUIRE_GPU_TESTS=1 but CUDA device init failed: {err}");
            }
            None
        }
    }
}

#[test]
fn cuda_fused_dp4a_q4k_q6k_uprog24_gate_up_act_parity() {
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        eprintln!("skipping cuda_fused_dp4a_q4k_q6k_uprog24_gate_up_act_parity (no CUDA device)");
        return;
    };
    let rows = 256usize;
    let cols = 512usize;
    let x_host: Vec<f32> = (0..cols)
        .map(|c| (c as f32 * 0.137).sin() * 0.8 + (c as f32 * 0.041).cos() * 0.3)
        .collect();
    let g_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 17 + 3) % 97) as f32 - 48.0) * 0.015)
        .collect();
    let u_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 11) % 89) as f32 - 44.0) * 0.015)
        .collect();

    let gx = dev.create_f32(&x_host);
    let x_q8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let x_q8_sc = dev.empty_f32(cols / 32);
    let x_q8_sums = dev.empty_u32(cols / 32);
    quantize_f32_to_q8_1_sums(&dev, &gx, &x_q8_qs, &x_q8_sc, &x_q8_sums, cols);

    // 1. Q4_K Direct fused gate_up (SwiGLU + GeGLU) vs separate gemv_q4k_direct_q8_1_sums_b1.
    let mut g_q4k_raw = Vec::with_capacity(rows * (cols / 256) * 144);
    let mut u_q4k_raw = Vec::with_capacity(rows * (cols / 256) * 144);
    for r in 0..rows {
        g_q4k_raw.extend_from_slice(&quantize_q4_k_row(&g_f32[r * cols..(r + 1) * cols]).unwrap());
        u_q4k_raw.extend_from_slice(&quantize_q4_k_row(&u_f32[r * cols..(r + 1) * cols]).unwrap());
    }
    let g_raw_gpu = dev.create_u32_from_bytes(&g_q4k_raw);
    let u_raw_gpu = dev.create_u32_from_bytes(&u_q4k_raw);
    let ref_g = dev.empty_f32(rows);
    let ref_u = dev.empty_f32(rows);
    crate::kernels::gemv::gemv_q4k_direct_q8_1_sums_b1(
        &dev, &g_raw_gpu, &x_q8_qs, &x_q8_sc, &x_q8_sums, &ref_g, rows, cols,
    );
    crate::kernels::gemv::gemv_q4k_direct_q8_1_sums_b1(
        &dev, &u_raw_gpu, &x_q8_qs, &x_q8_sc, &x_q8_sums, &ref_u, rows, cols,
    );
    let rg = dev.read_f32(&ref_g).unwrap();
    let ru = dev.read_f32(&ref_u).unwrap();

    for act in [CudaFusedAct::SwiGlu, CudaFusedAct::GeGlu] {
        let out = dev.empty_f32(rows);
        assert!(try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
            &dev, &g_raw_gpu, &u_raw_gpu, &x_q8_qs, &x_q8_sc, &x_q8_sums, &out, rows, cols, act,
        ));
        let got = dev.read_f32(&out).unwrap();
        let max_err = got
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let exp = if act.is_swiglu() {
                    silu_ref(rg[i]) * ru[i]
                } else {
                    geglu_ref(rg[i], ru[i])
                };
                (v - exp).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CUDA Q4KDirect fused {act:?} mismatch: max_err={max_err}"
        );
    }

    // 1b. Q4_K SoA fused gate_up (SwiGLU + GeGLU) vs separate gemv_q4k_soa_q8_1_b1.
    let g_q4s = repack_q4_k(&g_q4k_raw, rows, cols).unwrap();
    let u_q4s = repack_q4_k(&u_q4k_raw, rows, cols).unwrap();
    let g_qs_g = dev.create_u32(&g_q4s.qs);
    let g_sm_g = dev.create_u32(&g_q4s.scales_mins);
    let u_qs_g = dev.create_u32(&u_q4s.qs);
    let u_sm_g = dev.create_u32(&u_q4s.scales_mins);
    quantize_f32_to_q8_1(&dev, &gx, &x_q8_qs, &x_q8_sc, 1, cols);
    crate::kernels::gemv::gemv_q4k_soa_q8_1_b1(
        &dev, &g_qs_g, &g_sm_g, &x_q8_qs, &x_q8_sc, &ref_g, rows, cols,
    );
    crate::kernels::gemv::gemv_q4k_soa_q8_1_b1(
        &dev, &u_qs_g, &u_sm_g, &x_q8_qs, &x_q8_sc, &ref_u, rows, cols,
    );
    let rg4s = dev.read_f32(&ref_g).unwrap();
    let ru4s = dev.read_f32(&ref_u).unwrap();
    for act in [CudaFusedAct::SwiGlu, CudaFusedAct::GeGlu] {
        let out = dev.empty_f32(rows);
        assert!(try_gemv_q4k_soa_q8_1_gate_up_act_b1_cuda(
            &dev, &g_qs_g, &g_sm_g, &u_qs_g, &u_sm_g, &x_q8_qs, &x_q8_sc, &out, rows, cols, act,
        ));
        let got = dev.read_f32(&out).unwrap();
        let max_err = got
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let exp = if act.is_swiglu() {
                    silu_ref(rg4s[i]) * ru4s[i]
                } else {
                    geglu_ref(rg4s[i], ru4s[i])
                };
                (v - exp).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CUDA Q4KSoA fused {act:?} mismatch: max_err={max_err}"
        );
    }

    // 2. Q6_K SoA fused gate_up (SwiGLU + GeGLU) vs separate gemv_q6k_soa_q8_1_b1.
    let mut g_q6k_raw = Vec::with_capacity(rows * (cols / 256) * 210);
    let mut u_q6k_raw = Vec::with_capacity(rows * (cols / 256) * 210);
    for r in 0..rows {
        g_q6k_raw.extend_from_slice(&quantize_q6_k_row(&g_f32[r * cols..(r + 1) * cols]).unwrap());
        u_q6k_raw.extend_from_slice(&quantize_q6_k_row(&u_f32[r * cols..(r + 1) * cols]).unwrap());
    }
    let g_q6 = repack_q6_k(&g_q6k_raw, rows, cols).unwrap();
    let u_q6 = repack_q6_k(&u_q6k_raw, rows, cols).unwrap();
    let g_ql_g = dev.create_u32(&g_q6.ql);
    let g_qh_g = dev.create_u32(&g_q6.qh);
    let g_sc_g = dev.create_u32(&g_q6.scales);
    let u_ql_g = dev.create_u32(&u_q6.ql);
    let u_qh_g = dev.create_u32(&u_q6.qh);
    let u_sc_g = dev.create_u32(&u_q6.scales);
    quantize_f32_to_q8_1(&dev, &gx, &x_q8_qs, &x_q8_sc, 1, cols);
    crate::kernels::gemv::gemv_q6k_soa_q8_1_b1(
        &dev, &g_ql_g, &g_qh_g, &g_sc_g, &x_q8_qs, &x_q8_sc, &ref_g, rows, cols,
    );
    crate::kernels::gemv::gemv_q6k_soa_q8_1_b1(
        &dev, &u_ql_g, &u_qh_g, &u_sc_g, &x_q8_qs, &x_q8_sc, &ref_u, rows, cols,
    );
    let rg6 = dev.read_f32(&ref_g).unwrap();
    let ru6 = dev.read_f32(&ref_u).unwrap();
    for act in [CudaFusedAct::SwiGlu, CudaFusedAct::GeGlu] {
        let out = dev.empty_f32(rows);
        assert!(try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
            &dev, &g_ql_g, &g_qh_g, &g_sc_g, &u_ql_g, &u_qh_g, &u_sc_g, &x_q8_qs, &x_q8_sc, &out,
            rows, cols, act,
        ));
        let got = dev.read_f32(&out).unwrap();
        let max_err = got
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let exp = if act.is_swiglu() {
                    silu_ref(rg6[i]) * ru6[i]
                } else {
                    geglu_ref(rg6[i], ru6[i])
                };
                (v - exp).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CUDA Q6KSoA fused {act:?} mismatch: max_err={max_err}"
        );
    }

    // 3. UProg24 fused gate_up (SwiGLU + GeGLU) vs separate gemv_uprog24_full_q8_1_blocksum_dp4a.
    let g_up = quantize_uprog24(&g_f32, rows, cols).unwrap();
    let u_up = quantize_uprog24(&u_f32, rows, cols).unwrap();
    let g_hi_g = dev.create_u32(&g_up.plane_hi);
    let g_lo_g = dev.create_u32(&g_up.plane_lo);
    let g_usc_g = dev.create_u32(&g_up.scales);
    let u_hi_g = dev.create_u32(&u_up.plane_hi);
    let u_lo_g = dev.create_u32(&u_up.plane_lo);
    let u_usc_g = dev.create_u32(&u_up.scales);
    fwht_rows_block32_q8_1_blocksum(&dev, &gx, &x_q8_qs, &x_q8_sc, &x_q8_sums, cols);
    gemv_uprog24_full_q8_1_blocksum_dp4a(
        &dev, &g_hi_g, &g_lo_g, &g_usc_g, &x_q8_qs, &x_q8_sc, &x_q8_sums, &ref_g, rows, cols,
    );
    gemv_uprog24_full_q8_1_blocksum_dp4a(
        &dev, &u_hi_g, &u_lo_g, &u_usc_g, &x_q8_qs, &x_q8_sc, &x_q8_sums, &ref_u, rows, cols,
    );
    let rgu = dev.read_f32(&ref_g).unwrap();
    let ruu = dev.read_f32(&ref_u).unwrap();
    for act in [CudaFusedAct::SwiGlu, CudaFusedAct::GeGlu] {
        let out = dev.empty_f32(rows);
        assert!(try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
            &dev, &g_hi_g, &g_lo_g, &g_usc_g, &u_hi_g, &u_lo_g, &u_usc_g, &x_q8_qs, &x_q8_sc,
            &x_q8_sums, &out, rows, cols, act,
        ));
        let got = dev.read_f32(&out).unwrap();
        let max_err = got
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let exp = if act.is_swiglu() {
                    silu_ref(rgu[i]) * ruu[i]
                } else {
                    geglu_ref(rgu[i], ruu[i])
                };
                (v - exp).abs()
            })
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CUDA UProg24 fused {act:?} mismatch: max_err={max_err}"
        );
    }
}

#[test]
fn cuda_cp_async_bf16_and_fp8_wmma_parity() {
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        eprintln!("skipping cuda_cp_async_bf16_and_fp8_wmma_parity (no CUDA device)");
        return;
    };
    let Some(caps) = CudaCapabilities::from_device(&dev) else {
        return;
    };
    if !caps.has_bf16_wmma {
        eprintln!("skipping BF16/FP8 WMMA test on sm_{}", caps.sm_version);
        return;
    }

    // Test BF16 WMMA prefill (`cp.async` on `sm_90+`, vectorized `BK=64` on `sm_80`/`sm_89`)
    // across both `64x64` (`batch=128`) and `128x128` (`batch=256`) tile regimes.
    for batch in [128usize, 256usize] {
        let rows = 256usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 13 + 5) % 41) as f32 - 20.0) * 0.04)
            .collect();
        let w_bf16: Vec<bf16> = (0..rows * cols)
            .map(|i| bf16::from_f32((((i * 23 + 7) % 37) as f32 - 18.0) * 0.04))
            .collect();
        let w_packed: Vec<u32> = w_bf16
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0].to_bits() as u32) | ((c[1].to_bits() as u32) << 16))
            .collect();
        let gx = dev.create_f32(&x);
        let gw = dev.create_u32(&w_packed);
        let gout = dev.empty_f32(batch * rows);
        assert!(try_gemm_bf16_cp_async_wmma_cuda(
            &dev, &gw, &gx, &gout, batch, rows, cols
        ));
        let got = dev.read_f32(&gout).unwrap();
        let mut max_err = 0.0f32;
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_bf16[r * cols + c].to_f32() * bf16::from_f32(x[b * cols + c]).to_f32();
                }
                max_err = max_err.max((got[b * rows + r] - acc).abs());
            }
        }
        assert!(
            max_err < 2e-2,
            "CUDA BF16 WMMA mismatch (batch={batch}): max_err={max_err}"
        );

        // Also check gemm_bf16_packed entry point routes cleanly on CUDA.
        let gout2 = dev.empty_f32(batch * rows);
        gemm_bf16_packed(&dev, &gw, &gx, &gout2, batch, rows, cols);
        let got2 = dev.read_f32(&gout2).unwrap();
        let diff = got
            .iter()
            .zip(got2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "gemm_bf16_packed dispatch diff={diff}");
    }

    // FP8 (OCP E4M3FN) WMMA parity across both `64x64` (`batch=128`) and `128x128` (`batch=256`).
    for batch in [128usize, 256usize] {
        let rows = 256usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.05)
            .collect();
        let fp8_bytes: Vec<u8> = (0..rows * cols)
            .map(|i| {
                let sign = ((i % 2) as u8) << 7;
                let mag = ((i * 7 + 1) % 64) as u8;
                sign | mag
            })
            .collect();
        let w_fp8_u32: Vec<u32> = fp8_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let row_scales: Vec<f32> = (0..rows).map(|r| 0.5 + (r % 7) as f32 * 0.15).collect();
        let gx = dev.create_f32(&x);
        let gw_fp8 = dev.create_u32(&w_fp8_u32);
        let gsc = dev.create_f32(&row_scales);
        let gout = dev.empty_f32(batch * rows);
        assert!(gemm_f8_e4m3_cp_async_wmma_cuda(
            &dev,
            &gw_fp8,
            Some(&gsc),
            &gx,
            &gout,
            batch,
            rows,
            cols,
        ));
        let got = dev.read_f32(&gout).unwrap();
        let mut max_err = 0.0f32;
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    let wf = dequantize_f8_e4m3_byte(fp8_bytes[r * cols + c]);
                    acc += wf * half::f16::from_f32(x[b * cols + c]).to_f32();
                }
                let exp = acc * row_scales[r];
                max_err = max_err.max((got[b * rows + r] - exp).abs());
            }
        }
        assert!(
            max_err < 2e-2,
            "CUDA FP8 E4M3 WMMA mismatch (batch={batch}): max_err={max_err}"
        );
    }

    let batch = 128usize;
    let rows = 256usize;
    let cols = 256usize;
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| (((i * 11 + 3) % 31) as f32 - 15.0) * 0.05)
        .collect();
    let gx = dev.create_f32(&x);

    // Q8_0 SoA cp.async double-buffered BF16 WMMA parity when hardware cp.async is active.
    if caps.has_cp_async {
        let mut w_q8_raw = Vec::with_capacity(rows * (cols / 32) * 34);
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 9) % 53) as f32 - 26.0) * 0.03)
            .collect();
        for r in 0..rows {
            w_q8_raw
                .extend_from_slice(&quantize_q8_0_row(&w_f32[r * cols..(r + 1) * cols]).unwrap());
        }
        let rep_q8 = repack_q8_0(&w_q8_raw, rows, cols).unwrap();
        let gqs = dev.create_u32(&rep_q8.qs);
        let gqsc = dev.create_u32(&rep_q8.scales);
        let gout_q8 = dev.empty_f32(batch * rows);
        assert!(try_gemm_q8_0_cp_async_wmma_cuda(
            &dev,
            &gqs,
            &gqsc,
            &gx,
            &gout_q8,
            batch,
            rows,
            cols,
            cols / 4,
            rep_q8.scales_per_row_u32,
            1.0,
            1.0,
        ));
        let got_q8 = dev.read_f32(&gout_q8).unwrap();
        let mut q8_max_err = 0.0f32;
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += w_f32[r * cols + c] * x[b * cols + c];
                }
                q8_max_err = q8_max_err.max((got_q8[b * rows + r] - acc).abs());
            }
        }
        assert!(
            q8_max_err < 0.25,
            "CUDA cp.async Q8_0 WMMA mismatch: max_err={q8_max_err}"
        );
    }
}

#[test]
fn cuda_graph_capture_and_replay_fused_dp4a_decode_parity() {
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        eprintln!(
            "skipping cuda_graph_capture_and_replay_fused_dp4a_decode_parity (no CUDA device)"
        );
        return;
    };
    if !dev.supports_graph_capture() {
        return;
    }
    let rows = 256usize;
    let cols = 512usize;
    let g_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 19 + 5) % 83) as f32 - 41.0) * 0.015)
        .collect();
    let u_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 31 + 7) % 79) as f32 - 39.0) * 0.015)
        .collect();
    let g_up = quantize_uprog24(&g_f32, rows, cols).unwrap();
    let u_up = quantize_uprog24(&u_f32, rows, cols).unwrap();
    let g_hi_g = dev.create_u32(&g_up.plane_hi);
    let g_lo_g = dev.create_u32(&g_up.plane_lo);
    let g_sc_g = dev.create_u32(&g_up.scales);
    let u_hi_g = dev.create_u32(&u_up.plane_hi);
    let u_lo_g = dev.create_u32(&u_up.plane_lo);
    let u_sc_g = dev.create_u32(&u_up.scales);

    let x_buf = dev.empty_f32(cols);
    let x_q8_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
    let x_q8_sc = dev.empty_f32(cols / 32);
    let x_q8_sums = dev.empty_u32(cols / 32);
    let out_buf = dev.empty_f32(rows);

    let run_step = || {
        fwht_rows_block32_q8_1_blocksum(&dev, &x_buf, &x_q8_qs, &x_q8_sc, &x_q8_sums, cols);
        assert!(try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
            &dev,
            &g_hi_g,
            &g_lo_g,
            &g_sc_g,
            &u_hi_g,
            &u_lo_g,
            &u_sc_g,
            &x_q8_qs,
            &x_q8_sc,
            &x_q8_sums,
            &out_buf,
            rows,
            cols,
            CudaFusedAct::GeGlu,
        ));
    };

    // Warmup directly.
    let x0: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
    dev.write_f32_inplace(&x_buf, &x0);
    run_step();
    let expected0 = dev.read_f32(&out_buf).unwrap();

    // Capture graph (drain prior staging/warmup work cleanly before preparing).
    let _guard = dev.lock_graph_capture();
    dev.sync().expect("pre-capture sync");
    dev.graph_prepare().expect("graph_prepare");
    for iter in 0..4 {
        if iter > 0 {
            dev.graph_start_run().expect("graph_start_run");
        }
        run_step();
        if dev.graph_end_run().expect("graph_end_run") {
            break;
        }
    }
    dev.start_capture().expect("start_capture");
    run_step();
    let graph = dev.stop_capture().expect("stop_capture");

    // Replay with x0 and with a refreshed x1 in place — zero new launches.
    dev.write_f32_inplace(&x_buf, &x0);
    unsafe { graph.replay() }.expect("replay x0");
    let got0 = dev.read_f32(&out_buf).unwrap();
    assert_eq!(got0, expected0, "CUDA Graph replay must be bit-identical");

    let x1: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.23).cos() * 1.3).collect();
    dev.write_f32_inplace(&x_buf, &x1);
    unsafe { graph.replay() }.expect("replay x1");
    let got1 = dev.read_f32(&out_buf).unwrap();
    drop(graph);

    dev.write_f32_inplace(&x_buf, &x1);
    run_step();
    let expected1 = dev.read_f32(&out_buf).unwrap();
    assert_eq!(got1, expected1, "CUDA Graph inplace refresh mismatch");
}

fn bench_median_ms(dev: &Device, iters: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let _ = dev.sync();
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = std::time::Instant::now();
        f();
        let _ = dev.sync();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

#[test]
fn cuda_peak_a_b_microbench() {
    if std::env::var("DUBU_CUDA_BENCH").ok().as_deref() != Some("1") {
        return;
    }
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        return;
    };

    // 1. Decode B=1 Fused Warp32 DP4A gate_up_act vs Unfused at Gemma4/Llama MLP [14336 x 4096].
    let rows = 14336usize;
    let cols = 4096usize;
    let gx = dev.zeros_f32(cols);
    let x_q8_qs = dev.zeros_u32((cols / 4).next_multiple_of(4));
    let x_q8_sc = dev.zeros_f32(cols / 32);
    let x_q8_sums = dev.zeros_u32(cols / 32);
    let out_g = dev.empty_f32(rows);
    let out_u = dev.empty_f32(rows);
    let out_f = dev.empty_f32(rows);

    // Q4KDirect [14336 x 4096]: 144 B per 256 weights = 36 u32 per 256 weights.
    let q4d_words = rows * (cols / 256) * 36;
    let g_q4d = dev.zeros_u32(q4d_words);
    let u_q4d = dev.zeros_u32(q4d_words);
    let q4d_bytes = (q4d_words * 4 * 2) as f64;
    let ms_q4d_unfused = bench_median_ms(&dev, 15, || {
        crate::kernels::gemv::gemv_q4k_direct_q8_1_sums_b1(
            &dev, &g_q4d, &x_q8_qs, &x_q8_sc, &x_q8_sums, &out_g, rows, cols,
        );
        crate::kernels::gemv::gemv_q4k_direct_q8_1_sums_b1(
            &dev, &u_q4d, &x_q8_qs, &x_q8_sc, &x_q8_sums, &out_u, rows, cols,
        );
        crate::kernels::activation::fused_geglu(&dev, &out_g, &out_u, &out_f, rows);
    });
    let ms_q4d_fused = bench_median_ms(&dev, 15, || {
        assert!(try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
            &dev,
            &g_q4d,
            &u_q4d,
            &x_q8_qs,
            &x_q8_sc,
            &x_q8_sums,
            &out_f,
            rows,
            cols,
            CudaFusedAct::GeGlu,
        ));
    });
    eprintln!(
        "CUDA_BENCH Q4KDirect gate_up_geglu [{rows}x{cols}]: unfused={ms_q4d_unfused:.3}ms ({:.1} GB/s) vs fused={ms_q4d_fused:.3}ms ({:.1} GB/s) speedup={:.2}x",
        q4d_bytes / (ms_q4d_unfused * 1e6),
        q4d_bytes / (ms_q4d_fused * 1e6),
        ms_q4d_unfused / ms_q4d_fused
    );

    // Q6KSoA [14336 x 4096]: ql=32 u32, qh=16 u32, sc=8 u32 per 256 weights.
    let q6_blocks = rows * (cols / 256);
    let g_ql = dev.zeros_u32(q6_blocks * 32);
    let g_qh = dev.zeros_u32(q6_blocks * 16);
    let g_q6sc = dev.zeros_u32(q6_blocks * 8);
    let u_ql = dev.zeros_u32(q6_blocks * 32);
    let u_qh = dev.zeros_u32(q6_blocks * 16);
    let u_q6sc = dev.zeros_u32(q6_blocks * 8);
    let q6_bytes = (q6_blocks * (32 + 16 + 8) * 4 * 2) as f64;
    let ms_q6_unfused = bench_median_ms(&dev, 15, || {
        crate::kernels::gemv::gemv_q6k_soa_q8_1_b1(
            &dev, &g_ql, &g_qh, &g_q6sc, &x_q8_qs, &x_q8_sc, &out_g, rows, cols,
        );
        crate::kernels::gemv::gemv_q6k_soa_q8_1_b1(
            &dev, &u_ql, &u_qh, &u_q6sc, &x_q8_qs, &x_q8_sc, &out_u, rows, cols,
        );
        crate::kernels::activation::fused_swiglu(&dev, &out_g, &out_u, &out_f, rows);
    });
    let ms_q6_fused = bench_median_ms(&dev, 15, || {
        assert!(try_gemv_q6k_soa_q8_1_gate_up_act_b1_cuda(
            &dev,
            &g_ql,
            &g_qh,
            &g_q6sc,
            &u_ql,
            &u_qh,
            &u_q6sc,
            &x_q8_qs,
            &x_q8_sc,
            &out_f,
            rows,
            cols,
            CudaFusedAct::SwiGlu,
        ));
    });
    eprintln!(
        "CUDA_BENCH Q6KSoA gate_up_swiglu [{rows}x{cols}]: unfused={ms_q6_unfused:.3}ms ({:.1} GB/s) vs fused={ms_q6_fused:.3}ms ({:.1} GB/s) speedup={:.2}x",
        q6_bytes / (ms_q6_unfused * 1e6),
        q6_bytes / (ms_q6_fused * 1e6),
        ms_q6_unfused / ms_q6_fused
    );

    // UProg24 [14336 x 4096]: hi=2 u32, lo=2 u32 per 32-blk, sc=1 u32 per 4 rows per 32-blk.
    let bpr = cols / 32;
    let g_hi = dev.zeros_u32(rows * bpr * 2);
    let g_lo = dev.zeros_u32(rows * bpr * 2);
    let g_usc = dev.zeros_u32((rows / 4) * bpr);
    let u_hi = dev.zeros_u32(rows * bpr * 2);
    let u_lo = dev.zeros_u32(rows * bpr * 2);
    let u_usc = dev.zeros_u32((rows / 4) * bpr);
    let up_bytes = ((rows * bpr * 4 + (rows / 4) * bpr) * 4 * 2) as f64;
    let ms_up_unfused = bench_median_ms(&dev, 15, || {
        gemv_uprog24_full_q8_1_blocksum_dp4a(
            &dev, &g_hi, &g_lo, &g_usc, &x_q8_qs, &x_q8_sc, &x_q8_sums, &out_g, rows, cols,
        );
        gemv_uprog24_full_q8_1_blocksum_dp4a(
            &dev, &u_hi, &u_lo, &u_usc, &x_q8_qs, &x_q8_sc, &x_q8_sums, &out_u, rows, cols,
        );
        crate::kernels::activation::fused_geglu(&dev, &out_g, &out_u, &out_f, rows);
    });
    let ms_up_fused = bench_median_ms(&dev, 15, || {
        assert!(try_gemv_uprog24_q8_1_gate_up_act_b1_cuda(
            &dev,
            &g_hi,
            &g_lo,
            &g_usc,
            &u_hi,
            &u_lo,
            &u_usc,
            &x_q8_qs,
            &x_q8_sc,
            &x_q8_sums,
            &out_f,
            rows,
            cols,
            CudaFusedAct::GeGlu,
        ));
    });
    eprintln!(
        "CUDA_BENCH UProg24 gate_up_geglu [{rows}x{cols}]: unfused={ms_up_unfused:.3}ms ({:.1} GB/s) vs fused={ms_up_fused:.3}ms ({:.1} GB/s) speedup={:.2}x",
        up_bytes / (ms_up_unfused * 1e6),
        up_bytes / (ms_up_fused * 1e6),
        ms_up_unfused / ms_up_fused
    );

    // 2. Prefill GEMM [B=128 & B=512, M=4096, K=4096] cp.async BF16 + FP8 WMMA.
    if let Some(caps) = CudaCapabilities::from_device(&dev) {
        let cfg128 = caps.select_wmma_tile(128, 4096, 4096, false);
        let cfg512 = caps.select_wmma_tile(512, 4096, 4096, false);
        eprintln!(
            "CUDA_DEVICE name='{}' backend={} sm={} smem={}B cp_async={} tile128={}x{}x{} tile512={}x{}x{}",
            dev.profile.name,
            dev.profile.backend_name,
            caps.sm_version,
            caps.max_shared_mem_bytes,
            caps.has_cp_async,
            cfg128.tile_m,
            cfg128.tile_n,
            cfg128.tile_k,
            cfg512.tile_m,
            cfg512.tile_n,
            cfg512.tile_k,
        );
    }
    let pr = 4096usize;
    let pc = 4096usize;
    let pw_bf16 = dev.zeros_u32(pr * pc / 2);
    let pw_fp8 = dev.zeros_u32(pr * pc / 4);
    for pb in [128usize, 512usize] {
        let flops = 2.0 * (pb as f64) * (pr as f64) * (pc as f64);
        let px = dev.zeros_f32(pb * pc);
        let pout = dev.empty_f32(pb * pr);
        set_cuda_cp_async_test_override(Some(false));
        let ms_bf16_base = bench_median_ms(&dev, 15, || {
            gemm_bf16_packed(&dev, &pw_bf16, &px, &pout, pb, pr, pc);
        });
        set_cuda_cp_async_test_override(None);
        let ms_bf16_opt = bench_median_ms(&dev, 15, || {
            gemm_bf16_packed(&dev, &pw_bf16, &px, &pout, pb, pr, pc);
        });
        let ms_fp8_cp = bench_median_ms(&dev, 15, || {
            assert!(gemm_f8_e4m3_cp_async_wmma_cuda(
                &dev, &pw_fp8, None, &px, &pout, pb, pr, pc,
            ));
        });
        eprintln!(
            "CUDA_BENCH BF16 WMMA [B={pb},{pr}x{pc}]: base={ms_bf16_base:.3}ms ({:.2} TFLOPS) vs active={ms_bf16_opt:.3}ms ({:.2} TFLOPS) speedup={:.2}x | FP8 WMMA={ms_fp8_cp:.3}ms ({:.2} TFLOPS)",
            flops / (ms_bf16_base * 1e9),
            flops / (ms_bf16_opt * 1e9),
            ms_bf16_base / ms_bf16_opt,
            flops / (ms_fp8_cp * 1e9)
        );
    }

    // 3. CUDA Graph 32-layer decode replay vs eager launch overhead (small 256x512 layers).
    let g_rows = 256usize;
    let g_cols = 512usize;
    let gx_s = dev.zeros_f32(g_cols);
    let g_qs = dev.zeros_u32((g_cols / 4).next_multiple_of(4));
    let g_sc = dev.zeros_f32(g_cols / 32);
    let g_sm = dev.zeros_u32(g_cols / 32);
    let g_out = dev.empty_f32(g_rows);
    let g_q4s = dev.zeros_u32(g_rows * (g_cols / 256) * 36);
    let run_32_layers = || {
        for _ in 0..32 {
            quantize_f32_to_q8_1_sums(&dev, &gx_s, &g_qs, &g_sc, &g_sm, g_cols);
            assert!(try_gemv_q4k_direct_q8_1_gate_up_act_b1_cuda(
                &dev,
                &g_q4s,
                &g_q4s,
                &g_qs,
                &g_sc,
                &g_sm,
                &g_out,
                g_rows,
                g_cols,
                CudaFusedAct::GeGlu,
            ));
        }
    };
    let ms_eager = bench_median_ms(&dev, 15, run_32_layers);
    let _guard = dev.lock_graph_capture();
    dev.sync().expect("pre-capture sync");
    dev.graph_prepare().expect("graph_prepare");
    for iter in 0..4 {
        if iter > 0 {
            dev.graph_start_run().expect("graph_start_run");
        }
        run_32_layers();
        if dev.graph_end_run().expect("graph_end_run") {
            break;
        }
    }
    dev.start_capture().expect("start_capture");
    run_32_layers();
    let graph = dev.stop_capture().expect("stop_capture");
    let ms_graph = bench_median_ms(&dev, 15, || {
        unsafe { graph.replay() }.expect("replay");
    });
    drop(graph);
    eprintln!(
        "CUDA_BENCH Graph 32-layer B=1 decode (64 kernels): eager={ms_eager:.3}ms vs graph={ms_graph:.3}ms speedup={:.2}x",
        ms_eager / ms_graph
    );

    // 4. Batched decode A/B [14336x4096]: Q4KDirect (B=4,8,16,32,64) + Q6KSoA (B=4,8,16).
    for bb in [4usize, 8usize, 16usize, 32usize, 64usize] {
        let bx = dev.zeros_f32(bb * cols);
        let bout = dev.empty_f32(bb * rows);
        dp4a_batch::set_cuda_batch_dp4a_test_override(Some(false));
        set_cuda_cp_async_test_override(Some(false));
        let ms_base = bench_median_ms(&dev, 12, || {
            if bb <= 8 {
                gemv_q4k_direct(&dev, &g_q4d, &bx, &bout, rows, cols, bb);
            } else {
                gemm_q4k_direct(&dev, &g_q4d, &bx, &bout, bb, rows, cols);
            }
        });
        dp4a_batch::set_cuda_batch_dp4a_test_override(None);
        set_cuda_cp_async_test_override(None);
        let ms_opt = bench_median_ms(&dev, 12, || {
            if bb <= 8 {
                gemv_q4k_direct(&dev, &g_q4d, &bx, &bout, rows, cols, bb);
            } else {
                gemm_q4k_direct(&dev, &g_q4d, &bx, &bout, bb, rows, cols);
            }
        });
        let w_bytes = (rows * (cols / 256) * 144) as f64;
        eprintln!(
            "CUDA_BENCH Q4KDirect B={bb:2} [{rows}x{cols}]: base={ms_base:.3}ms ({:.1} GB/s) vs opt={ms_opt:.3}ms ({:.1} GB/s) speedup={:.2}x",
            w_bytes / (ms_base * 1e6),
            w_bytes / (ms_opt * 1e6),
            ms_base / ms_opt,
        );
    }
    for bb in [4usize, 8usize, 16usize] {
        let bx = dev.zeros_f32(bb * cols);
        let bout = dev.empty_f32(bb * rows);
        let q6_bytes = (rows * (cols / 256) * (128 + 64 + 32)) as f64;
        let ms_q6_base = if bb <= 8 {
            dp4a_batch::set_cuda_batch_dp4a_test_override(Some(false));
            let t = bench_median_ms(&dev, 12, || {
                gemv_q6k_soa(&dev, &g_ql, &g_qh, &g_q6sc, &bx, &bout, rows, cols, bb);
            });
            dp4a_batch::set_cuda_batch_dp4a_test_override(None);
            t
        } else {
            0.0
        };
        let ms_q6_opt = bench_median_ms(&dev, 12, || {
            assert!(try_gemv_q6k_soa_batch_dp4a_cuda(
                &dev, &g_ql, &g_qh, &g_q6sc, &bx, &bout, rows, cols, bb
            ));
        });
        eprintln!(
            "CUDA_BENCH Q6KSoA    B={bb:2} [{rows}x{cols}]: base={ms_q6_base:.3}ms vs dp4a={ms_q6_opt:.3}ms ({:.1} GB/s){}",
            q6_bytes / (ms_q6_opt * 1e6),
            if ms_q6_base > 0.0 {
                format!(" speedup={:.2}x", ms_q6_base / ms_q6_opt)
            } else {
                String::new()
            }
        );
    }
    let _ = gx;
}

#[test]
fn cuda_batched_dp4a_and_q4k_64x64_wmma_parity() {
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        eprintln!("skipping cuda_batched_dp4a_and_q4k_64x64_wmma_parity (no CUDA device)");
        return;
    };
    let rows = 196usize; // intentionally non-64-aligned to verify tail guards
    let cols = 512usize;

    let w_f32: Vec<f32> = (0..rows * cols)
        .map(|i| (((i * 29 + 11) % 79) as f32 - 39.0) * 0.025)
        .collect();
    let mut raw_q4k = Vec::with_capacity(rows * (cols / 256) * 144);
    let mut raw_q6k = Vec::with_capacity(rows * (cols / 256) * 210);
    for r in 0..rows {
        let row = &w_f32[r * cols..(r + 1) * cols];
        raw_q4k.extend_from_slice(&quantize_q4_k_row(row).unwrap());
        raw_q6k.extend_from_slice(&quantize_q6_k_row(row).unwrap());
    }
    let raw_q4k_u32: Vec<u32> = raw_q4k
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let rep_q4k = repack_q4_k(&raw_q4k, rows, cols).unwrap();
    let rep_q6k = repack_q6_k(&raw_q6k, rows, cols).unwrap();
    let up = quantize_uprog24(&w_f32, rows, cols).unwrap();

    let g_q4_raw = dev.create_u32(&raw_q4k_u32);
    let g_q4_qs = dev.create_u32(&rep_q4k.qs);
    let g_q4_sm = dev.create_u32(&rep_q4k.scales_mins);
    let g_q6_ql = dev.create_u32(&rep_q6k.ql);
    let g_q6_qh = dev.create_u32(&rep_q6k.qh);
    let g_q6_sc = dev.create_u32(&rep_q6k.scales);
    let g_up_hi = dev.create_u32(&up.plane_hi);
    let g_up_lo = dev.create_u32(&up.plane_lo);
    let g_up_sc = dev.create_u32(&up.scales);

    // 1. Batched Warp32 DP4A parity for B = 2, 4, 7, 8, 12, 16 (comparing against B=1 FP32 GEMV ref).
    for batch in [2usize, 4usize, 7usize, 8usize, 12usize, 16usize] {
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 17 + 3) % 61) as f32 - 30.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x);

        // Q4KDirect batched DP4A vs per-row B=1 FP32 ref.
        let out_q4d = dev.empty_f32(batch * rows);
        assert!(try_gemv_q4k_direct_batch_dp4a_cuda(
            &dev, &g_q4_raw, &gx, &out_q4d, rows, cols, batch
        ));
        let got_q4d = dev.read_f32(&out_q4d).unwrap();

        // Q4KSoA batched DP4A.
        let out_q4s = dev.empty_f32(batch * rows);
        assert!(try_gemv_q4k_soa_batch_dp4a_cuda(
            &dev, &g_q4_qs, &g_q4_sm, &gx, &out_q4s, rows, cols, batch
        ));
        let got_q4s = dev.read_f32(&out_q4s).unwrap();

        // Q6KSoA batched DP4A.
        let out_q6s = dev.empty_f32(batch * rows);
        assert!(try_gemv_q6k_soa_batch_dp4a_cuda(
            &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &gx, &out_q6s, rows, cols, batch
        ));
        let got_q6s = dev.read_f32(&out_q6s).unwrap();

        // UProg24 batched DP4A.
        let out_up = dev.empty_f32(batch * rows);
        assert!(try_gemv_uprog24_batch_dp4a_cuda(
            &dev, &g_up_hi, &g_up_lo, &g_up_sc, &gx, &out_up, rows, cols, batch
        ));
        let got_up = dev.read_f32(&out_up).unwrap();

        // Reference via B=1 kernels per token.
        let mut max_q4d = 0.0f32;
        let mut max_q4s = 0.0f32;
        let mut max_q6s = 0.0f32;
        let mut max_up = 0.0f32;
        for b in 0..batch {
            let xb = dev.create_f32(&x[b * cols..(b + 1) * cols]);
            let r_q4d = dev.empty_f32(rows);
            let r_q4s = dev.empty_f32(rows);
            let r_q6s = dev.empty_f32(rows);
            let r_up = dev.empty_f32(rows);
            gemv_q4k_direct(&dev, &g_q4_raw, &xb, &r_q4d, rows, cols, 1);
            gemv_q4k_soa(
                &dev, &g_q4_qs, &g_q4_sm, &xb, &r_q4s, None, rows, cols, 1, 1,
            );
            gemv_q6k_soa(
                &dev, &g_q6_ql, &g_q6_qh, &g_q6_sc, &xb, &r_q6s, rows, cols, 1,
            );
            let x_qs = dev.empty_u32((cols / 4).next_multiple_of(4));
            let x_sc = dev.empty_f32(cols / 32);
            let x_sm = dev.empty_u32(cols / 32);
            quantize_f32_to_q8_1_sums(&dev, &xb, &x_qs, &x_sc, &x_sm, cols);
            gemv_uprog24_full_q8_1_blocksum_dp4a(
                &dev, &g_up_hi, &g_up_lo, &g_up_sc, &x_qs, &x_sc, &x_sm, &r_up, rows, cols,
            );
            let ref_q4d = dev.read_f32(&r_q4d).unwrap();
            let ref_q4s = dev.read_f32(&r_q4s).unwrap();
            let ref_q6s = dev.read_f32(&r_q6s).unwrap();
            let ref_up = dev.read_f32(&r_up).unwrap();
            for r in 0..rows {
                let idx = b * rows + r;
                max_q4d = max_q4d.max((got_q4d[idx] - ref_q4d[r]).abs());
                max_q4s = max_q4s.max((got_q4s[idx] - ref_q4s[r]).abs());
                max_q6s = max_q6s.max((got_q6s[idx] - ref_q6s[r]).abs());
                max_up = max_up.max((got_up[idx] - ref_up[r]).abs());
            }
        }
        assert!(
            max_q4d < 6e-2,
            "CUDA Q4KDirect B={batch} DP4A mismatch: {max_q4d}"
        );
        assert!(
            max_q4s < 6e-2,
            "CUDA Q4KSoA B={batch} DP4A mismatch: {max_q4s}"
        );
        assert!(
            max_q6s < 6e-2,
            "CUDA Q6KSoA B={batch} DP4A mismatch: {max_q6s}"
        );
        assert!(
            max_up < 1e-4,
            "CUDA UProg24 B={batch} DP4A mismatch: {max_up}"
        );
    }

    // 2. Q4KDirect 64x64 BK=64 WMMA parity for B=16 & B=32 (non-64-aligned rows=196).
    let caps = CudaCapabilities::from_device(&dev);
    if caps.is_some_and(|c| c.sm_version >= 80) {
        for batch in [16usize, 32usize] {
            let x: Vec<f32> = (0..batch * cols)
                .map(|i| (((i * 19 + 7) % 53) as f32 - 26.0) * 0.03)
                .collect();
            let gx = dev.create_f32(&x);
            let out_wmma = dev.empty_f32(batch * rows);
            assert!(try_gemm_q4k_direct_wmma_64x64_cuda(
                &dev, &g_q4_raw, &gx, &out_wmma, batch, rows, cols
            ));
            let got = dev.read_f32(&out_wmma).unwrap();
            let mut max_err = 0.0f32;
            for b in [0usize, batch / 2, batch - 1] {
                let xb = dev.create_f32(&x[b * cols..(b + 1) * cols]);
                let r_ref = dev.empty_f32(rows);
                gemv_q4k_direct(&dev, &g_q4_raw, &xb, &r_ref, rows, cols, 1);
                let ref_v = dev.read_f32(&r_ref).unwrap();
                for r in 0..rows {
                    max_err = max_err.max((got[b * rows + r] - ref_v[r]).abs());
                }
            }
            assert!(
                max_err < 6e-2,
                "CUDA Q4KDirect 64x64 WMMA B={batch} mismatch: {max_err}"
            );
        }
    } else {
        eprintln!(
            "skipping Q4KDirect 64x64 WMMA parity on sm_{}",
            caps.map_or(0, |c| c.sm_version)
        );
    }

    // 3. Batched CUDA Graph capture + replay parity (B=4) proving zero steady-state allocations.
    if dev.supports_graph_capture() {
        let batch = 4usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 23 + 5) % 47) as f32 - 23.0) * 0.03)
            .collect();
        let gx = dev.create_f32(&x);
        let out_eager = dev.empty_f32(batch * rows);
        let out_graph = dev.empty_f32(batch * rows);
        assert!(try_gemv_q4k_direct_batch_dp4a_cuda(
            &dev, &g_q4_raw, &gx, &out_eager, rows, cols, batch
        ));
        let ref_v = dev.read_f32(&out_eager).unwrap();

        let _guard = dev.lock_graph_capture();
        dev.sync().expect("pre-capture sync");
        dev.graph_prepare().expect("graph_prepare");
        for iter in 0..4 {
            if iter > 0 {
                dev.graph_start_run().expect("graph_start_run");
            }
            assert!(try_gemv_q4k_direct_batch_dp4a_cuda(
                &dev, &g_q4_raw, &gx, &out_graph, rows, cols, batch
            ));
            if dev.graph_end_run().expect("graph_end_run") {
                break;
            }
        }
        dev.start_capture().expect("start_capture");
        assert!(try_gemv_q4k_direct_batch_dp4a_cuda(
            &dev, &g_q4_raw, &gx, &out_graph, rows, cols, batch
        ));
        let graph = dev.stop_capture().expect("stop_capture");
        unsafe { graph.replay() }.expect("replay");
        let got_v = dev.read_f32(&out_graph).unwrap();
        let diff = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-5, "CUDA batched B=4 Graph replay diff={diff}");
    }
}

#[test]
fn cuda_w8a8_cp_async_wmma_parity() {
    let Some((dev, _cuda_lock)) = try_cuda_device() else {
        eprintln!("skipping cuda_w8a8_cp_async_wmma_parity (no CUDA device)");
        return;
    };
    let Some(caps) = CudaCapabilities::from_device(&dev) else {
        return;
    };
    if !caps.has_bf16_wmma {
        return;
    }
    for batch in [128usize, 256usize] {
        let rows = 256usize;
        let cols = 256usize;
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.05)
            .collect();
        let w_i8: Vec<i8> = (0..rows * cols)
            .map(|i| (((i * 29 + 7) % 255) as i32 - 128) as i8)
            .collect();
        let w_packed: Vec<u32> = w_i8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| {
                (c[0] as u8 as u32)
                    | ((c[1] as u8 as u32) << 8)
                    | ((c[2] as u8 as u32) << 16)
                    | ((c[3] as u8 as u32) << 24)
            })
            .collect();
        let scales: Vec<f32> = (0..rows).map(|r| 0.005 + (r % 17) as f32 * 0.001).collect();
        let gx = dev.create_f32(&x);
        let gw = dev.create_u32(&w_packed);
        let gs = dev.create_f32(&scales);
        let gout = dev.empty_f32(batch * rows);
        assert!(try_gemm_w8a8_per_row_cp_async_wmma_cuda(
            &dev, &gw, &gs, &gx, &gout, batch, rows, cols
        ));
        let got = dev.read_f32(&gout).unwrap();
        let mut max_err = 0.0f32;
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += (w_i8[r * cols + c] as f32) * x[b * cols + c];
                }
                let ref_v = acc * scales[r];
                max_err = max_err.max((got[b * rows + r] - ref_v).abs());
            }
        }
        assert!(
            max_err < 0.15,
            "CUDA W8A8 cp.async WMMA mismatch (batch={batch}): max_err={max_err}"
        );
    }
}
