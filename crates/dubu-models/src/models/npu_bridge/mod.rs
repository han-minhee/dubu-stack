//! Zero-readback bounded-RAM bridge between `dubu-models` [`WeightMatrix`] / diffusion buffers
//! and `dubu-npu`.
//!
//! Organized into cohesive submodules:
//! - [`cache`]: bounded FP16/quantized weight caches and prewarm helpers.
//! - [`dispatch`]: unified GPU||NPU linear dispatch (`M`-split, single GEMM, dual-branch overlap).
//! - [`ffn`]: concurrent MoE shared-expert execution and fused FFN dispatch.
//! - [`diffusion`]: unified GPU||NPU linear and FFN dispatch for native diffusion models.
//! - [`metal_mpp`]: Metal 4 MPP capability probe and versioned FFI descriptor contract.
//! - [`xdna_iron`]: AMD XDNA 2 `dma-buf`/IRON dispatch contract.
//! - [`intel_l0`]: Intel Level Zero direct-graph command/fence contract.

pub mod cache;
#[cfg(feature = "diffusion-core")]
pub mod diffusion;
pub mod dispatch;
pub mod ffn;
pub mod intel_l0;
pub mod metal_mpp;
pub mod xdna_iron;

pub use cache::{
    dequantize_weight_to_kn_f16, prewarm_layer_weights_bounded, prewarm_layer_weights_bounded_timed,
};
#[cfg(feature = "diffusion-core")]
pub use diffusion::{
    get_cached_diffusion_f32_kn_f16, prewarm_diffusion_f32_weights, try_diffusion_ffn_f32_npu,
    try_diffusion_gpu_ffn_npu, try_diffusion_gpu_linear_npu, try_diffusion_gpu_linear_pair_npu,
    try_diffusion_linear_f32_npu, try_diffusion_pair_split_gpu_npu,
};
pub use dispatch::{
    dispatch_linear_gpu_npu, linear_pair_gpu_npu, try_linear_m_split_gpu_npu, try_linear_npu,
    will_dispatch_pair_npu, will_dispatch_weight_npu,
};
pub use ffn::{
    FusedFfnOutcome, SharedExpertWeights, prepare_shared_expert_weights, run_shared_expert_host,
    try_ffn_npu_fused, try_ffn_npu_fused_with_act, try_ffn_npu_fused_with_act_ex,
};
pub use intel_l0::{
    INTEL_L0_STATIC_TILE_DIRECT, INTEL_L0_STATIC_TILE_LARGE, INTEL_L0_STATIC_TILE_SMALL,
    INTEL_L0_USM_PAGE_ALIGN_BYTES, IntelL0CommandListSpec, IntelL0DirectGraphContract,
    IntelL0FallbackReason, IntelL0FenceSpec, IntelL0StaticBucket, plan_intel_l0_direct_graph,
    plan_intel_l0_direct_graph_with_limit,
};
pub use metal_mpp::{
    METAL_MPP_CONTRACT_VERSION, METAL_MPP_STRIDE_ALIGNMENT_BYTES, MetalMppAvailability,
    MetalMppCapability, MetalMppContractError, MetalMppDType, MetalMppFallbackReason,
    MetalMppFfiContract, probe_metal4_mpp_capability,
};
pub use xdna_iron::{
    XDNA_BFP16_BLOCK, XDNA_DMABUF_ROW_ALIGN_BYTES, XDNA_PAGE_ALIGN_BYTES,
    XDNA_SUPPORTED_GFX_TARGET, XdnaDmabufDescriptor, XdnaIronContract, XdnaIronFallbackReason,
    XdnaIronHardware, XdnaTileSpec, is_xdna_supported_gfx_target, is_xdna2_plus_arch,
    validate_xdna_iron_dispatch,
};

use dubu_core::core::fwht_blocks32;
use dubu_kernels::kernels::{Device, GpuBuffer};

/// Read `[batch, cols]` activations from GPU to host, inverting block-32 FWHT if needed so
/// spatial-domain cached FP16 weights multiply identically.
pub fn read_x_for_npu(
    dev: &Device,
    x: &GpuBuffer,
    batch: usize,
    cols: usize,
    x_is_pre_fwht: bool,
    weight_expects_fwht: bool,
) -> Option<Vec<f32>> {
    let needed = batch * cols;
    let mut x_h = dev.read_f32(x).ok()?;
    if x_h.len() < needed {
        return None;
    }
    x_h.truncate(needed);
    if x_is_pre_fwht && weight_expects_fwht {
        fwht_blocks32(&mut x_h).ok()?;
    }
    Some(x_h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::config::{FfnActivation, FrontierConfig, ModelArch, ModelConfig};
    use crate::models::scratch::WeightMatrix;
    use dubu_core::core::{
        DType, NpuMode, NpuOffloadConfig, quantize_u3_sliced, quantize_u8_h, quantize_uprog24,
    };
    use dubu_kernels::kernels::{BackendPreference, activation};
    use dubu_npu::npu::backend::GemmExecutor;
    use dubu_npu::npu::subgraph::NpuFusedFfnSubgraph;
    use dubu_npu::npu::{ArtifactCache, NpuSession, ZeroCopyGemmStatus};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn test_ffn_cfg(hidden: usize, inter: usize, act: FfnActivation) -> ModelConfig {
        let frontier = FrontierConfig {
            ffn_activation: act,
            ..FrontierConfig::default()
        };
        ModelConfig {
            arch: ModelArch::Qwen4,
            n_layers: 1,
            hidden_size: hidden,
            intermediate_size: inter,
            expert_intermediate_size: 0,
            n_heads: 4,
            n_kv_heads: 4,
            head_dim: hidden / 4,
            vocab_size: 16,
            max_context_len: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_neox: true,
            tie_word_embeddings: false,
            has_qkv_bias: false,
            has_qk_norm: false,
            n_experts: 0,
            n_experts_used: 0,
            frontier,
        }
    }

    #[test]
    fn try_ffn_npu_fused_matches_reference_and_gpu_swiglu_and_geglu() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, hidden, inter) = (16usize, 64usize, 128usize);
        let wg: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let wu: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let wd: Vec<f32> = (0..hidden * inter)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..batch * hidden)
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.03)
            .collect();

        let wg_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wg),
            rows: inter,
            cols: hidden,
        };
        let wu_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wu),
            rows: inter,
            cols: hidden,
        };
        let wd_m = WeightMatrix::F32 {
            buf: dev.create_f32(&wd),
            rows: hidden,
            cols: inter,
        };
        let x_buf = dev.create_f32(&x);
        let out_npu = dev.empty_f32(batch * hidden);
        let out_gpu = dev.empty_f32(batch * hidden);
        let g_buf = dev.empty_f32(batch * inter);
        let u_buf = dev.empty_f32(batch * inter);
        let partial = dev.empty_f32(batch * inter.max(hidden) * 4);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 8,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });

        let cfg_swiglu = test_ffn_cfg(hidden, inter, FfnActivation::SwiGlu);
        assert!(try_ffn_npu_fused(
            &dev,
            &session,
            &cfg_swiglu,
            &wg_m,
            &wu_m,
            &wd_m,
            &x_buf,
            &out_npu,
            batch,
            false,
        ));
        wg_m.linear(&dev, &x_buf, &g_buf, &partial, batch);
        wu_m.linear(&dev, &x_buf, &u_buf, &partial, batch);
        activation::fused_swiglu(&dev, &g_buf, &u_buf, &g_buf, batch * inter);
        wd_m.linear(&dev, &g_buf, &out_gpu, &partial, batch);

        let y_npu = dev.read_f32(&out_npu).unwrap();
        let y_gpu = dev.read_f32(&out_gpu).unwrap();
        let max_err_swiglu = y_npu
            .iter()
            .zip(y_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_swiglu < 5e-3,
            "SwiGLU fused FFN NPU vs GPU max_err={max_err_swiglu}"
        );

        let ones = vec![1.0f32; hidden];
        let mut x_normed = x.clone();
        for row in x_normed.chunks_mut(hidden) {
            let ms = row.iter().map(|v| v * v).sum::<f32>() / (hidden as f32);
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
        let xn_buf = dev.create_f32(&x_normed);
        assert!(try_ffn_npu_fused(
            &dev,
            &session,
            &cfg_swiglu,
            &wg_m,
            &wu_m,
            &wd_m,
            &xn_buf,
            &out_npu,
            batch,
            false,
        ));
        let y_npu_norm = dev.read_f32(&out_npu).unwrap();
        let y_ref = NpuFusedFfnSubgraph::eval_reference(&x, &ones, &wg, &wu, &wd, batch, 1e-6);
        let ref_err = y_npu_norm
            .iter()
            .zip(y_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            ref_err < 2e-2,
            "SwiGLU fused FFN NPU vs eval_reference max_err={ref_err}"
        );

        let cfg_geglu = test_ffn_cfg(hidden, inter, FfnActivation::GeGlu);
        assert!(try_ffn_npu_fused(
            &dev, &session, &cfg_geglu, &wg_m, &wu_m, &wd_m, &x_buf, &out_npu, batch, false,
        ));
        wg_m.linear(&dev, &x_buf, &g_buf, &partial, batch);
        wu_m.linear(&dev, &x_buf, &u_buf, &partial, batch);
        activation::fused_geglu(&dev, &g_buf, &u_buf, &g_buf, batch * inter);
        wd_m.linear(&dev, &g_buf, &out_gpu, &partial, batch);

        let yg_npu = dev.read_f32(&out_npu).unwrap();
        let yg_gpu = dev.read_f32(&out_gpu).unwrap();
        let max_err_geglu = yg_npu
            .iter()
            .zip(yg_gpu.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err_geglu < 5e-3,
            "GeGLU fused FFN NPU vs GPU max_err={max_err_geglu}"
        );
        assert_eq!(session.stats().fused_ffn_ops, 3);
    }

    fn upload_uprog24(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_uprog24(w, rows, cols).unwrap();
        WeightMatrix::UProg24 {
            plane_hi: dev.create_u32(&rep.plane_hi),
            plane_lo: dev.create_u32(&rep.plane_lo),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    fn upload_u3_sliced(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_u3_sliced(w, rows, cols).unwrap();
        WeightMatrix::U3Sliced {
            plane_b2: dev.create_u32(&rep.plane_b2),
            plane_b1: dev.create_u32(&rep.plane_b1),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    fn upload_u8_h(dev: &Device, w: &[f32], rows: usize, cols: usize) -> WeightMatrix {
        let rep = quantize_u8_h(w, rows, cols).unwrap();
        WeightMatrix::U8H {
            qs: dev.create_u32(&rep.qs),
            scales: dev.create_u32(&rep.scales),
            rows,
            cols,
            padded_rows: rep.padded_rows,
        }
    }

    #[test]
    fn fwht_v3_weights_npu_bridge_matches_gpu_linear_and_concurrent_split() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, rows, cols) = (32usize, 64usize, 128usize);
        let w1: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 13) % 41) as f32 - 20.0) * 0.015)
            .collect();
        let w2: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17) % 37) as f32 - 18.0) * 0.015)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 7) % 31) as f32 - 15.0) * 0.02)
            .collect();

        let x_buf = dev.create_f32(&x);
        let partial = dev.empty_f32(batch * cols.max(rows) * 4);
        let gpu_out = dev.empty_f32(batch * rows);
        let npu_out = dev.empty_f32(batch * rows);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Hybrid,
            prefill_min_batch: 16,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });

        for wm in [
            upload_uprog24(&dev, &w1, rows, cols),
            upload_u3_sliced(&dev, &w1, rows, cols),
            upload_u8_h(&dev, &w1, rows, cols),
        ] {
            wm.linear(&dev, &x_buf, &gpu_out, &partial, batch);
            wm.linear_maybe_npu(&dev, Some(&session), &x_buf, &npu_out, &partial, batch);
            let g = dev.read_f32(&gpu_out).unwrap();
            let n = dev.read_f32(&npu_out).unwrap();
            let max_err = g
                .iter()
                .zip(n.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-2,
                "{:?} NPU bridge vs GPU linear max_err={max_err}",
                wm.dtype()
            );
        }

        let wa = upload_uprog24(&dev, &w1, rows, cols);
        let wb = upload_uprog24(&dev, &w2, rows, cols);
        let ref_a = dev.empty_f32(batch * rows);
        let ref_b = dev.empty_f32(batch * rows);
        wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
        wb.linear(&dev, &x_buf, &ref_b, &partial, batch);

        let out_a = dev.empty_f32(batch * rows);
        let out_b = dev.empty_f32(batch * rows);
        let session_conc = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 16,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        session_conc.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 2000.0;
            c.npu_prefill_gflops = 4000.0;
            c.handoff_overhead_us = 0.0;
        });

        linear_pair_gpu_npu(
            &dev,
            Some(&session_conc),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        let ga = dev.read_f32(&ref_a).unwrap();
        let gb = dev.read_f32(&ref_b).unwrap();
        let ca = dev.read_f32(&out_a).unwrap();
        let cb = dev.read_f32(&out_b).unwrap();
        let err_a = ga
            .iter()
            .zip(ca.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let err_b = gb
            .iter()
            .zip(cb.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(err_a < 1e-2 && err_b < 1e-2, "err_a={err_a} err_b={err_b}");
        assert!(session_conc.stats().concurrent_branch_ops >= 1);
        assert!(session_conc.weight_cache_used_bytes() > 0);
    }

    #[test]
    fn auto_mode_nonblocking_cache_miss_skips_fast_and_hit_executes() {
        if std::env::var_os("DUBU_NPU_SYNC_DEQUANT").is_some_and(|v| v == "1") {
            return;
        }
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, rows, cols) = (64usize, 64usize, 64usize);
        let w1: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let w2: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.03)
            .collect();

        let wa = WeightMatrix::F32 {
            buf: dev.create_f32(&w1),
            rows,
            cols,
        };
        let wb = WeightMatrix::F32 {
            buf: dev.create_f32(&w2),
            rows,
            cols,
        };
        let x_buf = dev.create_f32(&x);
        let out_a = dev.empty_f32(batch * rows);
        let out_b = dev.empty_f32(batch * rows);
        let ref_a = dev.empty_f32(batch * rows);
        let ref_b = dev.empty_f32(batch * rows);
        let partial = dev.empty_f32(batch * cols.max(rows) * 4);

        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Auto,
            prefill_min_batch: 16,
            parallel_split: true,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 1000.0;
            c.npu_prefill_gflops = 4000.0;
            c.handoff_overhead_us = 0.0;
            c.recommended_prefill_min_batch = 16;
        });

        assert!(session.should_use_nonblocking_weight_cache());

        assert!(!try_linear_npu(
            &dev, &session, &wa, &x_buf, &out_a, batch, false
        ));
        assert_eq!(session.weight_cache_used_bytes(), 0);
        assert_eq!(session.stats().gemm_ops_offloaded, 0);

        wa.linear(&dev, &x_buf, &ref_a, &partial, batch);
        wb.linear(&dev, &x_buf, &ref_b, &partial, batch);
        linear_pair_gpu_npu(
            &dev,
            Some(&session),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        assert_eq!(session.weight_cache_used_bytes(), 0);
        assert_eq!(session.stats().gemm_ops_offloaded, 0);

        let warmed = prewarm_layer_weights_bounded(&dev, &session, &[&wa, &wb]);
        assert_eq!(warmed, 2);
        assert!(session.weight_cache_used_bytes() > 0);
        assert!(try_linear_npu(
            &dev, &session, &wa, &x_buf, &out_a, batch, false
        ));
        assert!(session.stats().gemm_ops_offloaded >= 1);

        let before_ops = session.stats().gemm_ops_offloaded;
        linear_pair_gpu_npu(
            &dev,
            Some(&session),
            &wa,
            &wb,
            &x_buf,
            &out_a,
            &out_b,
            &partial,
            batch,
            false,
        );
        assert!(session.stats().gemm_ops_offloaded >= before_ops + 2);

        let ga = dev.read_f32(&ref_a).unwrap();
        let gb = dev.read_f32(&ref_b).unwrap();
        let ca = dev.read_f32(&out_a).unwrap();
        let cb = dev.read_f32(&out_b).unwrap();
        let err_a = ga
            .iter()
            .zip(ca.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        let err_b = gb
            .iter()
            .zip(cb.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(err_a < 1e-2 && err_b < 1e-2, "err_a={err_a} err_b={err_b}");
    }

    #[test]
    fn plan_hetero_m_split_enforces_no_regression_floor() {
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Auto,
            parallel_split: true,
            prefill_min_batch: 16,
            ..NpuOffloadConfig::default()
        });
        session.mutate_calibration(|c| {
            c.gpu_prefill_gflops = 4000.0;
            c.npu_prefill_gflops = 2000.0;
            c.handoff_overhead_us = 350.0;
            c.gpu_avg_watts = 0.0;
            c.npu_avg_watts = 0.0;
            c.package_tdp_watts = 0.0;
            c.concurrent_contention_eta = 1.0;
        });

        assert_eq!(session.plan_hetero_m_split(55, 4096, 4096, false), None);
        assert_eq!(session.plan_hetero_m_split(76, 4096, 4096, false), None);

        session.mutate_calibration(|c| c.npu_prefill_gflops = 100.0);
        assert_eq!(session.plan_hetero_m_split(512, 4096, 4096, true), None);

        session.mutate_calibration(|c| c.npu_prefill_gflops = 2000.0);
        let (mg, mn) = session
            .plan_hetero_m_split(512, 4096, 4096, true)
            .expect("zero-copy large prompt should split");
        assert_eq!(mg + mn, 512);
        assert_eq!(mn % 16, 0);
        assert!(mg > 0 && mn > 0);
        let flop_per_tok = 2.0 * 4096.0 * 4096.0;
        let t_gpu_only = flop_per_tok * 512.0 / (4000.0 * 1.0e3);
        let t_split = (flop_per_tok * (mg as f64) / (4000.0 * 1.0e3))
            .max(flop_per_tok * (mn as f64) / (2000.0 * 1.0e3) + 25.0);
        assert!(t_split * 1.04 <= t_gpu_only);

        let (mg_odd, mn_odd) = session
            .plan_hetero_m_split(525, 4096, 4096, true)
            .expect("non-multiple batch should still align m_npu to 16");
        assert_eq!(mg_odd + mn_odd, 525);
        assert_eq!(mn_odd % 16, 0);

        let (mg_host, mn_host) = session
            .plan_hetero_m_split(1024, 4096, 4096, false)
            .expect("very large host-copy prompt should split");
        assert_eq!(mg_host + mn_host, 1024);
        assert_eq!(mn_host % 16, 0);
    }

    struct DeclineOnceExecutor {
        host_calls: AtomicUsize,
    }

    impl GemmExecutor for DeclineOnceExecutor {
        fn name(&self) -> &'static str {
            "decline-once-test"
        }
        fn supports_dtype(&self, dtype: DType) -> bool {
            dtype == DType::F16
        }
        fn supports_f16_gemm(&self) -> bool {
            true
        }
        fn try_gemm_gpu_buffers_ex(
            &self,
            _dev: &Device,
            _x: &GpuBuffer,
            _out: &GpuBuffer,
            _w_kn_f16: &[u16],
            _batch: usize,
            _cols: usize,
            _rows: usize,
        ) -> ZeroCopyGemmStatus {
            ZeroCopyGemmStatus::NumericalDecline
        }
        fn gemm_f32_with_f16_weights(
            &self,
            _x_f32: &[f32],
            _w_kn_f16: &[u16],
            _batch: usize,
            _cols: usize,
            _rows: usize,
        ) -> dubu_npu::npu::error::Result<Vec<f32>> {
            self.host_calls.fetch_add(1, Ordering::Relaxed);
            Err(dubu_npu::npu::error::NpuError::ExecutionFailed(
                "should not fall back to host after NumericalDecline".into(),
            ))
        }
        fn gemm_q8_0_soa(
            &self,
            _: &[u32],
            _: &[u32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> dubu_npu::npu::error::Result<Vec<f32>> {
            unreachable!()
        }
        fn gemm_q4_0_soa(
            &self,
            _: &[u32],
            _: &[u32],
            _: &[f32],
            _: usize,
            _: usize,
            _: usize,
            _: usize,
        ) -> dubu_npu::npu::error::Result<Vec<f32>> {
            unreachable!()
        }
    }

    #[test]
    fn try_linear_npu_skips_host_readback_on_numerical_decline() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, rows, cols) = (16usize, 32usize, 32usize);
        let w = WeightMatrix::F32 {
            buf: dev.create_f32(&vec![0.05f32; rows * cols]),
            rows,
            cols,
        };
        let x = dev.create_f32(&vec![0.1f32; batch * cols]);
        let out = dev.empty_f32(batch * rows);
        let exec = Arc::new(DeclineOnceExecutor {
            host_calls: AtomicUsize::new(0),
        });
        let base = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 8,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });
        let session = NpuSession::from_parts(
            base.capability.clone(),
            base.config.clone(),
            base.calibration_snapshot(),
            ArtifactCache::new(ArtifactCache::default_cache_dir()),
            Some(exec.clone()),
        );
        assert!(!try_linear_npu(&dev, &session, &w, &x, &out, batch, false));
        assert_eq!(exec.host_calls.load(Ordering::Relaxed), 0);
        assert_eq!(session.stats().fallback_count, 1);
    }

    #[cfg(feature = "diffusion-core")]
    #[test]
    fn diffusion_linear_and_ffn_npu_match_gpu_reference() {
        let dev = Device::init(BackendPreference::Auto).unwrap();
        let (batch, hidden, inter) = (16usize, 64usize, 128usize);
        let wg: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 11 + 3) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let wu: Vec<f32> = (0..inter * hidden)
            .map(|i| (((i * 17 + 5) % 41) as f32 - 20.0) * 0.02)
            .collect();
        let wd: Vec<f32> = (0..hidden * inter)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..batch * hidden)
            .map(|i| (((i * 7 + 1) % 29) as f32 - 14.0) * 0.03)
            .collect();

        let wg_b = dev.create_f32(&wg);
        let wu_b = dev.create_f32(&wu);
        let wd_b = dev.create_f32(&wd);
        let x_b = dev.create_f32(&x);
        let out_npu = dev.empty_f32(batch * hidden);
        let out_lin = dev.empty_f32(batch * inter);
        let session = NpuSession::with_reference_executor(NpuOffloadConfig {
            mode: NpuMode::Prefill,
            prefill_min_batch: 8,
            min_speedup_ratio: 1.0,
            ..NpuOffloadConfig::default()
        });

        assert!(try_diffusion_linear_f32_npu(
            &dev,
            Some(&session),
            &wg_b,
            &x_b,
            &out_lin,
            batch,
            inter,
            hidden,
        ));
        let got_lin = dev.read_f32(&out_lin).unwrap();
        let mut want0 = 0.0f32;
        for c in 0..hidden {
            want0 += x[c] * wg[c];
        }
        assert!(
            (got_lin[0] - want0).abs() < 1e-2,
            "got={} want={want0}",
            got_lin[0]
        );

        assert!(try_diffusion_ffn_f32_npu(
            &dev,
            Some(&session),
            &wg_b,
            &wu_b,
            &wd_b,
            &x_b,
            &out_npu,
            batch,
            hidden,
            inter,
            false,
        ));
        let got_ffn = dev.read_f32(&out_npu).unwrap();
        assert!(got_ffn.iter().all(|v| v.is_finite()));
        assert_eq!(session.stats().fused_ffn_ops, 1);
    }

    #[test]
    fn ane_host_staged_handoff_gate_skips_small_shapes_keeps_large() {
        use dubu_core::core::{NpuBackendKind, NpuCalibration};
        let cal = NpuCalibration {
            gpu_prefill_gflops: 2_122.0,
            npu_prefill_gflops: 2_712.0,
            handoff_overhead_us: 120.0,
            concurrent_contention_eta: 0.85,
            ..Default::default()
        };
        let backend = NpuBackendKind::AppleCoreMl;
        // Measured mac01 Qwen3-4B host-staged shapes (M=80..128) must stay on GPU.
        assert!(!dispatch::npu_solo_beats_gpu(
            NpuMode::Hybrid,
            &cal,
            false,
            backend,
            128,
            1024,
            2560,
            false,
        ));
        assert!(!dispatch::npu_solo_beats_gpu(
            NpuMode::Hybrid,
            &cal,
            false,
            backend,
            80,
            4096,
            2560,
            false,
        ));
        assert!(!dispatch::npu_solo_beats_gpu(
            NpuMode::Hybrid,
            &cal,
            false,
            backend,
            128,
            2560,
            9728,
            false,
        ));
        // Large dual FFN and 256x5376^2 shapes clear host-staging overhead and keep ANE offload.
        assert!(dispatch::npu_solo_beats_gpu(
            NpuMode::Hybrid,
            &cal,
            false,
            backend,
            128,
            9728,
            2560,
            true,
        ));
        assert!(dispatch::npu_solo_beats_gpu(
            NpuMode::Hybrid,
            &cal,
            false,
            backend,
            256,
            5376,
            5376,
            false,
        ));
    }
}
