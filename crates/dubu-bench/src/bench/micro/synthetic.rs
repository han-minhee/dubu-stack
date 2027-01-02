use std::time::Instant;

use anyhow::Result;
use dubu_core::core::{
    DType, DubuConfig, HardwareCalibration, NpuCapability, TileHints, quantize_q4_k_row,
    quantize_q8_0_row, repack_q4_k, repack_q8_0,
};
use dubu_kernels::kernels::{
    Device, activation, attention, deltanet, gemm, gemv, hyperconn, indexer, norm, quant, shortconv,
};

use super::{npu, quant_lab};

#[derive(Debug, Clone)]
pub struct HardwareBenchRequest {
    pub synthetic: bool,
    pub run_npu: bool,
    pub quant_lab: bool,
    pub save_calibration: bool,
    pub iters: usize,
    pub json: bool,
}

struct SyntheticBenchCalibration {
    read_gbs: f64,
    copy_gbs: f64,
    measured_tflops_fp16: Option<f64>,
    measured_tflops_int8: Option<f64>,
    best_k_split: u32,
    best_gemv_rpp: u32,
}

macro_rules! say {
    ($quiet:expr, $($arg:tt)*) => {
        if !$quiet {
            println!($($arg)*);
        }
    };
}

pub fn run_hardware_bench_report(
    dev: &Device,
    stack: &DubuConfig,
    npu_probe: &NpuCapability,
    req: &HardwareBenchRequest,
) -> Result<serde_json::Value> {
    anyhow::ensure!(
        !(req.json && req.quant_lab),
        "--json is not yet supported for the quant-lab suite; omit --json"
    );
    let mut json_root = serde_json::Map::new();
    json_root.insert("adapter".to_owned(), serde_json::json!(dev.profile.name));
    json_root.insert(
        "backend".to_owned(),
        serde_json::json!(dev.profile.backend_name),
    );
    json_root.insert("iters".to_owned(), serde_json::json!(req.iters));

    if req.run_npu {
        let npu_json = npu::run_npu_bench_with_json(
            dev,
            stack,
            npu_probe,
            req.save_calibration,
            req.iters,
            req.json,
        )?;
        json_root.insert("npu".to_owned(), npu_json);
        if !req.json && (req.synthetic || req.quant_lab) {
            println!();
        }
    }
    if req.quant_lab {
        quant_lab::run_quant_lab(dev, req.iters)?;
    }
    if req.synthetic {
        let meas = run_synthetic_bench_measured(dev, req.iters, req.json)?;
        let mut cal_path_out: Option<String> = None;
        if req.save_calibration {
            let mem_topo = dubu_core::core::MemoryTopology::detect();
            let plan = dev.compute_plan(mem_topo.total_reported_bytes.max(16 << 30));
            let existing = HardwareCalibration::load_cached(&dev.fingerprint);
            let cal = HardwareCalibration {
                schema_version: HardwareCalibration::CURRENT_SCHEMA_VERSION,
                fingerprint: dev.fingerprint.clone(),
                adapter_name: dev.profile.name.clone(),
                measured_stream_read_gbs: meas.read_gbs,
                measured_stream_copy_gbs: meas.copy_gbs,
                dense_gemv_max_batch: Some(dev.profile.dense_gemv_max_batch),
                q4k_ksplit: Some(meas.best_k_split),
                kv_row_pad_bytes: Some(dev.profile.kv_row_pad_bytes),
                measured_tflops_fp16: meas
                    .measured_tflops_fp16
                    .or(Some(dev.profile.effective_tflops_fp16())),
                measured_tflops_int8: meas
                    .measured_tflops_int8
                    .or(dev.profile.calibrated_tflops_int8),
                tile_hints: Some(TileHints {
                    gemv_rpp: Some(meas.best_gemv_rpp),
                    gemv_wpg: None,
                    gemm_tile_bk: Some(plan.tile_bk),
                    prefill_max_batch: Some(plan.max_safe_prefill_batch),
                }),
                rdma_link: existing.as_ref().and_then(|c| c.rdma_link.clone()),
                cpu: existing.as_ref().and_then(|c| c.cpu.clone()),
                tiers: existing.as_ref().and_then(|c| c.tiers.clone()),
                accelerators: existing.as_ref().and_then(|c| c.accelerators.clone()),
            };
            let path = cal.save_cached()?;
            cal_path_out = Some(path.display().to_string());
            say!(
                req.json,
                "Saved hardware calibration (v{}) to {}",
                cal.schema_version,
                path.display()
            );
        }
        json_root.insert(
            "synthetic".to_owned(),
            serde_json::json!({
                "stream_read_gbs": meas.read_gbs,
                "stream_copy_gbs": meas.copy_gbs,
                "measured_tflops_fp16": meas.measured_tflops_fp16,
                "measured_tflops_int8": meas.measured_tflops_int8,
                "best_k_split": meas.best_k_split,
                "best_gemv_rpp": meas.best_gemv_rpp,
                "calibration_path": cal_path_out,
            }),
        );
    }
    Ok(serde_json::Value::Object(json_root))
}

pub fn run_hardware_bench(
    dev: &Device,
    stack: &DubuConfig,
    npu_probe: &NpuCapability,
    req: &HardwareBenchRequest,
) -> Result<()> {
    let report = run_hardware_bench_report(dev, stack, npu_probe, req)?;
    if req.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    }
    Ok(())
}

pub fn run_synthetic_bench(dev: &Device, iters: usize) -> Result<(f64, f64)> {
    let meas = run_synthetic_bench_measured(dev, iters, false)?;
    Ok((meas.read_gbs, meas.copy_gbs))
}

fn run_synthetic_bench_measured(
    dev: &Device,
    iters: usize,
    quiet: bool,
) -> Result<SyntheticBenchCalibration> {
    say!(
        quiet,
        "=== UMA Roofline Microbenchmarks (iters={iters}) ==="
    );
    let peak_bw = dev.profile.estimated_bandwidth_gbs;
    let mut measured_tflops_fp16: Option<f64> = None;
    let mut measured_tflops_int8: Option<f64> = None;
    let mut best_k_split = dev.profile.q4k_ksplit;
    let mut best_gemv_rpp = 2u32;

    // 0. STREAM DRAM Bandwidth Ceiling (128 MiB buffer > all LLC/MALL caches)
    let (stream_read_gbs, stream_copy_gbs) = {
        let stream_bytes = 128usize * 1024 * 1024;
        let stream_len = stream_bytes / 4;
        let g_src = dev.empty_f32(stream_len);
        let g_dst = dev.empty_f32(stream_len);
        let g_red = dev.empty_f32(262_144);

        dubu_kernels::kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        dev.sync()?;
        let t_r = Instant::now();
        for _ in 0..iters {
            dubu_kernels::kernels::stream_read_vec4(dev, &g_src, &g_red, stream_len);
        }
        dev.sync()?;
        let read_ms = t_r.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let read_gbs = (stream_bytes as f64 / (read_ms / 1000.0)) / 1e9;

        dubu_kernels::kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        dev.sync()?;
        let t_c = Instant::now();
        for _ in 0..iters {
            dubu_kernels::kernels::stream_copy_vec4(dev, &g_src, &g_dst, stream_len);
        }
        dev.sync()?;
        let copy_ms = t_c.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let copy_gbs = ((stream_bytes * 2) as f64 / (copy_ms / 1000.0)) / 1e9;

        say!(
            quiet,
            "STREAM 128MiB (>LLC)         | Read: {read_ms:6.3} ms ({read_gbs:6.1} GB/s, {:.1}% peak) | Copy: {copy_ms:6.3} ms ({copy_gbs:6.1} GB/s, {:.1}% peak)",
            (read_gbs / peak_bw) * 100.0,
            (copy_gbs / peak_bw) * 100.0,
        );
        (read_gbs, copy_gbs)
    };

    // 1. Q4_K Direct vs Q4_K SoA GEMV across real LLM layer shapes
    // Including 14336x6144 (Qwen/Llama-27B MLP down/gate = 47.25 MiB > Strix Halo 32 MiB MALL!)
    for (rows, cols, label) in [
        (4096usize, 4096usize, "Attn Q/O [4096x4096]"),
        (14336usize, 4096usize, "MLP Gate/Up [14336x4096]"),
        (14336usize, 6144usize, "27B MLP >MALL [14336x6144]"),
    ] {
        let mut raw_q4k = Vec::with_capacity(rows * DType::Q4_K.row_bytes(cols)?);
        let row_pattern: Vec<f32> = (0..cols)
            .map(|c| ((c as f32) * 0.017).sin() * 0.5)
            .collect();
        let q_row = quantize_q4_k_row(&row_pattern)?;
        for _ in 0..rows {
            raw_q4k.extend_from_slice(&q_row);
        }
        let x: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.023).cos()).collect();
        let gx = dev.create_f32(&x);
        let gout = dev.empty_f32(rows);
        let g_direct = dev.create_u32_from_bytes(&raw_q4k);

        // Warmup + Direct Q4_K
        gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_direct(dev, &g_direct, &gx, &gout, rows, cols, 1);
        }
        dev.sync()?;
        let direct_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let direct_bytes = (raw_q4k.len() + cols * 4 + rows * 4) as f64;
        let direct_gbs = (direct_bytes / (direct_ms / 1000.0)) / 1e9;

        // Repack SoA
        let rep = repack_q4_k(&raw_q4k, rows, cols)?;
        let g_qs = dev.create_u32(&rep.qs);
        let g_sm = dev.create_u32(&rep.scales_mins);
        let soa_bytes = ((rep.qs.len() + rep.scales_mins.len()) * 4 + cols * 4 + rows * 4) as f64;

        gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(dev, &g_qs, &g_sm, &gx, &gout, None, rows, cols, 1, 1);
        }
        dev.sync()?;
        let soa1_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa1_gbs = (soa_bytes / (soa1_ms / 1000.0)) / 1e9;

        let partial = dev.empty_f32(rows * 2);
        gemv::gemv_q4k_soa(
            dev,
            &g_qs,
            &g_sm,
            &gx,
            &gout,
            Some(&partial),
            rows,
            cols,
            1,
            2,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q4k_soa(
                dev,
                &g_qs,
                &g_sm,
                &gx,
                &gout,
                Some(&partial),
                rows,
                cols,
                1,
                2,
            );
        }
        dev.sync()?;
        let soa2_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let soa2_gbs = (soa_bytes / (soa2_ms / 1000.0)) / 1e9;

        say!(
            quiet,
            "{label:<28} | Direct Q4_K: {direct_ms:6.3} ms ({direct_gbs:6.1} GB/s) | SoA k=1: {soa1_ms:6.3} ms ({soa1_gbs:6.1} GB/s, {:.1}% peak, {:.2}x) | SoA k=2: {soa2_ms:6.3} ms ({soa2_gbs:6.1} GB/s)",
            (soa1_gbs / peak_bw) * 100.0,
            direct_ms / soa1_ms
        );
        if rows == 14336 && cols == 6144 {
            best_k_split = if soa2_ms < soa1_ms * 0.97 { 2 } else { 1 };
        }

        if rows == 4096 && cols == 4096 {
            gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            dev.sync()?;
            let t_rp = Instant::now();
            for _ in 0..iters {
                gemv::gemv_q4k_soa_row_pair(dev, &g_qs, &g_sm, &gx, &gout, rows, cols, 1);
            }
            dev.sync()?;
            let rp_ms = t_rp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let rp_gbs = (soa_bytes / (rp_ms / 1000.0)) / 1e9;
            best_gemv_rpp = if rp_ms < soa1_ms * 0.98 { 2 } else { 1 };
            say!(
                quiet,
                "GEMV Q4_K Row-Pair [4096x4096]| {rp_ms:6.3} ms ({rp_gbs:6.1} GB/s, {:.1}% peak, {:.2}x vs Direct)",
                (rp_gbs / peak_bw) * 100.0,
                direct_ms / rp_ms
            );
        }

        // Prefill Q4_K SoA GEMM (B=64) on [4096x4096]
        if rows == 4096 && cols == 4096 {
            let batch = 64usize;
            let gx_b = dev.empty_f32(batch * cols);
            let gout_b = dev.empty_f32(batch * rows);
            let mode = gemm::q4k_prefill_dp4a_mode(dev);
            if mode == gemm::Q4kPrefillDp4aMode::Dp4a {
                let gx_qs = dev.empty_u32((batch * cols / 4).next_multiple_of(4));
                let gx_sc = dev.empty_f32(batch * cols / 32);
                let gx_sums = dev.empty_u32(batch * cols / 32);
                let partial = dev.empty_f32(batch * rows * 2);
                let n_elems = batch * cols;
                dubu_kernels::kernels::moe::quantize_f32_to_q8_1_sums(
                    dev, &gx_b, &gx_qs, &gx_sc, &gx_sums, n_elems,
                );
                gemm::gemm_q4k_soa_dp4a(
                    dev,
                    &g_qs,
                    &g_sm,
                    &gx_qs,
                    &gx_sc,
                    &gx_sums,
                    &gout_b,
                    Some(&partial),
                    batch,
                    rows,
                    cols,
                );
                dev.sync()?;
                let tg = Instant::now();
                for _ in 0..iters {
                    dubu_kernels::kernels::moe::quantize_f32_to_q8_1_sums(
                        dev, &gx_b, &gx_qs, &gx_sc, &gx_sums, n_elems,
                    );
                    gemm::gemm_q4k_soa_dp4a(
                        dev,
                        &g_qs,
                        &g_sm,
                        &gx_qs,
                        &gx_sc,
                        &gx_sums,
                        &gout_b,
                        Some(&partial),
                        batch,
                        rows,
                        cols,
                    );
                }
                dev.sync()?;
                let gemm_ms = tg.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let tflops = (2.0 * (batch as f64) * (rows as f64) * (cols as f64)
                    / (gemm_ms / 1000.0))
                    / 1e12;
                measured_tflops_int8 = Some(measured_tflops_int8.map_or(tflops, |v| v.max(tflops)));
                say!(
                    quiet,
                    "Prefill GEMM Q4_K SoA B=64   | {gemm_ms:6.3} ms ({tflops:.2} eff TFLOPS, dp4a+q8_1)"
                );
            } else {
                gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
                dev.sync()?;
                let tg = Instant::now();
                for _ in 0..iters {
                    gemm::gemm_q4k_soa(dev, &g_qs, &g_sm, &gx_b, &gout_b, batch, rows, cols);
                }
                dev.sync()?;
                let gemm_ms = tg.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
                let tflops = (2.0 * (batch as f64) * (rows as f64) * (cols as f64)
                    / (gemm_ms / 1000.0))
                    / 1e12;
                measured_tflops_fp16 = Some(measured_tflops_fp16.map_or(tflops, |v| v.max(tflops)));
                let suffix = match mode {
                    gemm::Q4kPrefillDp4aMode::Off => "",
                    gemm::Q4kPrefillDp4aMode::Dp4a => " (dp4a unavailable)",
                    gemm::Q4kPrefillDp4aMode::F32Exact => " (nib f32 exact)",
                };
                say!(
                    quiet,
                    "Prefill GEMM Q4_K SoA B=64   | {gemm_ms:6.3} ms ({tflops:.2} eff TFLOPS){suffix}"
                );
            }
        }
    }

    // 2. Q8_0 SoA GEMV [4096x4096]
    {
        let rows = 4096usize;
        let cols = 4096usize;
        let row_pattern: Vec<f32> = (0..cols).map(|c| ((c as f32) * 0.013).sin()).collect();
        let q_row = quantize_q8_0_row(&row_pattern)?;
        let mut raw_q8 = Vec::with_capacity(rows * q_row.len());
        for _ in 0..rows {
            raw_q8.extend_from_slice(&q_row);
        }
        let rep8 = repack_q8_0(&raw_q8, rows, cols)?;
        let g_q = dev.create_u32(&rep8.qs);
        let g_s = dev.create_u32(&rep8.scales);
        let gx = dev.empty_f32(cols);
        let gout = dev.empty_f32(rows);
        gemv::gemv_q8_0_soa(
            dev,
            &g_q,
            &g_s,
            &gx,
            &gout,
            rows,
            cols,
            rep8.scales_per_row_u32,
            1,
        );
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            gemv::gemv_q8_0_soa(
                dev,
                &g_q,
                &g_s,
                &gx,
                &gout,
                rows,
                cols,
                rep8.scales_per_row_u32,
                1,
            );
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let bytes = ((rep8.qs.len() + rep8.scales.len()) * 4 + cols * 4 + rows * 4) as f64;
        let gbs = (bytes / (ms / 1000.0)) / 1e9;
        say!(
            quiet,
            "GEMV Q8_0 SoA [4096x4096]    | {ms:6.3} ms ({gbs:6.1} GB/s, {:.1}% peak)",
            (gbs / peak_bw) * 100.0
        );
    }

    // 3. Fused Add + RMSNorm & SwiGLU
    {
        let res = dev.empty_f32(4096);
        let delta = dev.empty_f32(4096);
        let w = dev.empty_f32(4096);
        let normed = dev.empty_f32(4096);
        norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        dev.sync()?;
        let t = Instant::now();
        for _ in 0..iters {
            norm::fused_add_rms_norm(dev, &res, &delta, &w, &normed, 1, 4096, 1e-6);
        }
        dev.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        say!(quiet, "Fused Add+RMSNorm [1x4096]   | {ms:6.3} ms");

        let g = dev.empty_f32(14336);
        let u = dev.empty_f32(14336);
        let o = dev.empty_f32(14336);
        activation::fused_swiglu(dev, &g, &u, &o, 14336);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu(dev, &g, &u, &o, 14336);
        }
        dev.sync()?;
        let ms2 = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        say!(quiet, "Fused SwiGLU [1x14336]       | {ms2:6.3} ms");
    }

    // 4. FlashAttention Decode ctx=2048 (F16 vs Q8_0 KV)
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.empty_f32(n_heads * head_dim);
        let g_out = dev.empty_f32(n_heads * head_dim);
        let g_split = dev.empty_f32(n_heads * 16 * (head_dim + 2));

        for kv_q8 in [false, true] {
            let stride_u32 = if kv_q8 {
                (head_dim / 32) * 9
            } else {
                head_dim / 2
            };
            let words = n_blocks * block_size * n_kv_heads * stride_u32;
            let k_c = dev.empty_u32(words);
            let v_c = dev.empty_u32(words);
            attention::flash_attention_with_split(
                dev,
                &g_q,
                &g_table,
                &k_c,
                &v_c,
                &g_out,
                Some(&g_split),
                ctx_len - 1,
                1,
                n_heads,
                n_kv_heads,
                head_dim,
                block_size,
                stride_u32,
                kv_q8,
            );
            dev.sync()?;
            let t = Instant::now();
            for _ in 0..iters {
                attention::flash_attention_with_split(
                    dev,
                    &g_q,
                    &g_table,
                    &k_c,
                    &v_c,
                    &g_out,
                    Some(&g_split),
                    ctx_len - 1,
                    1,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    block_size,
                    stride_u32,
                    kv_q8,
                );
            }
            dev.sync()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
            let kv_bytes = (2 * ctx_len * n_kv_heads * stride_u32 * 4) as f64;
            let gbs = (kv_bytes / (ms / 1000.0)) / 1e9;
            say!(
                quiet,
                "FlashAttn Decode ctx={ctx_len} {} | {ms:6.3} ms ({gbs:6.1} GB/s)",
                if kv_q8 { "Q8  " } else { "F16 " }
            );
        }
    }

    // 5. Frontier Activations (GeGLU, SwiGLU-OAI, SiTU)
    {
        let n = 14336usize;
        let g = dev.zeros_f32(n);
        let u = dev.zeros_f32(n);
        let o = dev.zeros_f32(n);

        activation::fused_geglu(dev, &g, &u, &o, n);
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            activation::fused_geglu(dev, &g, &u, &o, n);
        }
        dev.sync()?;
        let geglu_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            activation::fused_swiglu_oai(dev, &g, &u, &o, n, 1.702, 7.0);
        }
        dev.sync()?;
        let oai_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            activation::fused_situ(dev, &g, &u, &o, n, 2.0, 2.0);
        }
        dev.sync()?;
        let situ_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        say!(
            quiet,
            "Frontier Acts [1x14336]      | GeGLU: {geglu_ms:6.3} ms | SwiGLU-OAI: {oai_ms:6.3} ms | SiTU: {situ_ms:6.3} ms"
        );
    }

    // 6. Frontier Recurrent & Hyper-Connection Ops
    {
        let nkh = 16usize;
        let nvh = 32usize;
        let dk = 128usize;
        let dv = 128usize;
        let q = dev.zeros_f32(nkh * dk);
        let k = dev.zeros_f32(nkh * dk);
        let v = dev.zeros_f32(nvh * dv);
        let beta = dev.create_f32(&vec![0.1; nvh]);
        let g = dev.create_f32(&vec![-0.1; nvh]);
        let state = dev.zeros_f32(nvh * dk * dv);
        let out = dev.zeros_f32(nvh * dv);
        deltanet::gated_delta_rule_step(
            dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            deltanet::gated_delta_rule_step(
                dev, &q, &k, &v, &beta, &g, &state, &out, 1, nkh, nvh, dk, dv, 0.0884,
            );
        }
        dev.sync()?;
        let dn_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let sc_x = dev.zeros_f32(8 * 128);
        let sc_state = dev.zeros_f32(3 * 8 * 128);
        let sc_w = dev.zeros_f32(4 * 8 * 128);
        let sc_out = dev.zeros_f32(8 * 128);
        shortconv::causal_shortconv(
            dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            shortconv::causal_shortconv(
                dev, &sc_x, &sc_state, &sc_w, None, &sc_out, 1, 8, 128, 4, true, 0.5,
            );
        }
        dev.sync()?;
        let sc_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let hc = 4usize;
        let raw = dev.zeros_f32((2 + hc) * hc);
        let sc = dev.create_f32(&[0.2, 0.2, 0.2]);
        let base = dev.zeros_f32((2 + hc) * hc);
        let pre = dev.zeros_f32(hc);
        let post = dev.zeros_f32(hc);
        let comb = dev.zeros_f32(hc * hc);
        hyperconn::dsv41_mhc_split_sinkhorn(
            dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
        );
        dev.sync()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            hyperconn::dsv41_mhc_split_sinkhorn(
                dev, &raw, &sc, &base, &pre, &post, &comb, 1, hc, 1e-6, 4,
            );
        }
        dev.sync()?;
        let mhc_ms = t2.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        say!(
            quiet,
            "Frontier Recurrent & mHC     | DeltaNet: {dn_ms:6.3} ms | ShortConv: {sc_ms:6.3} ms | Sinkhorn mHC: {mhc_ms:6.3} ms"
        );
    }

    // 7. Plane-Reduced QSA/MSA Sparse Attention & Block Indexer
    {
        let n_heads = 32usize;
        let n_kv_heads = 8usize;
        let head_dim = 128usize;
        let block_size = 16usize;
        let ctx_len = 2048usize;
        let n_blocks = ctx_len / block_size;
        let top_k = 256usize;
        let table: Vec<u32> = (0..n_blocks as u32).collect();
        let g_table = dev.create_u32(&table);
        let g_q = dev.zeros_f32(n_heads * head_dim);
        let g_out = dev.zeros_f32(n_heads * head_dim);
        let stride_u32 = head_dim / 2;
        let words = n_blocks * block_size * n_kv_heads * stride_u32;
        let k_c = dev.zeros_u32(words);
        let v_c = dev.zeros_u32(words);
        let sel_pos: Vec<u32> = (0..top_k as u32).map(|i| i * 8).collect();
        let g_sel = dev.create_u32(&sel_pos);
        let g_cnt = dev.create_u32(&[top_k as u32]);
        let attn_cfg = attention::AttnConfig {
            scale: 1.0 / (head_dim as f32).sqrt(),
            window_size: 0,
            sinks: None,
        };
        attention::sparse_flash_attention(
            dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
            head_dim, block_size, stride_u32, top_k, false, attn_cfg,
        );
        dev.sync()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            attention::sparse_flash_attention(
                dev, &g_q, &g_table, &k_c, &v_c, &g_sel, &g_cnt, &g_out, 1, n_heads, n_kv_heads, 1,
                head_dim, block_size, stride_u32, top_k, false, attn_cfg,
            );
        }
        dev.sync()?;
        let sparse_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        let n_ih = 4usize;
        let idim = 64usize;
        let n_pools = 128usize;
        let iq = dev.zeros_f32(n_ih * idim);
        let ik_pool = dev.zeros_f32(n_pools * idim);
        let s_out = dev.zeros_f32(n_pools);
        indexer::qsa_score_blocks(
            dev,
            &iq,
            &ik_pool,
            &s_out,
            1,
            ctx_len - 1,
            n_ih,
            idim,
            n_pools,
            16,
        );
        dev.sync()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            indexer::qsa_score_blocks(
                dev,
                &iq,
                &ik_pool,
                &s_out,
                1,
                ctx_len - 1,
                n_ih,
                idim,
                n_pools,
                16,
            );
        }
        dev.sync()?;
        let idx_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

        say!(
            quiet,
            "SparseAttn & Indexer         | SparseAttn k={top_k}: {sparse_ms:6.3} ms | QSA Indexer ({n_pools} pools): {idx_ms:6.3} ms"
        );
        // Also measure U_PROG24_full [12288x6144] B=128 (shared/dense/attn prefill proxy)
        let pr = 12288usize;
        let pc = 6144usize;
        let p_u32 = (pr.div_ceil(2) * 2) * (pc / 32) * 2;
        let p_sc_u32 = pr.div_ceil(2) * (pc / 32);
        let p_hi = dev.empty_u32(p_u32);
        let p_lo = dev.empty_u32(p_u32);
        let p_sc = dev.empty_u32(p_sc_u32);
        let p_gx = dev.empty_f32(128 * pc);
        let p_go = dev.empty_f32(128 * pr);
        let use_dp4a_gemm = dev.supports_native_dp4a && !dev.supports_cmma_f16_f32;
        let p_xq8_qs = dev.empty_u32((128 * pc / 4).max(4));
        let p_xq8_sc = dev.empty_f32((128 * pc / 32).max(1));
        if use_dp4a_gemm {
            quant::fwht_rows_block32_q8_1(dev, &p_gx, &p_xq8_qs, &p_xq8_sc, 128 * pc);
            quant::gemm_uprog24_full_q8_1_dp4a(
                dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
            );
        } else {
            quant::gemm_uprog24_full(dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc);
        }
        dev.sync()?;
        let tp = Instant::now();
        for _ in 0..iters {
            if use_dp4a_gemm {
                quant::fwht_rows_block32_q8_1(dev, &p_gx, &p_xq8_qs, &p_xq8_sc, 128 * pc);
                quant::gemm_uprog24_full_q8_1_dp4a(
                    dev, &p_hi, &p_lo, &p_sc, &p_xq8_qs, &p_xq8_sc, &p_go, 128, pr, pc,
                );
            } else {
                quant::gemm_uprog24_full(dev, &p_hi, &p_lo, &p_sc, &p_gx, &p_go, 128, pr, pc);
            }
        }
        dev.sync()?;
        let tp_ms = tp.elapsed().as_secs_f64() * 1000.0 / (iters as f64);
        let tp_bytes = ((p_u32 * 2 + p_sc_u32) * 4) as f64;
        let tp_tflops = (2.0 * 128.0 * (pr as f64) * (pc as f64) / (tp_ms / 1000.0)) / 1e12;
        if use_dp4a_gemm {
            measured_tflops_int8 =
                Some(measured_tflops_int8.map_or(tp_tflops, |v| v.max(tp_tflops)));
        } else {
            measured_tflops_fp16 =
                Some(measured_tflops_fp16.map_or(tp_tflops, |v| v.max(tp_tflops)));
        }
        say!(
            quiet,
            "  dq4_full [12288x6144] B=128 | {tp_ms:6.3} ms | eff_bw={:6.1} GB/s ({:5.1} tok/s eq)",
            (tp_bytes / (tp_ms / 1000.0)) / 1e9,
            128.0 / (tp_ms / 1000.0)
        );
    }

    Ok(SyntheticBenchCalibration {
        read_gbs: stream_read_gbs,
        copy_gbs: stream_copy_gbs,
        measured_tflops_fp16,
        measured_tflops_int8,
        best_k_split,
        best_gemv_rpp,
    })
}
