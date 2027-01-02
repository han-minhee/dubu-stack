use super::*;

mod i8_wmma;
mod t1;
mod w4a4_arcquant;
mod wmma;

pub use i8_wmma::enter_fp16_rq_wmma;
pub use i8_wmma::{
    try_gemm_q8_0_soa_gate_up_act_i8_from_f32, try_gemm_q8_0_soa_gate_up_act_preq_i8,
    try_gemm_q8_0_soa_i8_from_f32, try_gemm_q8_0_soa_i8_quantizing_into, try_gemm_q8_0_soa_preq_i8,
    try_gemm_rq_i8_from_f32, try_gemm_rq_preq_i8, try_gemm_uprog24_i8_from_f32,
    try_gemm_uprog24_preq_i8,
};
pub use t1::{try_gemm_q8_0_t1, try_gemm_q8_0_t1_gate_up_c, try_gemm_q8_0_t1_gate_up_c_preact};
pub use w4a4_arcquant::{
    ArcQuantResidualRank, ArcQuantResidualSplit, HostPp512Microbench, IU4_OFFSET, Int4Encoding,
    PP512_K, PP512_M, PP512_N, PackedInt4Matrix, W4A4_ARCQUANT_KERNEL, W4A4_ARCQUANT_SMALL_KERNEL,
    W4A4_GROUP_SIZE, W4A4_RESIDUAL_ALIGN_BYTES, W4A4_WMMA_K, W4a4BufferCheck, W4a4KernelVariant,
    W4a4LaunchBuffers, W4a4LaunchShape, arcquant_reference_gemm, host_only_pp512_w4a4_microbench,
    iu4_wmma_tile_oracle, iu4_zero_point_bias_correction, pack_offset_iu4, pack_signed_int4,
    packed_gemm_reference, quantize_symmetric_int4_matrix, scalar_i32_dot,
    select_residual_channels, select_w4a4_kernel_variant, sign_extend_int4_nibble,
    split_arcquant_residual, try_gemm_w4a4_arcquant, unpack_offset_iu4, unpack_signed_int4,
    w4a4_launch_shape, w4a4_launch_shape_for_variant, w4a4_reference_gemm, w4a4_validate_buffers,
};
pub use wmma::{
    fp16_packed_row_stride, try_fwht32_f32_to_f16, try_geglu_fwht32_f32_to_f16,
    try_gemm_rq_128x128_f16, try_gemm_rq_fmt1_ol_128x128_f16, try_gemm_uprog24_128x128_f16,
};
pub use wmma::{
    try_gemm_q4k_direct, try_gemm_q4k_direct_gate_up_swiglu, try_gemm_q6k_soa,
    try_gemm_q6k_soa_gate_up_swiglu, try_gemm_q8_0_soa, try_gemm_q8_0_soa_gate_up_act,
    try_gemm_rq_64x128, try_gemm_rq_128x128, try_gemm_rq_gate_up_swiglu_64x64,
    try_gemm_uprog24_64x128, try_gemm_uprog24_128x128, try_gemm_uprog24_gate_up_swiglu_64x64,
};

/// Parse compute unit count (`simd_count / simd_per_cu`) from a KFD node `properties` file.
pub(super) fn parse_kfd_cu_count(text: &str) -> Option<u32> {
    let mut gfx_ver = 0u32;
    let mut simd_count = 0u32;
    let mut simd_per_cu = 0u32;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("gfx_target_version ") {
            gfx_ver = rest.trim().parse::<u32>().ok()?;
        } else if let Some(rest) = line.strip_prefix("simd_count ") {
            simd_count = rest.trim().parse::<u32>().ok()?;
        } else if let Some(rest) = line.strip_prefix("simd_per_cu ") {
            simd_per_cu = rest.trim().parse::<u32>().ok()?;
        }
    }
    if gfx_ver < 100_000 || simd_count == 0 || simd_per_cu == 0 {
        return None;
    }
    let cus = simd_count / simd_per_cu;
    (cus > 0).then_some(cus)
}

/// Detected compute-unit count for the first AMD GPU KFD node (`16` on `gfx1150`, `40` on `gfx1151`).
pub(super) fn detect_cu_count() -> Option<u32> {
    static CU_COUNT: OnceLock<Option<u32>> = OnceLock::new();
    *CU_COUNT.get_or_init(|| {
        let dir = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").ok()?;
        let mut entries: Vec<_> = dir.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let Ok(text) = std::fs::read_to_string(entry.path().join("properties")) else {
                continue;
            };
            if let Some(cus) = parse_kfd_cu_count(&text) {
                return Some(cus);
            }
        }
        None
    })
}

/// Scale the T1 split-K occupancy floor down on compact GPUs (< 40 CUs) while
/// preserving `Q8_GEMM_T1_MIN_SPLIT_BLOCKS` (48) on Strix Halo (`gfx1151`) and unknown hosts.
#[inline]
pub(super) fn t1_min_split_blocks_for_cus(cu_count: Option<u32>) -> usize {
    const HALO_FLOOR: usize = crate::kernels::t1_layout::Q8_GEMM_T1_MIN_SPLIT_BLOCKS;
    match cu_count {
        Some(cu @ 1..=39) => ((cu as usize) * 6 / 5).clamp(16, HALO_FLOOR),
        _ => HALO_FLOOR,
    }
}

#[cfg(test)]
mod tests {
    use super::{parse_kfd_cu_count, t1_min_split_blocks_for_cus};
    use crate::kernels::t1_layout::Q8_GEMM_T1_MIN_SPLIT_BLOCKS;

    #[test]
    fn parse_kfd_cu_count_reads_gpu_and_skips_cpu() {
        let cpu_node = "simd_count 0\nsimd_per_cu 0\ngfx_target_version 0\n";
        assert_eq!(parse_kfd_cu_count(cpu_node), None);
        let gfx1150 = "simd_count 32\nsimd_per_cu 2\ngfx_target_version 110500\n";
        assert_eq!(parse_kfd_cu_count(gfx1150), Some(16));
        let gfx1151 = "simd_count 80\nsimd_per_cu 2\ngfx_target_version 110501\n";
        assert_eq!(parse_kfd_cu_count(gfx1151), Some(40));
    }

    #[test]
    fn t1_split_floor_preserves_halo_and_scales_compact_gpu() {
        assert_eq!(
            t1_min_split_blocks_for_cus(Some(40)),
            Q8_GEMM_T1_MIN_SPLIT_BLOCKS
        );
        assert_eq!(
            t1_min_split_blocks_for_cus(None),
            Q8_GEMM_T1_MIN_SPLIT_BLOCKS
        );
        assert_eq!(t1_min_split_blocks_for_cus(Some(16)), 19);
        assert_eq!(t1_min_split_blocks_for_cus(Some(12)), 16);
    }
}

pub fn try_gemm_bf16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let is_rdna = can_use_hiprtc(dev);
    let is_cdna = !is_rdna && can_use_cdna_mfma(dev) && hiprtc_gemm_enabled();
    let k_align = if is_cdna { 32 } else { 64 };
    if (!is_rdna && !is_cdna) || batch < 32 || rows < 32 || !cols.is_multiple_of(k_align) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = if is_cdna {
        if !rt.has_mfma() || !rt.has_fn("gemm_bf16_cdna_mfma_64x64_bk32") {
            return false;
        }
        ("gemm_bf16_cdna_mfma_64x64_bk32", grid_64x64(batch, rows))
    } else {
        if !rt.has_wmma() || !rt.has_fn("gemm_bf16_128x128_bk64") {
            return false;
        }
        ("gemm_bf16_128x128_bk64", grid_128x128(batch, rows))
    };
    let inputs = [x.handle.clone(), w_packed.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, w_ptr], y_ptr, scratch| {
                let x_bf16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_bf16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_bf16_vec4 failed"))?;
                let mut p_x = x_bf16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_bf16 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_f16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    let is_rdna = can_use_hiprtc(dev);
    let is_cdna = !is_rdna && can_use_cdna_mfma(dev) && hiprtc_gemm_enabled();
    let k_align = if is_cdna { 32 } else { 64 };
    if (!is_rdna && !is_cdna) || batch < 32 || rows < 32 || !cols.is_multiple_of(k_align) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = if is_cdna {
        if !rt.has_mfma() || !rt.has_fn("gemm_f16_cdna_mfma_64x64_bk32") {
            return false;
        }
        ("gemm_f16_cdna_mfma_64x64_bk32", grid_64x64(batch, rows))
    } else {
        if !rt.has_wmma() || !rt.has_fn("gemm_f16_128x128_bk64") {
            return false;
        }
        ("gemm_f16_128x128_bk64", grid_128x128(batch, rows))
    };
    let inputs = [x.handle.clone(), w_packed.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, w_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    1.0f32,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_w = w_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_f16 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
