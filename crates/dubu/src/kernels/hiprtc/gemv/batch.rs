use super::*;

/// HIPRTC Wave32 batched (`B=2..=8`) raw GGML `Q4_K x f32` (pre-quantized `Q8_1`+sums) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_q4k_direct_f32_batch_sdot4(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 256
        || !cols.is_multiple_of(256)
        || !raw_u32.len.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [raw_u32.handle.clone(), x.handle.clone()];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [raw_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_raw = raw_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_raw as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemv_q4k_direct_q8_1_batch_sdot4_w32",
                    g_grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_q4k_direct_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 batched (`B=2..=8`) `UProg24 x f32_rot` (pre-quantized `Q8_1`+sums) `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_f32_batch_sdot4(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    batch: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 32
        || !cols.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [hi_ptr, lo_ptr, sc_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_hi = hi_ptr;
                let mut p_lo = lo_ptr;
                let mut p_sc = sc_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemv_uprog24_q8_1_batch_sdot4_w32",
                    g_grid,
                    (128, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("gemv_uprog24_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 batched (`B=2..=8`) `UProg45`/`UProg46`/`U8H` (`fmt_id in 3|4|5`) x pre-quantized `Q8_1`+sums `sudot4` GEMV.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_rq_f32_batch_sdot4(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    let kname = match fmt_id {
        3 => "gemv_rq_fmt3_q8_1_batch_sdot4_w32",
        4 => "gemv_rq_fmt4_q8_1_batch_sdot4_w32",
        5 => "gemv_rq_fmt5_q8_1_batch_sdot4_w32",
        _ => return false,
    };
    if !can_use_hiprtc(dev)
        || !(2..=8).contains(&batch)
        || rows == 0
        || cols < 32
        || !cols.is_multiple_of(32)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let total_blocks = batch * (cols / 32);
    let qs_bytes = (total_blocks * 32).next_multiple_of(16);
    let sc_bytes = (total_blocks * 4).next_multiple_of(16);
    let sum_bytes = (total_blocks * 4).next_multiple_of(16);
    let scratch_bytes = qs_bytes + sc_bytes + sum_bytes;
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        x_rot.handle.clone(),
    ];
    let q_grid = (total_blocks.div_ceil(8) as u32, 1, 1);
    let g_grid = (rows.div_ceil(2).div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [pa_ptr, pb_ptr, sc_ptr, x_ptr], out_ptr, scratch| {
                let mut p_xq = scratch;
                let mut p_xs = scratch.add(qs_bytes);
                let mut p_xsum = scratch.add(qs_bytes + sc_bytes);
                let mut p_x = x_ptr;
                let mut p_tb = total_blocks as c_int;
                let mut qparams: [*mut c_void; 5] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_tb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_sums_w32",
                    q_grid,
                    (256, 1, 1),
                    &mut qparams,
                )
                .map_err(|()| hiprtc_err("quantize_f32_to_q8_1_sums_w32 failed"))?;

                let mut p_pa = pa_ptr;
                let mut p_pb = pb_ptr;
                let mut p_sc = sc_ptr;
                let mut p_out = out_ptr;
                let mut p_r = rows as c_int;
                let mut p_c = cols as c_int;
                let mut p_b = batch as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_pa as *mut HipDevicePtr).cast(),
                    (&mut p_pb as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_xsum as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_r as *mut c_int).cast(),
                    (&mut p_c as *mut c_int).cast(),
                    (&mut p_b as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, g_grid, (128, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("gemv_rq_q8_1_batch_sdot4_w32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
