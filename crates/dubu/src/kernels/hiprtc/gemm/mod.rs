use super::*;

mod i8_wmma;
mod t1;
mod wmma;

pub(super) use i8_wmma::q8_1_scratch_layout;
pub use i8_wmma::{
    try_gemm_q8_0_soa_gate_up_act_i8_from_f32, try_gemm_q8_0_soa_gate_up_act_preq_i8,
    try_gemm_q8_0_soa_i8_from_f32, try_gemm_q8_0_soa_preq_i8, try_gemm_rq_i8_from_f32,
    try_gemm_uprog24_i8_from_f32,
};
pub use t1::{try_gemm_q8_0_t1, try_gemm_q8_0_t1_gate_up_c, try_gemm_q8_0_t1_gate_up_c_preact};
pub use wmma::{
    try_gemm_q4k_direct, try_gemm_q4k_direct_gate_up_swiglu, try_gemm_q6k_soa,
    try_gemm_q6k_soa_gate_up_swiglu, try_gemm_q8_0_soa, try_gemm_q8_0_soa_gate_up_act,
    try_gemm_rq_64x128, try_gemm_uprog24_64x128,
};

pub fn try_gemm_bf16_packed(
    dev: &Device,
    w_packed: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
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
                rt.launch_on_stream(
                    stream,
                    "gemm_bf16_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_bf16_128x128_bk64 failed"))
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
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(64) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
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
                rt.launch_on_stream(
                    stream,
                    "gemm_f16_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_f16_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}
