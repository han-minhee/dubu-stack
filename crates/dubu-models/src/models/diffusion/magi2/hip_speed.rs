use super::*;

// ---------------------------------------------------------------------------
// MAGI-2 Speed-Quant Linear Modes: FP8 E4M3FN (sc*256 bit-exact) & W8A8 INT8
// ---------------------------------------------------------------------------

/// Speed/memory precision tier for MAGI-2 DiT linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Magi2LinearMode {
    F32,
    Fp8E4M3,
    W8A8Int8,
}

/// Bit-exact FP8 E4M3FN byte -> FP32 value (`NaN` bytes `0x7F`/`0xFF` map to `0.0`).
#[inline]
pub fn decode_fp8_e4m3_byte(b: u8) -> f32 {
    if (b & 0x7F) == 0x7F {
        return 0.0;
    }
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    let mag = if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6)
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    sign * mag
}

/// Bit-exact 2-op FP8 E4M3FN -> `2^-8 * FP16` bit pattern (`sc * 256.0` in epilogue).
#[inline]
pub fn fp8_e4m3_to_f16_x256_bits(b: u8) -> u16 {
    if (b & 0x7F) == 0x7F {
        return 0;
    }
    (((b as u16) & 0x80) << 8) | (((b as u16) & 0x7F) << 7)
}

#[inline]
fn encode_fp8_e4m3_byte(val: f32) -> u8 {
    if !val.is_finite() || val == 0.0 {
        return 0;
    }
    let sign = if val < 0.0 { 0x80u8 } else { 0x00u8 };
    let a = val.abs().min(448.0);
    let mut best_code = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=126u8 {
        let e = (decode_fp8_e4m3_byte(code) - a).abs();
        if e < best_err {
            best_err = e;
            best_code = code;
        }
    }
    sign | best_code
}

/// Per-row quantize `[rows, cols]` FP32 weights into packed FP8 E4M3FN (`u8` × 4 per `u32`).
pub fn encode_fp8_e4m3_rows(w: &[f32], rows: usize, cols: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(w.len() == rows * cols, "fp8 weight len mismatch");
    ensure!(cols.is_multiple_of(4), "fp8 cols must be divisible by 4");
    let words_per_row = cols / 4;
    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for (wi, d) in dst.iter_mut().enumerate() {
            let b0 = encode_fp8_e4m3_byte(row[wi * 4] * inv) as u32;
            let b1 = encode_fp8_e4m3_byte(row[wi * 4 + 1] * inv) as u32;
            let b2 = encode_fp8_e4m3_byte(row[wi * 4 + 2] * inv) as u32;
            let b3 = encode_fp8_e4m3_byte(row[wi * 4 + 3] * inv) as u32;
            *d = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    Ok((packed, scales))
}

/// Per-row quantize `[rows, cols]` FP32 weights into packed signed INT8 (`i8` × 4 per `u32`).
pub fn encode_w8_int8_rows(w: &[f32], rows: usize, cols: usize) -> Result<(Vec<u32>, Vec<f32>)> {
    ensure!(w.len() == rows * cols, "int8 weight len mismatch");
    ensure!(cols.is_multiple_of(4), "int8 cols must be divisible by 4");
    let words_per_row = cols / 4;
    let mut packed = vec![0u32; rows * words_per_row];
    let mut scales = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let max_abs = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let inv = 1.0 / scale;
        scales[r] = scale;
        let dst = &mut packed[r * words_per_row..(r + 1) * words_per_row];
        for (wi, d) in dst.iter_mut().enumerate() {
            let q0 = (row[wi * 4] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q1 = (row[wi * 4 + 1] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q2 = (row[wi * 4 + 2] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            let q3 = (row[wi * 4 + 3] * inv).round().clamp(-127.0, 127.0) as i8 as u8 as u32;
            *d = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
    }
    Ok((packed, scales))
}

#[cfg(all(feature = "hip", target_os = "linux"))]
#[allow(dead_code)]
pub(super) mod magi2_speed_hip {
    use std::ffi::{CString, c_int, c_uint, c_void};
    use std::sync::OnceLock;

    use anyhow::{Result, ensure};
    use cubecl::hip::compute::HipServer;
    use cubecl::server::ServerError;

    use dubu_kernels::kernels::hiprtc::ffi::{HipApi, HipDevicePtr, HipFunction, HipModule};
    use dubu_kernels::kernels::{Device, GpuBuffer};

    const HIP_SUCCESS: c_int = 0;

    use super::hip_speed_src::KERNEL_BODY;

    struct Magi2SpeedMod {
        api: &'static HipApi,
        _module: HipModule,
        cvt_f16: HipFunction,
        fp8_gemm: HipFunction,
        quant_i8: HipFunction,
        w8_gemm: HipFunction,
        moe_fp8: HipFunction,
        moe_w8: HipFunction,
    }

    // SAFETY: Compiled HIP module and function handles are process-global and immutable.
    unsafe impl Send for Magi2SpeedMod {}
    unsafe impl Sync for Magi2SpeedMod {}

    fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction, String> {
        let cname = CString::new(name).map_err(|e| e.to_string())?;
        let mut func: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_get_function)(&mut func, module, cname.as_ptr()) };
        if rc != HIP_SUCCESS || func.is_null() {
            return Err(format!("hipModuleGetFunction({name}) failed ({rc})"));
        }
        Ok(func)
    }

    fn get_mod() -> Option<&'static Magi2SpeedMod> {
        static MOD: OnceLock<Option<Magi2SpeedMod>> = OnceLock::new();
        MOD.get_or_init(|| {
            let api = dubu_kernels::kernels::hiprtc::ffi::get_api()?;
            let arch = dubu_kernels::kernels::hiprtc::ffi::detect_gfx_arch()?;
            if !arch.starts_with("gfx11") && !arch.starts_with("gfx120") {
                return None;
            }
            let prelude =
                include_str!("../../../../../dubu-kernels/src/kernels/hiprtc/src/01_prelude.hip");
            let full_src = format!("{prelude}\n{KERNEL_BODY}");
            let hsaco = api
                .compile_hsaco(&full_src, "magi2_speed_wmma.hip", &arch)
                .ok()?;
            let mut module: HipModule = std::ptr::null_mut();
            let rc = unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return None;
            }
            Some(Magi2SpeedMod {
                api,
                _module: module,
                cvt_f16: get_fn(api, module, "magi2_cvt_f32_to_f16_vec4").ok()?,
                fp8_gemm: get_fn(api, module, "magi2_fp8_gemm_128x128_bk64").ok()?,
                quant_i8: get_fn(api, module, "magi2_quant_x_i8_row").ok()?,
                w8_gemm: get_fn(api, module, "magi2_w8_gemm_128x128_bk64").ok()?,
                moe_fp8: get_fn(api, module, "magi2_moe_forward_fp8").ok()?,
                moe_w8: get_fn(api, module, "magi2_moe_forward_w8").ok()?,
            })
        })
        .as_ref()
    }

    fn hip_err(msg: &'static str) -> ServerError {
        ServerError::Generic {
            reason: msg.to_string(),
            backtrace: cubecl::backtrace::BackTrace::capture(),
        }
    }

    pub fn try_fp8_gemm(
        dev: &Device,
        x_f32: &GpuBuffer,
        w_fp8_u32: &GpuBuffer,
        w_scale: &GpuBuffer,
        y_f32: &GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || !dev.supports_cmma_f16_f32
            || m < 32
            || n < 32
            || !k.is_multiple_of(64)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let x_f16 = dev.empty_u32((m * k).div_ceil(2));
        let api = md.api;
        let f_cvt = md.cvt_f16 as usize;
        let f_gemm = md.fp8_gemm as usize;
        let n_vec4 = ((m * k) / 4) as c_uint;
        let gx = (m.div_ceil(128) * n.div_ceil(128)) as c_uint;
        let (mi, ni, ki) = (m as c_int, n as c_int, k as c_int);
        let ok1 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[x_f32.handle.clone()],
                &[x_f16.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 fp8 cvt disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pn = n_vec4;
                    let mut params: [*mut c_void; 3] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pn as *mut c_uint).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_cvt as HipFunction,
                        n_vec4.div_ceil(256).max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_cvt_f32_to_f16_vec4 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok1, "magi2 fp8 cvt enqueue failed");
        let ok2 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[
                    x_f16.handle.clone(),
                    w_fp8_u32.handle.clone(),
                    w_scale.handle.clone(),
                ],
                &[y_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 fp8 gemm disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pw = reads[1].ptr.cast::<c_void>();
                    let mut ps = reads[2].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pn = ni;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 7] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pw as *mut HipDevicePtr).cast(),
                        (&mut ps as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_gemm as HipFunction,
                        gx.max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_fp8_gemm_128x128_bk64 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok2, "magi2 fp8 gemm enqueue failed");
        dev.record_launch();
        dev.record_launch();
        Ok(true)
    }

    pub fn try_w8a8_gemm(
        dev: &Device,
        x_f32: &GpuBuffer,
        w_i8_u32: &GpuBuffer,
        w_scale: &GpuBuffer,
        y_f32: &GpuBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || !dev.supports_cmma_i8_i32
            || m < 32
            || n < 32
            || !k.is_multiple_of(64)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let x_i8 = dev.empty_u32((m * k).div_ceil(4));
        let x_scale = dev.empty_f32(m);
        let api = md.api;
        let f_q = md.quant_i8 as usize;
        let f_gemm = md.w8_gemm as usize;
        let (mi, ni, ki) = (m as c_int, n as c_int, k as c_int);
        let gx_q = m.div_ceil(8).max(1) as c_uint;
        let gx_g = (m.div_ceil(128) * n.div_ceil(128)) as c_uint;
        let ok1 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[x_f32.handle.clone()],
                &[x_i8.handle.clone(), x_scale.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 quant_i8 disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pq = writes[0].ptr.cast::<c_void>();
                    let mut ps = writes[1].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 5] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pq as *mut HipDevicePtr).cast(),
                        (&mut ps as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_q as HipFunction,
                        gx_q,
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_quant_x_i8_row failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok1, "magi2 quant_i8 enqueue failed");
        let ok2 = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &[
                    x_i8.handle.clone(),
                    x_scale.handle.clone(),
                    w_i8_u32.handle.clone(),
                    w_scale.handle.clone(),
                ],
                &[y_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 w8 gemm disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut pxs = reads[1].ptr.cast::<c_void>();
                    let mut pw = reads[2].ptr.cast::<c_void>();
                    let mut pws = reads[3].ptr.cast::<c_void>();
                    let mut py = writes[0].ptr.cast::<c_void>();
                    let mut pm = mi;
                    let mut pn = ni;
                    let mut pk = ki;
                    let mut params: [*mut c_void; 8] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut pxs as *mut HipDevicePtr).cast(),
                        (&mut pw as *mut HipDevicePtr).cast(),
                        (&mut pws as *mut HipDevicePtr).cast(),
                        (&mut py as *mut HipDevicePtr).cast(),
                        (&mut pm as *mut c_int).cast(),
                        (&mut pn as *mut c_int).cast(),
                        (&mut pk as *mut c_int).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        f_gemm as HipFunction,
                        gx_g.max(1),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_w8_gemm_128x128_bk64 failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok2, "magi2 w8 gemm enqueue failed");
        dev.record_launch();
        dev.record_launch();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_moe_quant(
        dev: &Device,
        use_fp8: bool,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_q: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_q: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        if !dubu_kernels::kernels::hiprtc::can_use_hiprtc(dev)
            || d_head > 256
            || d_exp > 256
            || top_k > 16
            || !d_head.is_multiple_of(4)
            || !d_exp.is_multiple_of(4)
        {
            return Ok(false);
        }
        let Some(md) = get_mod() else {
            return Ok(false);
        };
        let api = md.api;
        let func = if use_fp8 { md.moe_fp8 } else { md.moe_w8 } as usize;
        let (r_i, nh_i, ne_i, tk_i, dh_i, de_i) = (
            rows as c_int,
            num_heads as c_int,
            num_experts as c_int,
            top_k as c_int,
            d_head as c_int,
            d_exp as c_int,
        );
        let inputs = [
            x_f32.handle.clone(),
            router_w.handle.clone(),
            expert_bias.handle.clone(),
            w_gate_up_q.handle.clone(),
            s_gate_up.handle.clone(),
            w_down_q.handle.clone(),
            s_down.handle.clone(),
        ];
        let ok = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                &inputs,
                &[out_f32.handle.clone()],
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hip_err("magi2 moe quant disallowed in graph capture"));
                    }
                    let mut px = reads[0].ptr.cast::<c_void>();
                    let mut prw = reads[1].ptr.cast::<c_void>();
                    let mut peb = reads[2].ptr.cast::<c_void>();
                    let mut pgu = reads[3].ptr.cast::<c_void>();
                    let mut psg = reads[4].ptr.cast::<c_void>();
                    let mut pdn = reads[5].ptr.cast::<c_void>();
                    let mut psd = reads[6].ptr.cast::<c_void>();
                    let mut po = writes[0].ptr.cast::<c_void>();
                    let mut pr = r_i;
                    let mut pnh = nh_i;
                    let mut pne = ne_i;
                    let mut ptk = tk_i;
                    let mut pdh = dh_i;
                    let mut pde = de_i;
                    let mut prs = route_scale;
                    let mut params: [*mut c_void; 15] = [
                        (&mut px as *mut HipDevicePtr).cast(),
                        (&mut prw as *mut HipDevicePtr).cast(),
                        (&mut peb as *mut HipDevicePtr).cast(),
                        (&mut pgu as *mut HipDevicePtr).cast(),
                        (&mut psg as *mut HipDevicePtr).cast(),
                        (&mut pdn as *mut HipDevicePtr).cast(),
                        (&mut psd as *mut HipDevicePtr).cast(),
                        (&mut po as *mut HipDevicePtr).cast(),
                        (&mut pr as *mut c_int).cast(),
                        (&mut pnh as *mut c_int).cast(),
                        (&mut pne as *mut c_int).cast(),
                        (&mut ptk as *mut c_int).cast(),
                        (&mut pdh as *mut c_int).cast(),
                        (&mut pde as *mut c_int).cast(),
                        (&mut prs as *mut f32).cast(),
                    ];
                    let rc = (api.hip_module_launch_kernel)(
                        func as HipFunction,
                        rows.max(1) as c_uint,
                        num_heads.max(1) as c_uint,
                        1,
                        32,
                        1,
                        1,
                        0,
                        stream.cast(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    );
                    if rc != HIP_SUCCESS {
                        return Err(hip_err("magi2_moe_forward_quant failed"));
                    }
                    Ok(())
                },
            )
        }
        .is_ok();
        ensure!(ok, "magi2 moe quant enqueue failed");
        dev.record_launch();
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_fp8(
        dev: &Device,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_fp8: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_fp8: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        try_moe_quant(
            dev,
            true,
            x_f32,
            router_w,
            expert_bias,
            w_gate_up_fp8,
            s_gate_up,
            w_down_fp8,
            s_down,
            out_f32,
            rows,
            num_heads,
            num_experts,
            top_k,
            d_head,
            d_exp,
            route_scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_moe_w8(
        dev: &Device,
        x_f32: &GpuBuffer,
        router_w: &GpuBuffer,
        expert_bias: &GpuBuffer,
        w_gate_up_i8: &GpuBuffer,
        s_gate_up: &GpuBuffer,
        w_down_i8: &GpuBuffer,
        s_down: &GpuBuffer,
        out_f32: &GpuBuffer,
        rows: usize,
        num_heads: usize,
        num_experts: usize,
        top_k: usize,
        d_head: usize,
        d_exp: usize,
        route_scale: f32,
    ) -> Result<bool> {
        try_moe_quant(
            dev,
            false,
            x_f32,
            router_w,
            expert_bias,
            w_gate_up_i8,
            s_gate_up,
            w_down_i8,
            s_down,
            out_f32,
            rows,
            num_heads,
            num_experts,
            top_k,
            d_head,
            d_exp,
            route_scale,
        )
    }
}
