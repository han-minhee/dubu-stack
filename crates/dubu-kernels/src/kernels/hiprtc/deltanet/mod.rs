use super::*;

mod fused_mlp;
mod hc_norm;
#[cfg(test)]
mod tests;

pub use fused_mlp::*;
pub use hc_norm::*;

#[inline]
pub(super) fn qwen4_deltanet_b1_hiprtc_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DUBU_HIPRTC_DN_B1")
            .ok()
            .as_deref()
            .map(str::trim)
            != Some("0")
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct DubuPtrTable64 {
    ptrs: [u64; 64],
}

/// Multi-slot batched HIPRTC causal dilated depthwise Conv1D + optional SiLU.
/// Collapses up to 64 per-slot `conv_state` updates into 1 launch per chunk via by-value kernarg
/// pointer table (`DubuPtrTable64`).
#[allow(clippy::too_many_arguments)]
pub fn try_ssm_conv1d_batched_w32(
    dev: &Device,
    x: &GpuBuffer,
    conv_states: &[&GpuBuffer],
    conv_weight: &GpuBuffer,
    out: &GpuBuffer,
    x_stride: usize,
    channels: usize,
    kernel_size: usize,
    dilation: usize,
    apply_silu: bool,
) -> bool {
    let batch = conv_states.len();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || channels == 0
        || kernel_size == 0
        || dilation == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("ssm_conv1d_batched_w32") {
        return false;
    }
    let inputs = [x.handle.clone(), conv_weight.handle.clone()];
    for chunk_start in (0..batch).step_by(64) {
        let chunk = &conv_states[chunk_start..(chunk_start + 64).min(batch)];
        let chunk_len = chunk.len();
        let mut outputs = Vec::with_capacity(1 + chunk_len);
        outputs.push(out.handle.clone());
        for s in chunk {
            outputs.push(s.handle.clone());
        }
        let grid = ((channels as u32).div_ceil(256), chunk_len as u32, 1);
        let ok = unsafe {
            enqueue_noscratch_dyn(dev, &inputs, &outputs, true, move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_w = ins[1];
                let mut p_out = outs[0];
                let mut tbl = DubuPtrTable64 { ptrs: [0u64; 64] };
                for (i, &ptr) in outs[1..1 + chunk_len].iter().enumerate() {
                    tbl.ptrs[i] = ptr as u64;
                }
                let mut p_roff = chunk_start as c_int;
                let mut p_xs = x_stride as c_int;
                let mut p_ch = channels as c_int;
                let mut p_ks = kernel_size as c_int;
                let mut p_dil = dilation as c_int;
                let mut p_silu = apply_silu as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut tbl as *mut DubuPtrTable64).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_roff as *mut c_int).cast(),
                    (&mut p_xs as *mut c_int).cast(),
                    (&mut p_ch as *mut c_int).cast(),
                    (&mut p_ks as *mut c_int).cast(),
                    (&mut p_dil as *mut c_int).cast(),
                    (&mut p_silu as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "ssm_conv1d_batched_w32",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("ssm_conv1d_batched_w32 failed"))
            })
        };
        if !ok {
            return false;
        }
        dev.record_launch();
    }
    true
}

/// Zero-LDS multi-slot batched Wave32 HIPRTC DeltaNet Conv1D + SiLU + Q/K/V split + head L2-norm.
/// Collapses up to 64 per-slot `conv_state` updates into 1 launch per chunk.
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_conv1d_split_l2norm_batched_w32(
    dev: &Device,
    x: &GpuBuffer,
    conv_states: &[&GpuBuffer],
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    x_stride: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) -> bool {
    let batch = conv_states.len();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || n_k_heads == 0
        || n_v_heads == 0
        || d_k == 0
        || d_v == 0
        || d_k > 128
        || d_v > 128
        || kernel_size == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("deltanet_conv1d_split_l2norm_batched_w32") {
        return false;
    }
    let conv_ch = 2 * n_k_heads * d_k + n_v_heads * d_v;
    let inputs = [x.handle.clone(), conv_weight.handle.clone()];
    for chunk_start in (0..batch).step_by(64) {
        let chunk = &conv_states[chunk_start..(chunk_start + 64).min(batch)];
        let chunk_len = chunk.len();
        let mut outputs = Vec::with_capacity(3 + chunk_len);
        outputs.push(q_out.handle.clone());
        outputs.push(k_out.handle.clone());
        outputs.push(v_out.handle.clone());
        for s in chunk {
            outputs.push(s.handle.clone());
        }
        let grid = ((2 * n_k_heads + n_v_heads) as u32, chunk_len as u32, 1);
        let ok = unsafe {
            enqueue_noscratch_dyn(dev, &inputs, &outputs, true, move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_w = ins[1];
                let mut p_q = outs[0];
                let mut p_k = outs[1];
                let mut p_v = outs[2];
                let mut tbl = DubuPtrTable64 { ptrs: [0u64; 64] };
                for (i, &ptr) in outs[3..3 + chunk_len].iter().enumerate() {
                    tbl.ptrs[i] = ptr as u64;
                }
                let mut p_roff = chunk_start as c_int;
                let mut p_xs = x_stride as c_int;
                let mut p_ch = conv_ch as c_int;
                let mut p_nkh = n_k_heads as c_int;
                let mut p_nvh = n_v_heads as c_int;
                let mut p_dk = d_k as c_int;
                let mut p_dv = d_v as c_int;
                let mut p_ks = kernel_size as c_int;
                let mut p_eps = eps;
                let mut params: [*mut c_void; 15] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut tbl as *mut DubuPtrTable64).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_q as *mut HipDevicePtr).cast(),
                    (&mut p_k as *mut HipDevicePtr).cast(),
                    (&mut p_v as *mut HipDevicePtr).cast(),
                    (&mut p_roff as *mut c_int).cast(),
                    (&mut p_xs as *mut c_int).cast(),
                    (&mut p_ch as *mut c_int).cast(),
                    (&mut p_nkh as *mut c_int).cast(),
                    (&mut p_nvh as *mut c_int).cast(),
                    (&mut p_dk as *mut c_int).cast(),
                    (&mut p_dv as *mut c_int).cast(),
                    (&mut p_ks as *mut c_int).cast(),
                    (&mut p_eps as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "deltanet_conv1d_split_l2norm_batched_w32",
                    grid,
                    (32, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("deltanet_conv1d_split_l2norm_batched_w32 failed"))
            })
        };
        if !ok {
            return false;
        }
        dev.record_launch();
    }
    true
}

/// Zero-LDS software-pipelined Wave32 `float4` multi-slot batched Gated DeltaNet recurrent step
/// (`d_k == 128`, `d_v % 8 == 0`) with fused beta/g gates. Collapses up to 64 per-slot `ssm_state`
/// updates into 1 launch per chunk.
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_step_128_fused_gates_batched_w32(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_in: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_states: &[&GpuBuffer],
    dn_out: &GpuBuffer,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
) -> bool {
    let batch = ssm_states.len();
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || d_k != 128
        || n_k_heads == 0
        || n_v_heads == 0
        || d_v == 0
        || !d_v.is_multiple_of(8)
        || !q.len.is_multiple_of(4)
        || !k.len.is_multiple_of(4)
        || ssm_states.iter().any(|s| !s.len.is_multiple_of(4))
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("deltanet_step_128_fused_gates_batched_w32") {
        return false;
    }
    let inputs = [
        q.handle.clone(),
        k.handle.clone(),
        v.handle.clone(),
        beta_in.handle.clone(),
        dt_bias.handle.clone(),
        ssm_a.handle.clone(),
    ];
    for chunk_start in (0..batch).step_by(64) {
        let chunk = &ssm_states[chunk_start..(chunk_start + 64).min(batch)];
        let chunk_len = chunk.len();
        let mut outputs = Vec::with_capacity(1 + chunk_len);
        outputs.push(dn_out.handle.clone());
        for s in chunk {
            outputs.push(s.handle.clone());
        }
        let grid = (n_v_heads as u32, chunk_len as u32, 1);
        let ok = unsafe {
            enqueue_noscratch_dyn(dev, &inputs, &outputs, true, move |stream, ins, outs| {
                let mut p_q = ins[0];
                let mut p_k = ins[1];
                let mut p_v = ins[2];
                let mut p_ba = ins[3];
                let mut p_dt = ins[4];
                let mut p_a = ins[5];
                let mut p_out = outs[0];
                let mut tbl = DubuPtrTable64 { ptrs: [0u64; 64] };
                for (i, &ptr) in outs[1..1 + chunk_len].iter().enumerate() {
                    tbl.ptrs[i] = ptr as u64;
                }
                let mut p_roff = chunk_start as c_int;
                let mut p_nkh = n_k_heads as c_int;
                let mut p_nvh = n_v_heads as c_int;
                let mut p_dv = d_v as c_int;
                let mut p_qsc = q_scale;
                let mut p_bo = ba_offset as c_int;
                let mut p_bs = ba_stride as c_int;
                let mut params: [*mut c_void; 15] = [
                    (&mut p_q as *mut HipDevicePtr).cast(),
                    (&mut p_k as *mut HipDevicePtr).cast(),
                    (&mut p_v as *mut HipDevicePtr).cast(),
                    (&mut p_ba as *mut HipDevicePtr).cast(),
                    (&mut p_dt as *mut HipDevicePtr).cast(),
                    (&mut p_a as *mut HipDevicePtr).cast(),
                    (&mut tbl as *mut DubuPtrTable64).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_roff as *mut c_int).cast(),
                    (&mut p_nkh as *mut c_int).cast(),
                    (&mut p_nvh as *mut c_int).cast(),
                    (&mut p_dv as *mut c_int).cast(),
                    (&mut p_qsc as *mut f32).cast(),
                    (&mut p_bo as *mut c_int).cast(),
                    (&mut p_bs as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "deltanet_step_128_fused_gates_batched_w32",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("deltanet_step_128_fused_gates_batched_w32 failed"))
            })
        };
        if !ok {
            return false;
        }
        dev.record_launch();
    }
    true
}

/// Zero-LDS Wave32 HIPRTC `B=1` DeltaNet causal depthwise Conv1D + SiLU + Q/K/V split + head L2-norm.
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_conv1d_split_l2norm_b1_w32(
    dev: &Device,
    x: &GpuBuffer,
    conv_state: &GpuBuffer,
    conv_weight: &GpuBuffer,
    q_out: &GpuBuffer,
    k_out: &GpuBuffer,
    v_out: &GpuBuffer,
    conv_ch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    kernel_size: usize,
    eps: f32,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || n_k_heads == 0
        || n_v_heads == 0
        || d_k == 0
        || d_v == 0
        || d_k > 128
        || d_v > 128
        || kernel_size == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("deltanet_conv1d_split_l2norm_b1_w32") {
        return false;
    }
    let inputs = [x.handle.clone(), conv_weight.handle.clone()];
    let outputs = [
        conv_state.handle.clone(),
        q_out.handle.clone(),
        k_out.handle.clone(),
        v_out.handle.clone(),
    ];
    let grid = ((2 * n_k_heads + n_v_heads) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_w = ins[1];
            let mut p_cs = outs[0];
            let mut p_q = outs[1];
            let mut p_k = outs[2];
            let mut p_v = outs[3];
            let mut p_ch = conv_ch as c_int;
            let mut p_nkh = n_k_heads as c_int;
            let mut p_nvh = n_v_heads as c_int;
            let mut p_dk = d_k as c_int;
            let mut p_dv = d_v as c_int;
            let mut p_ks = kernel_size as c_int;
            let mut p_eps = eps;
            let mut params: [*mut c_void; 13] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_cs as *mut HipDevicePtr).cast(),
                (&mut p_w as *mut HipDevicePtr).cast(),
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_k as *mut HipDevicePtr).cast(),
                (&mut p_v as *mut HipDevicePtr).cast(),
                (&mut p_ch as *mut c_int).cast(),
                (&mut p_nkh as *mut c_int).cast(),
                (&mut p_nvh as *mut c_int).cast(),
                (&mut p_dk as *mut c_int).cast(),
                (&mut p_dv as *mut c_int).cast(),
                (&mut p_ks as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "deltanet_conv1d_split_l2norm_b1_w32",
                grid,
                (32, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("deltanet_conv1d_split_l2norm_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Software-pipelined Wave32 `float4` `B=1` Gated DeltaNet recurrent step (`d_k == 128`, `d_v % 32 == 0`, `d_v <= 256`)
/// + fused beta/g gates + per-head RMSNorm * sigmoid(z) + optional FWHT-32 + Q8_1 (with optional block sums).
/// Graph-capture safe via `enqueue_noscratch(..., allow_capture=true)`.
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_step_128_norm_q8_1_b1_w32(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_in: &GpuBuffer,
    dt_bias: &GpuBuffer,
    ssm_a: &GpuBuffer,
    ssm_state: &GpuBuffer,
    norm_w: &GpuBuffer,
    z: &GpuBuffer,
    dn_out: Option<&GpuBuffer>,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: Option<&GpuBuffer>,
    n_k_heads: usize,
    n_v_heads: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    z_offset: usize,
    eps: f32,
    apply_fwht: bool,
    write_q8_1: bool,
) -> bool {
    if !qwen4_deltanet_b1_hiprtc_enabled()
        || !can_use_hiprtc_in_graph(dev)
        || n_k_heads == 0
        || n_v_heads == 0
        || d_v == 0
        || d_v > 256
        || !d_v.is_multiple_of(32)
        || !q.len.is_multiple_of(4)
        || !k.len.is_multiple_of(4)
        || !ssm_state.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("deltanet_step_128_norm_q8_1_b1_w32") {
        return false;
    }
    let write_sums = write_q8_1 && x_q8_sums.is_some();
    let write_f32 = dn_out.is_some();
    let flags = (apply_fwht as c_int)
        | ((write_sums as c_int) << 1)
        | ((write_f32 as c_int) << 2)
        | ((write_q8_1 as c_int) << 3);
    let dn_buf = dn_out.unwrap_or(x_q8_scales);
    let sums_buf = x_q8_sums.unwrap_or(x_q8_qs);
    let inputs = [
        q.handle.clone(),
        k.handle.clone(),
        v.handle.clone(),
        beta_in.handle.clone(),
        dt_bias.handle.clone(),
        ssm_a.handle.clone(),
        norm_w.handle.clone(),
        z.handle.clone(),
    ];
    let outputs = [
        ssm_state.handle.clone(),
        dn_buf.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        sums_buf.handle.clone(),
    ];
    let grid = (n_v_heads as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_q = ins[0];
            let mut p_k = ins[1];
            let mut p_v = ins[2];
            let mut p_ba = ins[3];
            let mut p_dt = ins[4];
            let mut p_a = ins[5];
            let mut p_nw = ins[6];
            let mut p_z = ins[7];
            let mut p_st = outs[0];
            let mut p_do = outs[1];
            let mut p_qs = outs[2];
            let mut p_sc = outs[3];
            let mut p_sm = outs[4];
            let mut p_nkh = n_k_heads as c_int;
            let mut p_nvh = n_v_heads as c_int;
            let mut p_dv = d_v as c_int;
            let mut p_qsc = q_scale;
            let mut p_bo = ba_offset as c_int;
            let mut p_zo = z_offset as c_int;
            let mut p_eps = eps;
            let mut p_fl = flags;
            let mut params: [*mut c_void; 21] = [
                (&mut p_q as *mut HipDevicePtr).cast(),
                (&mut p_k as *mut HipDevicePtr).cast(),
                (&mut p_v as *mut HipDevicePtr).cast(),
                (&mut p_ba as *mut HipDevicePtr).cast(),
                (&mut p_dt as *mut HipDevicePtr).cast(),
                (&mut p_a as *mut HipDevicePtr).cast(),
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_nw as *mut HipDevicePtr).cast(),
                (&mut p_z as *mut HipDevicePtr).cast(),
                (&mut p_do as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_nkh as *mut c_int).cast(),
                (&mut p_nvh as *mut c_int).cast(),
                (&mut p_dv as *mut c_int).cast(),
                (&mut p_qsc as *mut f32).cast(),
                (&mut p_bo as *mut c_int).cast(),
                (&mut p_zo as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_fl as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "deltanet_step_128_norm_q8_1_b1_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("deltanet_step_128_norm_q8_1_b1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}
