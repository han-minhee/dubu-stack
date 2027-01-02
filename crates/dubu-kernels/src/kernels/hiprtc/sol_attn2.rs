//! Native Wave32 WMMA HIPRTC dispatch for Sol-Attn2 bidirectional attention.

use super::*;

#[allow(clippy::too_many_arguments)]
pub fn try_sol_attn2_bidirectional_attention(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    seq: usize,
    heads: usize,
    head_dim: usize,
    beta: f32,
    block_k: usize,
    selected_blocks_out: Option<&GpuBuffer>,
) -> bool {
    if !can_use_hiprtc(dev)
        || seq < 16
        || heads == 0
        || (head_dim != 64 && head_dim != 128)
        || block_k == 0
        || !block_k.is_multiple_of(16)
        || seq < block_k
        || !beta.is_finite()
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_wmma() {
        return false;
    }

    let (pack_qk_name, pack_vt_name, pool_name, attn_name) = if head_dim == 64 {
        (
            "pack_qk_wmma_f16_d64",
            "pack_vt_wmma_f16_d64",
            "sol_attn2_pool_kv_wmma_f16_d64",
            "sol_attn2_wmma_d64",
        )
    } else {
        (
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d128",
            "sol_attn2_pool_kv_wmma_f16_d128",
            "sol_attn2_wmma_d128",
        )
    };

    let Some(nq_pad) = seq.checked_next_multiple_of(16) else {
        return false;
    };
    let Some(nk_pad) = seq.checked_next_multiple_of(64) else {
        return false;
    };
    let num_kb = seq.div_ceil(block_k);
    let Some(num_kb_pad) = num_kb.checked_next_multiple_of(16) else {
        return false;
    };

    let bytes = |n_heads: usize, rows: usize| n_heads.checked_mul(rows)?.checked_mul(head_dim * 2);
    let Some(qkv_bytes) = bytes(heads, nq_pad) else {
        return false;
    };
    let Some(kv_bytes) = bytes(heads, nk_pad) else {
        return false;
    };
    let Some(bar_bytes) = bytes(heads, num_kb_pad) else {
        return false;
    };
    let Some(total_bytes) = qkv_bytes
        .checked_add(kv_bytes)
        .and_then(|s| s.checked_add(kv_bytes))
        .and_then(|s| s.checked_add(bar_bytes))
        .and_then(|s| s.checked_add(bar_bytes))
    else {
        return false;
    };
    if total_bytes == 0 {
        return false;
    }

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let inputs = [q.handle.clone(), k.handle.clone(), v.handle.clone()];
    let mut writes = vec![out.handle.clone(), dev.hiprtc_scratch_handle(total_bytes)];
    let has_sel_out = selected_blocks_out.is_some();
    if let Some(sel_buf) = selected_blocks_out {
        writes.push(sel_buf.handle.clone());
    }

    let ok = unsafe {
        dev.client
            .enqueue_external::<HipServer, ()>(
                &inputs,
                &writes,
                move |stream, reads, writes, capturing| {
                    if capturing {
                        return Err(hiprtc_err("HIPRTC cannot run during graph capture"));
                    }
                    let q_ptr = reads[0].ptr.cast::<c_void>();
                    let k_ptr = reads[1].ptr.cast::<c_void>();
                    let v_ptr = reads[2].ptr.cast::<c_void>();
                    let o_ptr = writes[0].ptr.cast::<c_void>();
                    let base_ptr = writes[1].ptr.cast::<c_void>();
                    let sel_ptr: HipDevicePtr = if has_sel_out {
                        writes[2].ptr.cast::<c_void>()
                    } else {
                        std::ptr::null_mut()
                    };
                    if q_ptr.is_null()
                        || k_ptr.is_null()
                        || v_ptr.is_null()
                        || o_ptr.is_null()
                        || base_ptr.is_null()
                        || (has_sel_out && sel_ptr.is_null())
                    {
                        return Err(hiprtc_err("HIPRTC received a null device pointer"));
                    }
                    let stream: HipStream = stream.cast();

                    let qp_ptr = base_ptr;
                    let kp_ptr = base_ptr.cast::<u8>().add(qkv_bytes).cast::<c_void>();
                    let vp_ptr = base_ptr
                        .cast::<u8>()
                        .add(qkv_bytes + kv_bytes)
                        .cast::<c_void>();
                    let kbar_ptr = base_ptr
                        .cast::<u8>()
                        .add(qkv_bytes + kv_bytes * 2)
                        .cast::<c_void>();
                    let vbar_ptr = base_ptr
                        .cast::<u8>()
                        .add(qkv_bytes + kv_bytes * 2 + bar_bytes)
                        .cast::<c_void>();

                    let mut p_src_q = q_ptr;
                    let mut p_dst_q = qp_ptr;
                    let mut p_mq = seq as c_int;
                    let mut p_nqp = nq_pad as c_int;
                    let mut p_nh = heads as c_int;
                    let mut q_params: [*mut c_void; 5] = [
                        (&mut p_src_q as *mut HipDevicePtr).cast(),
                        (&mut p_dst_q as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                    ];

                    let mut p_src_k = k_ptr;
                    let mut p_dst_k = kp_ptr;
                    let mut p_mkv = seq as c_int;
                    let mut p_nkp = nk_pad as c_int;
                    let mut p_nkv = heads as c_int;
                    let mut k_params: [*mut c_void; 5] = [
                        (&mut p_src_k as *mut HipDevicePtr).cast(),
                        (&mut p_dst_k as *mut HipDevicePtr).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nkp as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                    ];

                    let mut p_src_v = v_ptr;
                    let mut p_dst_v = vp_ptr;
                    let mut v_params: [*mut c_void; 5] = [
                        (&mut p_src_v as *mut HipDevicePtr).cast(),
                        (&mut p_dst_v as *mut HipDevicePtr).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nkp as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                    ];

                    let mut p_pk = k_ptr;
                    let mut p_pv = v_ptr;
                    let mut p_kbar = kbar_ptr;
                    let mut p_vbar = vbar_ptr;
                    let mut p_bk = block_k as c_int;
                    let mut p_nkb = num_kb as c_int;
                    let mut p_nkbp = num_kb_pad as c_int;
                    let mut pool_params: [*mut c_void; 9] = [
                        (&mut p_pk as *mut HipDevicePtr).cast(),
                        (&mut p_pv as *mut HipDevicePtr).cast(),
                        (&mut p_kbar as *mut HipDevicePtr).cast(),
                        (&mut p_vbar as *mut HipDevicePtr).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                        (&mut p_bk as *mut c_int).cast(),
                        (&mut p_nkb as *mut c_int).cast(),
                        (&mut p_nkbp as *mut c_int).cast(),
                    ];

                    let mut p_qp = qp_ptr;
                    let mut p_kp = kp_ptr;
                    let mut p_vp = vp_ptr;
                    let mut p_kb = kbar_ptr;
                    let mut p_vb = vbar_ptr;
                    let mut p_o = o_ptr;
                    let mut p_sel = sel_ptr;
                    let mut p_sc = scale;
                    let mut p_beta = beta;
                    let mut attn_params: [*mut c_void; 18] = [
                        (&mut p_qp as *mut HipDevicePtr).cast(),
                        (&mut p_kp as *mut HipDevicePtr).cast(),
                        (&mut p_vp as *mut HipDevicePtr).cast(),
                        (&mut p_kb as *mut HipDevicePtr).cast(),
                        (&mut p_vb as *mut HipDevicePtr).cast(),
                        (&mut p_o as *mut HipDevicePtr).cast(),
                        (&mut p_sel as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nkp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                        (&mut p_bk as *mut c_int).cast(),
                        (&mut p_nkb as *mut c_int).cast(),
                        (&mut p_nkbp as *mut c_int).cast(),
                        (&mut p_sc as *mut f32).cast(),
                        (&mut p_beta as *mut f32).cast(),
                    ];

                    rt.launch_on_stream(
                        stream,
                        pack_qk_name,
                        ((nq_pad / 16) as u32, heads as u32, 1),
                        (256, 1, 1),
                        &mut q_params,
                    )
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            pack_qk_name,
                            ((nk_pad / 16) as u32, heads as u32, 1),
                            (256, 1, 1),
                            &mut k_params,
                        )
                    })
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            pack_vt_name,
                            (((nk_pad / 16) * (head_dim / 32)) as u32, heads as u32, 1),
                            (64, 1, 1),
                            &mut v_params,
                        )
                    })
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            pool_name,
                            (num_kb_pad as u32, heads as u32, 1),
                            (head_dim as u32, 1, 1),
                            &mut pool_params,
                        )
                    })
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            attn_name,
                            (nq_pad.div_ceil(64) as u32, heads as u32, 1),
                            (128, 1, 1),
                            &mut attn_params,
                        )
                    })
                    .map_err(|()| hiprtc_err("hiprtc sol_attn2 bidirectional attention failed"))
                },
            )
            .is_ok()
    };
    if ok {
        for _ in 0..5 {
            dev.record_launch();
        }
    }
    ok
}
