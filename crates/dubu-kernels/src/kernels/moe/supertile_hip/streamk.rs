//! HIPRTC runtime loader and launchers for Stream-K super-tile kernels.

#[cfg(all(feature = "hip", target_os = "linux"))]
use crate::kernels::backend::{Device, GpuBuffer};

#[cfg(all(feature = "hip", target_os = "linux"))]
pub(super) mod streamk_launch {
    use super::Device;
    use super::GpuBuffer;
    use crate::kernels::hiprtc::ffi::{
        HIP_SUCCESS, HipApi, HipDevicePtr, HipFunction, HipModule, HipStream, detect_gfx_arch,
        get_api,
    };
    use crate::kernels::hiprtc::kernels::HIPRTC_KERNEL_SRC;
    use cubecl::hip::compute::HipServer;
    use cubecl::server::{Handle, ServerError};
    use std::ffi::{c_int, c_void};
    use std::sync::OnceLock;

    struct StreamKRuntime {
        api: &'static HipApi,
        _module: HipModule,
        f_stage1: HipFunction,
        f_stage2: HipFunction,
    }

    // SAFETY: module/function handles and HipApi pointers are process-global and immutable.
    unsafe impl Send for StreamKRuntime {}
    unsafe impl Sync for StreamKRuntime {}

    fn streamk_err(reason: &'static str) -> ServerError {
        ServerError::Generic {
            reason: reason.into(),
            backtrace: Default::default(),
        }
    }

    fn get_fn(api: &HipApi, module: HipModule, name: &str) -> Option<HipFunction> {
        let cname = std::ffi::CString::new(name).ok()?;
        let mut f: HipFunction = std::ptr::null_mut();
        let rc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
        (rc == HIP_SUCCESS && !f.is_null()).then_some(f)
    }

    fn runtime() -> Option<&'static StreamKRuntime> {
        static RT: OnceLock<Option<StreamKRuntime>> = OnceLock::new();
        RT.get_or_init(|| {
            let api = get_api()?;
            let arch = detect_gfx_arch()?;
            if !arch.starts_with("gfx11") && !arch.starts_with("gfx12") {
                return None;
            }
            let hsaco = api
                .compile_hsaco_strict(HIPRTC_KERNEL_SRC, "dubu_hiprtc_streamk.cpp", &arch)
                .ok()?;
            let mut module: HipModule = std::ptr::null_mut();
            let rc =
                unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
            if rc != HIP_SUCCESS || module.is_null() {
                return None;
            }
            let f_stage1 = get_fn(
                api,
                module,
                "moe_supertile_streamk_stage1_flat16x64_wmma_i8",
            )?;
            let f_stage2 = get_fn(
                api,
                module,
                "moe_supertile_streamk_stage2_lds64x128_wmma_i8",
            )?;
            Some(StreamKRuntime {
                api,
                _module: module,
                f_stage1,
                f_stage2,
            })
        })
        .as_ref()
    }

    fn enqueue_streamk<const N: usize, const M: usize, F>(
        dev: &Device,
        inputs: &[Handle; N],
        outputs: &[Handle; M],
        launch: F,
    ) -> bool
    where
        F: FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ()>
            + Send
            + 'static,
    {
        let in_capture_window = dev.is_capturing();
        let ok = unsafe {
            dev.client.enqueue_external::<HipServer, ()>(
                inputs,
                outputs,
                move |stream, reads, writes, capturing| {
                    if in_capture_window && !capturing {
                        return Ok(());
                    }
                    let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                    let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                    if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                        return Err(streamk_err("streamk received null device pointer"));
                    }
                    launch(stream.cast(), ins, outs)
                        .map_err(|()| streamk_err("streamk kernel launch failed"))
                },
            )
        }
        .is_ok();
        if ok {
            dev.record_launch();
        }
        ok
    }

    unsafe fn launch_kernel(
        rt: &StreamKRuntime,
        func: HipFunction,
        stream: HipStream,
        grid_x: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), ()> {
        let rc = unsafe {
            (rt.api.hip_module_launch_kernel)(
                func,
                grid_x,
                1,
                1,
                256,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        (rc == HIP_SUCCESS).then_some(()).ok_or(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels::moe::supertile_hip) fn launch_stage1_flat(
        dev: &Device,
        gate_hi: &GpuBuffer,
        gate_lo: &GpuBuffer,
        gate_sc: &GpuBuffer,
        up_hi: &GpuBuffer,
        up_lo: &GpuBuffer,
        up_sc: &GpuBuffer,
        x_q8_qs: &GpuBuffer,
        x_q8_scales: &GpuBuffer,
        super_meta: &GpuBuffer,
        super_count: &GpuBuffer,
        act_q8_qs: &GpuBuffer,
        act_q8_scales: &GpuBuffer,
        d_ff: usize,
        h: usize,
        k_used: usize,
        gu_bp_stride_u32: usize,
        gu_sc_stride_u32: usize,
        grid_tiles: usize,
    ) -> bool {
        if !crate::kernels::hiprtc::can_use_hiprtc_in_graph(dev)
            || !h.is_multiple_of(128)
            || !d_ff.is_multiple_of(128)
            || d_ff < 128
            || h == 0
            || k_used == 0
            || grid_tiles == 0
        {
            return false;
        }
        let Some(rt) = runtime() else {
            return false;
        };
        let nb_blocks = d_ff / 64;
        let Some(grid_x) = nb_blocks
            .checked_mul(grid_tiles)
            .and_then(|v| u32::try_from(v).ok())
        else {
            return false;
        };
        let inputs = [
            gate_hi.handle.clone(),
            gate_lo.handle.clone(),
            gate_sc.handle.clone(),
            up_hi.handle.clone(),
            up_lo.handle.clone(),
            up_sc.handle.clone(),
            x_q8_qs.handle.clone(),
            x_q8_scales.handle.clone(),
            super_meta.handle.clone(),
            super_count.handle.clone(),
        ];
        let outputs = [act_q8_qs.handle.clone(), act_q8_scales.handle.clone()];
        enqueue_streamk(dev, &inputs, &outputs, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_sm = ins[8];
            let mut p_tc = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = gu_bp_stride_u32 as u32;
            let mut p_scs = gu_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 18] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            unsafe { launch_kernel(rt, rt.f_stage1, stream, grid_x, &mut params) }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::kernels::moe::supertile_hip) fn launch_stage2_lds(
        dev: &Device,
        down_hi: &GpuBuffer,
        down_lo: &GpuBuffer,
        down_sc: &GpuBuffer,
        act_q8_qs: &GpuBuffer,
        act_q8_scales: &GpuBuffer,
        super_meta: &GpuBuffer,
        super_count: &GpuBuffer,
        top_w: &GpuBuffer,
        out_buf: &GpuBuffer,
        h: usize,
        d_ff: usize,
        k_used: usize,
        dn_bp_stride_u32: usize,
        dn_sc_stride_u32: usize,
        grid_tiles: usize,
        use_atomic_reduce: bool,
    ) -> bool {
        if !crate::kernels::hiprtc::can_use_hiprtc_in_graph(dev)
            || !h.is_multiple_of(128)
            || !d_ff.is_multiple_of(128)
            || d_ff < 128
            || h == 0
            || k_used == 0
            || grid_tiles == 0
        {
            return false;
        }
        let Some(rt) = runtime() else {
            return false;
        };
        let nb_blocks = h / 128;
        let Some(grid_x) = nb_blocks
            .checked_mul(grid_tiles)
            .and_then(|v| u32::try_from(v).ok())
        else {
            return false;
        };
        let inputs = [
            down_hi.handle.clone(),
            down_lo.handle.clone(),
            down_sc.handle.clone(),
            act_q8_qs.handle.clone(),
            act_q8_scales.handle.clone(),
            super_meta.handle.clone(),
            super_count.handle.clone(),
            top_w.handle.clone(),
        ];
        let outputs = [out_buf.handle.clone()];
        enqueue_streamk(dev, &inputs, &outputs, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_sm = ins[5];
            let mut p_tc = ins[6];
            let mut p_tw = ins[7];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = dn_bp_stride_u32 as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut p_atm = use_atomic_reduce as c_int;
            let mut params: [*mut c_void; 16] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
                (&mut p_atm as *mut c_int).cast(),
            ];
            unsafe { launch_kernel(rt, rt.f_stage2, stream, grid_x, &mut params) }
        })
    }
}
