pub mod ffi;
pub mod kernels;

use crate::kernels::backend::{Device, GpuBuffer};
use cubecl::hip::compute::HipServer;
use cubecl::server::{Handle, ServerError};
use std::collections::HashMap;
use std::ffi::{CString, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use ffi::{
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_HOST_REGISTER_MAPPED,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS, HipApi, HipDevicePtr,
    HipEvent, HipFunction, HipModule, HipStream,
};

#[repr(C, align(64))]
struct DoorbellHost {
    done: u32,
    _pad: u32,
    seq: AtomicU64,
    _rest: [u64; 6],
}

struct UmaDoorbell {
    host_ptr: *mut DoorbellHost,
    dev_ptr: HipDevicePtr,
    state: Mutex<(u64, u32)>,
}

// SAFETY: `UmaDoorbell` lives inside the process-lifetime `HiprtcRuntime` singleton,
// `host_ptr` is heap-allocated and pinned via `hipHostRegister`, and `state` is mutex-guarded.
unsafe impl Send for UmaDoorbell {}
unsafe impl Sync for UmaDoorbell {}

struct HiprtcRuntime {
    api: &'static HipApi,
    _module: HipModule,
    funcs: HashMap<&'static str, HipFunction>,
    sync_event: Mutex<Option<HipEvent>>,
    doorbell: Option<UmaDoorbell>,
    is_gfx11: bool,
}

// SAFETY: `HiprtcRuntime` fields are immutable after init except `sync_event` which is behind a `Mutex`.
unsafe impl Send for HiprtcRuntime {}
unsafe impl Sync for HiprtcRuntime {}

impl HiprtcRuntime {
    fn init(strict: bool) -> Result<Self, String> {
        let api = ffi::get_api().ok_or_else(|| "hiprtc disabled or unavailable".to_owned())?;
        let arch = ffi::detect_gfx_arch()
            .ok_or_else(|| "could not detect AMD gfx_target_version for hiprtc".to_owned())?;
        if !(arch.starts_with("gfx11") || arch.starts_with("gfx12")) {
            return Err(format!("hiprtc WMMA targets gfx11*/gfx12*, got {arch}"));
        }
        let hsaco = if strict {
            api.compile_hsaco_strict(kernels::HIPRTC_KERNEL_SRC, "dubu_hiprtc_strict.cpp", &arch)?
        } else {
            api.compile_hsaco(kernels::HIPRTC_KERNEL_SRC, "dubu_hiprtc.cpp", &arch)?
        };
        let mut module: HipModule = std::ptr::null_mut();
        let rc =
            unsafe { (api.hip_module_load_data)(&mut module, hsaco.as_ptr().cast::<c_void>()) };
        if rc != HIP_SUCCESS || module.is_null() {
            return Err(format!("hipModuleLoadData failed ({rc})"));
        }

        let strict_names = [
            "moe_supertile_build_kernel",
            "moe_supertile_stage1_uprog24_wmma",
            "moe_supertile_stage2_uprog24_wmma",
            "moe_supertile_stage2_u3_wmma",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_geglu_unit",
            "gemm_q8_0_t1_gate_up_c_128x128_bk64_swiglu_unit",
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_unit",
            "gemm_q8_0_t1_gate_up_c_preact_128x128_bk64_scaled",
        ];
        let all_names = [
            "cvt_f32_to_f16_vec4",
            "cvt_f32_to_bf16_vec4",
            "gemm_f16_128x128_bk64",
            "gemm_bf16_128x128_bk64",
            "gemm_q8_0_soa_128x128_bk64",
            "gemm_q4k_direct_128x128_bk64",
            "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
            "gemm_q6k_soa_128x128_bk64",
            "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
            "pack_qk_wmma_f16_d64",
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d64",
            "pack_vt_wmma_f16_d128",
            "bidirectional_flash_attn_wmma_d64",
            "bidirectional_flash_attn_wmma_d128",
            "pack_f32_to_bf16_u32_fast",
            "pack_f32_to_bf16_u32_fast_doorbell",
            "add_f32_with_bf16_u32_fast",
            "copy_u32_fast",
            "moe_stage1_u3_u2_sdot4_w32",
            "moe_stage2_u3_u2_sdot4_w32",
            "moe_stage1_uprog24_sdot4_w32",
            "moe_stage2_uprog24_sdot4_w32",
            "gemv_u3_u2_sdot4_w32",
            "gemv_u3_u2_sdot4_mw_w32",
            "dsv41_mhc_post_add_peer_bf16_w32",
            "gemv_uprog24_sdot4_w32",
            "gemv_uprog46_sdot4_w32",
            "gemv_uprog45_sdot4_w32",
            "gemv_u8_h_sdot4_w32",
            "gemm_q8_0_soa_64x128_bk64",
            "gemm_q8_0_soa_64x128_bk64_i8",
            "gemm_q8_0_soa_gate_up_act_64x64_bk64",
            "gemm_q8_0_t1_128x128_bk64",
            "gemm_q8_0_t1_128x128_bk64_moe",
            "gemm_q8_0_t1_128x128_bk64_xq8",
            "gemm_q8_0_t1_128x128_bk64_split",
            "gemm_q8_0_t1_128x128_bk64_diet_unit",
            "gemm_q8_0_t1_128x128_bk64_diet_scaled",
            "gemm_uprog24_64x128_bk64",
            "gemm_rq_fmt0_64x128_bk64",
            "gemm_rq_fmt1_64x128_bk64",
            "gemm_rq_fmt2_64x128_bk64",
            "gemm_rq_fmt3_64x128_bk64",
            "gemm_rq_fmt4_64x128_bk64",
            "gemm_rq_fmt5_64x128_bk64",
            "gemm_rq_fmt6_64x128_bk64",
            "pack_q_wmma_f16_d256",
            "pack_q_wmma_f16_d512",
            "pack_paged_kv_wmma_f16_d64",
            "pack_paged_kv_wmma_f16_d128",
            "pack_paged_kv_wmma_f16_d256",
            "pack_paged_kv_wmma_f16_d512",
            "causal_flash_attn_wmma_d64",
            "causal_flash_attn_wmma_d128",
            "causal_flash_attn_wmma_d256",
            "causal_flash_attn_wmma_d512",
            "dsv41_engram_gate_fused_w32",
            "nemochonk_wide_res_write_add_peer_bf16_w32",
            "dsv41_mhc_pre_rms_norm_fwht_q8_1_w32",
            "quantize_f32_to_q8_1_w32",
            "gemm_q8_0_soa_preq_64x128_bk64_i8",
            "gemm_q8_0_soa_preq_128x128_bk64_i8",
            "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
            "gemm_uprog24_preq_64x128_bk64_i8",
            "gemm_rq_fmt0_preq_64x128_bk64_i8",
            "gemm_rq_fmt1_preq_64x128_bk64_i8",
            "gemm_rq_fmt3_preq_64x128_bk64_i8",
            "gemm_rq_fmt4_preq_64x128_bk64_i8",
            "gemm_rq_fmt5_preq_64x128_bk64_i8",
            "gemm_rq_fmt6_preq_64x128_bk64_i8",
            "gemm_uprog24_preq_128x128_bk64_i8",
            "gemm_rq_fmt0_preq_128x128_bk64_i8",
            "gemm_rq_fmt1_preq_128x128_bk64_i8",
            "gemm_rq_fmt3_preq_128x128_bk64_i8",
            "gemm_rq_fmt4_preq_128x128_bk64_i8",
            "gemm_rq_fmt5_preq_128x128_bk64_i8",
            "gemm_rq_fmt6_preq_128x128_bk64_i8",
            "moe_stage1_uprog24_wmma_tile16_k64_i8",
            "moe_stage2_uprog24_wmma_tile16_k64_i8",
            "moe_stage1_rq_fmt0_wmma_tile16_k64_i8",
            "moe_stage1_rq_fmt1_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt0_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt1_wmma_tile16_k64_i8",
            "deltanet_wy_prep_w32",
            "deltanet_wy_recurrence_w32",
            "causal_flash_attn_paged_wmma_d64",
            "causal_flash_attn_paged_wmma_d128",
            "causal_flash_attn_paged_wmma_d256",
            "causal_flash_attn_paged_wmma_d512",
            "moe_supertile_build_kernel",
            "moe_supertile_stage1_uprog24_wmma",
            "moe_supertile_stage2_uprog24_wmma",
            "moe_supertile_stage2_u3_wmma",
        ];
        let names: &[&'static str] = if strict { &strict_names } else { &all_names };
        let mut funcs = HashMap::with_capacity(names.len());
        for &name in names {
            let cname = CString::new(name).map_err(|e| e.to_string())?;
            let mut f: HipFunction = std::ptr::null_mut();
            let frc = unsafe { (api.hip_module_get_function)(&mut f, module, cname.as_ptr()) };
            if frc != HIP_SUCCESS || f.is_null() {
                return Err(format!("hipModuleGetFunction({name}) failed ({frc})"));
            }
            funcs.insert(name, f);
        }
        let sync_event = api.hip_event_create_with_flags.and_then(|create| {
            let mut ev: HipEvent = std::ptr::null_mut();
            let rc = unsafe { create(&mut ev, HIP_EVENT_DISABLE_TIMING) };
            if rc == HIP_SUCCESS && !ev.is_null() {
                Some(ev)
            } else {
                None
            }
        });
        tracing::info!("hiprtc initialized for {arch} ({} kernels)", funcs.len());
        let doorbell = if std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_none()
            && funcs.contains_key("pack_f32_to_bf16_u32_fast_doorbell")
            && let (Some(reg), Some(get_dptr)) =
                (api.hip_host_register, api.hip_host_get_device_pointer)
        {
            let host_ptr = Box::into_raw(Box::new(DoorbellHost {
                done: 0,
                _pad: 0,
                seq: AtomicU64::new(0),
                _rest: [0; 6],
            }));
            let rc = unsafe { reg(host_ptr.cast::<c_void>(), 64, HIP_HOST_REGISTER_MAPPED) };
            if rc == HIP_SUCCESS {
                let mut dev_ptr: HipDevicePtr = std::ptr::null_mut();
                let grc = unsafe { get_dptr(&mut dev_ptr, host_ptr.cast::<c_void>(), 0) };
                if grc == HIP_SUCCESS && !dev_ptr.is_null() {
                    Some(UmaDoorbell {
                        host_ptr,
                        dev_ptr,
                        state: Mutex::new((0, 0)),
                    })
                } else {
                    if let Some(unreg) = api.hip_host_unregister {
                        let _ = unsafe { unreg(host_ptr.cast::<c_void>()) };
                    }
                    unsafe { drop(Box::from_raw(host_ptr)) };
                    None
                }
            } else {
                unsafe { drop(Box::from_raw(host_ptr)) };
                None
            }
        } else {
            None
        };
        let is_gfx11 = arch.starts_with("gfx11");
        Ok(Self {
            api,
            _module: module,
            funcs,
            sync_event: Mutex::new(sync_event),
            doorbell,
            is_gfx11,
        })
    }

    unsafe fn sync_stream_fast(&self, stream: HipStream) -> Result<(), ()> {
        if let (Some(record), Some(query), Some(ev_sync)) = (
            self.api.hip_event_record,
            self.api.hip_event_query,
            self.api.hip_event_synchronize,
        ) {
            let ev_guard = self.sync_event.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(ev) = *ev_guard {
                let rrc = unsafe { record(ev, stream) };
                if rrc == HIP_SUCCESS {
                    let t0 = std::time::Instant::now();
                    let spin_budget = std::time::Duration::from_millis(50);
                    let mut spins = 0u32;
                    loop {
                        let qrc = unsafe { query(ev) };
                        if qrc == HIP_SUCCESS {
                            return Ok(());
                        }
                        if qrc != HIP_ERROR_NOT_READY {
                            break;
                        }
                        spins = spins.wrapping_add(1);
                        if (spins & 63) == 0 && t0.elapsed() >= spin_budget {
                            return if unsafe { ev_sync(ev) } == HIP_SUCCESS {
                                Ok(())
                            } else {
                                Err(())
                            };
                        }
                        std::hint::spin_loop();
                    }
                }
            }
        }
        if unsafe { (self.api.hip_stream_synchronize)(stream) } == HIP_SUCCESS {
            Ok(())
        } else {
            Err(())
        }
    }

    fn has_fn(&self, name: &str) -> bool {
        self.funcs.contains_key(name)
    }

    /// Pack `n_pairs` f32->bf16 pairs into UMA-mapped `send_dptr` and wait for GPU completion
    /// using the coherent UMA doorbell when available (5s hard fallback to `sync_stream_fast`).
    unsafe fn pack_bf16_and_sync(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_pairs: usize,
        grid_x: u32,
    ) -> Result<(), ServerError> {
        if let Some(ref db) = self.doorbell
            && std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_none()
        {
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_seq = st.0.wrapping_add(1);
            let target_done = st.1.wrapping_add(grid_x);
            st.0 = next_seq;
            st.1 = target_done;
            let done_dptr = db.dev_ptr;
            let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
            let mut p_src = src_ptr;
            let mut p_dst = send_dptr;
            let mut p_np = n_pairs as c_int;
            let mut p_done = done_dptr;
            let mut p_db = seq_dptr;
            let mut p_seq = next_seq;
            let mut p_tgt = target_done;
            let mut params: [*mut c_void; 7] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_done as *mut HipDevicePtr).cast(),
                (&mut p_db as *mut HipDevicePtr).cast(),
                (&mut p_seq as *mut u64).cast(),
                (&mut p_tgt as *mut u32).cast(),
            ];
            unsafe {
                self.launch_on_stream(
                    stream,
                    "pack_f32_to_bf16_u32_fast_doorbell",
                    (grid_x, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
            }
            .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell failed"))?;
            let host = unsafe { &*db.host_ptr };
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if host.seq.load(Ordering::Acquire) >= next_seq {
                    return Ok(());
                }
                if Instant::now() >= deadline {
                    tracing::warn!(
                        "UMA doorbell timed out at seq={next_seq}; falling back to sync_stream_fast"
                    );
                    return unsafe { self.sync_stream_fast(stream) }.map_err(|()| {
                        hiprtc_err("HIP stream sync fallback after doorbell timeout failed")
                    });
                }
                std::hint::spin_loop();
            }
        }
        let mut p_src = src_ptr;
        let mut p_dst = send_dptr;
        let mut p_np = n_pairs as c_int;
        let mut pack_params: [*mut c_void; 3] = [
            (&mut p_src as *mut HipDevicePtr).cast(),
            (&mut p_dst as *mut HipDevicePtr).cast(),
            (&mut p_np as *mut c_int).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_f32_to_bf16_u32_fast",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut pack_params,
            )
        }
        .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast failed"))?;
        unsafe { self.sync_stream_fast(stream) }
            .map_err(|()| hiprtc_err("HIP stream sync before RDMA failed"))
    }

    unsafe fn launch_on_stream(
        &self,
        stream: HipStream,
        name: &'static str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        params: &mut [*mut c_void],
    ) -> Result<(), ()> {
        let &func = self.funcs.get(name).ok_or(())?;
        let rc = unsafe {
            (self.api.hip_module_launch_kernel)(
                func,
                grid.0 as c_uint,
                grid.1 as c_uint,
                grid.2 as c_uint,
                block.0 as c_uint,
                block.1 as c_uint,
                block.2 as c_uint,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != HIP_SUCCESS {
            tracing::warn!("hipModuleLaunchKernel({name}) failed ({rc})");
            return Err(());
        }
        Ok(())
    }
}

#[inline]
fn hiprtc_err(reason: &'static str) -> ServerError {
    ServerError::Generic {
        reason: reason.into(),
        backtrace: Default::default(),
    }
}

fn runtime() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(false) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc init skipped: {err}");
            eprintln!("dubu: hiprtc init skipped: {err}");
            None
        }
    })
    .as_ref()
}

/// Strict-IEEE HIPRTC module (`-O3`, no `-ffast-math`) for the Qwen4 super-tile MoE
/// kernels so `exp`/`fdiv`/FMA contraction match CubeCL's generated kernels.
fn runtime_strict() -> Option<&'static HiprtcRuntime> {
    static RT: OnceLock<Option<HiprtcRuntime>> = OnceLock::new();
    if crate::kernels::tunables::hiprtc_disabled() {
        return None;
    }
    RT.get_or_init(|| match HiprtcRuntime::init(true) {
        Ok(rt) => Some(rt),
        Err(err) => {
            tracing::warn!("hiprtc strict init skipped: {err}");
            eprintln!("dubu: hiprtc strict init skipped: {err}");
            None
        }
    })
    .as_ref()
}

struct RegisteredMrEntry {
    owner: Weak<dyn crate::dist::CommBackend>,
    send_hptr: usize,
    send_len: usize,
    recv_hptr: usize,
    recv_len: usize,
    send_dptr: Option<HipDevicePtr>,
    recv_dptr: Option<HipDevicePtr>,
}

// SAFETY: Device pointers derived from `hipHostRegister` are process-global valid pointers
// while `owner` keeps the backing `memfd` mappings alive.
unsafe impl Send for RegisteredMrEntry {}

fn get_or_register_rdma_mrs(
    api: &HipApi,
    comm: &Arc<dyn crate::dist::CommBackend>,
    send_hptr: *mut u8,
    send_len: usize,
    recv_hptr: *const u8,
    recv_len: usize,
) -> Option<(HipDevicePtr, HipDevicePtr)> {
    if std::env::var_os("DUBU_DEV_NO_UMA_RDMA_REG").is_some() {
        return None;
    }
    let (Some(reg), Some(get_dptr)) = (api.hip_host_register, api.hip_host_get_device_pointer)
    else {
        return None;
    };
    static CACHE: OnceLock<Mutex<Vec<RegisteredMrEntry>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::new()));
    let mut entries = cache.lock().unwrap_or_else(|e| e.into_inner());

    // Prune and unregister any entries whose CommBackend has been dropped.
    entries.retain(|e| {
        if e.owner.strong_count() == 0 {
            if let Some(unreg) = api.hip_host_unregister {
                if e.send_dptr.is_some() {
                    let _ = unsafe { unreg(e.send_hptr as *mut c_void) };
                }
                if e.recv_dptr.is_some() {
                    let _ = unsafe { unreg(e.recv_hptr as *mut c_void) };
                }
            }
            false
        } else {
            true
        }
    });

    let sk = send_hptr as usize;
    let rk = recv_hptr as usize;
    if let Some(e) = entries.iter().find(|e| {
        e.send_hptr == sk && e.send_len == send_len && e.recv_hptr == rk && e.recv_len == recv_len
    }) {
        return match (e.send_dptr, e.recv_dptr) {
            (Some(s), Some(r)) => Some((s, r)),
            _ => None,
        };
    }

    let reg_one = |ptr: *mut c_void, len: usize| -> Option<HipDevicePtr> {
        let rc = unsafe { reg(ptr, len, HIP_HOST_REGISTER_MAPPED) };
        if rc != HIP_SUCCESS {
            tracing::debug!("hipHostRegister({len}) failed ({rc}); using async copy fallback");
            return None;
        }
        let mut dptr: HipDevicePtr = std::ptr::null_mut();
        let grc = unsafe { get_dptr(&mut dptr, ptr, 0) };
        if grc != HIP_SUCCESS || dptr.is_null() {
            if let Some(unreg) = api.hip_host_unregister {
                let _ = unsafe { unreg(ptr) };
            }
            tracing::debug!("hipHostGetDevicePointer({len}) failed ({grc}); using fallback");
            return None;
        }
        Some(dptr)
    };

    let send_dptr = reg_one(send_hptr.cast::<c_void>(), send_len);
    let recv_dptr = if send_dptr.is_some() {
        reg_one(recv_hptr as *mut c_void, recv_len)
    } else {
        None
    };
    if send_dptr.is_some() && recv_dptr.is_none() {
        if let Some(unreg) = api.hip_host_unregister {
            let _ = unsafe { unreg(send_hptr.cast::<c_void>()) };
        }
    }
    let out = match (send_dptr, recv_dptr) {
        (Some(s), Some(r)) => {
            tracing::info!(
                "hiprtc zero-copy UMA RDMA MRs registered (send={send_len}B, recv={recv_len}B)"
            );
            Some((s, r))
        }
        _ => None,
    };
    entries.push(RegisteredMrEntry {
        owner: Arc::downgrade(comm),
        send_hptr: sk,
        send_len,
        recv_hptr: rk,
        recv_len,
        send_dptr: out.map(|(s, _)| s),
        recv_dptr: out.map(|(_, r)| r),
    });
    out
}

#[inline]
pub fn can_use_hiprtc_in_graph(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(dev.profile.family, crate::core::TargetFamily::AmdRdnaUma)
        && dev.has_fixed_plane_dim(32)
}

#[inline]
fn can_use_hiprtc(dev: &Device) -> bool {
    dev.profile.backend_name == "rocm-hip"
        && matches!(dev.profile.family, crate::core::TargetFamily::AmdRdnaUma)
        && !dev.is_capturing()
}

// Zero-scratch external launch helper safe during HIP graph capture when `allow_capture == true`.
// SAFETY: launch may only enqueue work on the supplied stream within declared buffers.
unsafe fn enqueue_noscratch<const N: usize, const M: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    outputs: &[Handle; M],
    allow_capture: bool,
    launch: impl FnOnce(HipStream, [HipDevicePtr; N], [HipDevicePtr; M]) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            outputs,
            move |stream, reads, writes, capturing| {
                if capturing && !allow_capture {
                    return Err(hiprtc_err("HIPRTC op disallowed during graph capture"));
                }
                let ins = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let outs = std::array::from_fn(|i| writes[i].ptr.cast::<c_void>());
                if ins.iter().any(|p| p.is_null()) || outs.iter().any(|p| p.is_null()) {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), ins, outs)
            },
        )
    }
    .is_ok()
}

#[inline]
fn sync_cubecl(dev: &Device) -> bool {
    cubecl::future::block_on(dev.client.sync()).is_ok()
}

fn get_ptr(dev: &Device, handle: Handle) -> Option<(impl Sized, HipDevicePtr, u64)> {
    let res = dev.client.get_resource::<HipServer>(handle).ok()?;
    let (ptr, size) = {
        let r = res.resource();
        (r.ptr, r.size)
    };
    if ptr.is_null() {
        return None;
    }
    Some((res, ptr, size))
}

// Keep the fork-specific callback here. The caller uses the submission result
// to select a fallback. A future external_op port must check the written handles.
// SAFETY: launch may only enqueue work on the supplied stream, must stay within
// the declared buffers, and must not retain pointers after submission.
unsafe fn enqueue<const N: usize>(
    dev: &Device,
    inputs: &[Handle; N],
    output: &GpuBuffer,
    scratch_bytes: usize,
    launch: impl FnOnce(
        HipStream,
        [HipDevicePtr; N],
        HipDevicePtr,
        HipDevicePtr,
    ) -> Result<(), ServerError>
    + Send
    + 'static,
) -> bool {
    if scratch_bytes == 0 {
        return false;
    }
    // The host mutex serializes submissions only. Let CubeCL track scratch
    // alongside the output until the queued work on this stream has retired.
    let writes = [output.handle.clone(), dev.client.empty(scratch_bytes)];
    unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            inputs,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("HIPRTC cannot run during graph capture"));
                }
                let inputs = std::array::from_fn(|i| reads[i].ptr.cast::<c_void>());
                let out = writes[0].ptr.cast::<c_void>();
                let scratch = writes[1].ptr.cast::<c_void>();
                if inputs.iter().any(|p| p.is_null()) || out.is_null() || scratch.is_null() {
                    return Err(hiprtc_err("HIPRTC received a null device pointer"));
                }
                launch(stream.cast(), inputs, out, scratch)
            },
        )
    }
    .is_ok()
}

fn conversion_layout(batch: usize, cols: usize) -> Option<(usize, usize)> {
    let elements = batch.checked_mul(cols)?;
    Some((elements, elements.checked_mul(2)?))
}

unsafe fn convert_x(
    rt: &HiprtcRuntime,
    stream: HipStream,
    kernel_name: &'static str,
    x_ptr: HipDevicePtr,
    x16_ptr: HipDevicePtr,
    total_elems: usize,
    scale: f32,
) -> Result<HipDevicePtr, ()> {
    let n_vec4 = u32::try_from(total_elems / 4).map_err(|_| ())?;
    let mut p_src = x_ptr;
    let mut p_dst = x16_ptr;
    let mut p_n = n_vec4;
    let mut p_scale = scale;
    let mut params: [*mut c_void; 4] = [
        (&mut p_src as *mut HipDevicePtr).cast(),
        (&mut p_dst as *mut HipDevicePtr).cast(),
        (&mut p_n as *mut u32).cast(),
        (&mut p_scale as *mut f32).cast(),
    ];
    let grid_x = n_vec4.div_ceil(256).max(1);
    unsafe {
        rt.launch_on_stream(
            stream,
            kernel_name,
            (grid_x, 1, 1),
            (256, 1, 1),
            &mut params,
        )?
    };
    Ok(x16_ptr)
}

#[inline]
fn grid_128x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(128)) as u32
}

#[inline]
fn grid_128x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(128) * rows.div_ceil(64)) as u32
}

#[inline]
fn grid_64x128(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(128)) as u32
}

#[inline]
fn grid_64x64(batch: usize, rows: usize) -> u32 {
    (batch.div_ceil(64) * rows.div_ceil(64)) as u32
}

#[inline]
pub fn hiprtc_gemm_enabled() -> bool {
    std::env::var_os("DUBU_DEV_NO_HIPRTC_GEMM").is_none()
}

/// Opt-in consumption of prequantized Q8_1 activations in the T1 kernel
/// (`DUBU_DEV_Q8_GEMM_T1_XQ8=1`, requires T1); default OFF because dequantized
/// f16(q*d) is not bit-identical to the f32-X -> f16 baseline.
#[inline]
fn hiprtc_q8_gemm_t1_xq8_enabled() -> bool {
    matches!(
        std::env::var("DUBU_DEV_Q8_GEMM_T1_XQ8")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("yes")
    )
}

/// T1 block raster override: `DUBU_DEV_Q8_GEMM_T1_RASTER=moe|row|row_innermost`
/// selects the row-innermost MoE raster; default is dense GroupSize=8.
#[inline]
fn hiprtc_q8_gemm_t1_raster_moe() -> bool {
    matches!(
        std::env::var("DUBU_DEV_Q8_GEMM_T1_RASTER")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("moe") | Some("row") | Some("row_innermost")
    )
}

/// Env gate for the T1 loop-diet kernel variants (`DUBU_DEV_Q8_T1_DIET=1`,
/// default OFF: unset/`0` keeps the baseline `gemm_q8_0_t1_128x128_bk64*`).
#[inline]
fn hiprtc_q8_gemm_t1_diet_enabled() -> bool {
    matches!(
        std::env::var("DUBU_DEV_Q8_T1_DIET")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// Env gate for the Variant C fused gate/up + GLU prefill GEMM
/// (`DUBU_DEV_Q8_T1_GATE_UP=1`, default OFF).
#[inline]
fn hiprtc_q8_gemm_t1_gate_up_enabled() -> bool {
    matches!(
        std::env::var("DUBU_DEV_Q8_T1_GATE_UP")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1") | Some("true") | Some("yes") | Some("on")
    )
}

/// Wave32 WMMA T1 prefill GEMM (`128x128x64`, 256 threads, 36,864 B single-buffer LDS).
/// Consumes Q8_0 SoA weights and either f32 `X` (bit-identical rounding order to the
/// CubeCL f16 WMMA loader) or, when `DUBU_DEV_Q8_GEMM_T1_XQ8=1` and prequantized
/// `x_q8_qs/x_q8_scales` are supplied, the Q8_1 activation blocks directly.
///
/// Dispatch is gated by `t1_layout::q8_gemm_t1_dispatch` (default-on for the
/// Q8_0SoA with_scratch path when `k_split == 1` and `batch >= 64`) and
/// `t1_layout::q8_gemm_t1_split_dispatch` (baseline split-K shapes when every
/// K range boundary is a multiple of `T1_BK = 64` and the split grid meets the
/// occupancy floor); opt-in for the generic strided path via
/// `DUBU_DEV_Q8_GEMM_T1=1`, and disabled everywhere with `DUBU_DEV_Q8_GEMM_T1=0`.
///
/// When `k_split > 1`, the partial T1 kernel writes `k_split` partial outputs
/// into `partial_scratch` at `split_id * batch * rows` and then the baseline
/// `reduce_gemm_ksplit` kernel sums them in split order (bit-exact vs the
/// baseline split-K path).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: Option<&GpuBuffer>,
    x_q8_qs: Option<&GpuBuffer>,
    x_q8_scales: Option<&GpuBuffer>,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    path: crate::kernels::t1_layout::Q8GemmT1Path,
    k_split: u32,
    k_unit: usize,
) -> bool {
    let mode = crate::kernels::t1_layout::q8_gemm_t1_mode();
    let (num_m, num_n) = crate::kernels::t1_layout::t1_tile_grid(batch, rows);
    let t1_tiles = num_m.saturating_mul(num_n);
    let split_plan = if k_split > 1 {
        if !crate::kernels::t1_layout::q8_gemm_t1_split_dispatch(
            mode, path, k_split, batch, t1_tiles,
        ) {
            return false;
        }
        let Some(plan) = crate::kernels::t1_layout::q8_gemm_t1_split_plan(k_split, cols, k_unit)
        else {
            return false;
        };
        let Some(ps) = partial_scratch else {
            return false;
        };
        if ps.len < batch.saturating_mul(rows).saturating_mul(k_split as usize) {
            return false;
        }
        Some((plan, ps))
    } else {
        if !crate::kernels::t1_layout::q8_gemm_t1_dispatch(mode, path, k_split, batch) {
            return false;
        }
        None
    };
    if !hiprtc_gemm_enabled()
        || !can_use_hiprtc(dev)
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(total_elems) = batch.checked_mul(cols) else {
        return false;
    };
    // 32-bit element offsets inside the device loop: require batch*cols and the weight
    // row offsets to stay below i32::MAX.
    if total_elems > (i32::MAX as usize) / 2
        || rows
            .checked_mul(qs_row_stride_u32.max(scales_per_row_u32 * 2))
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 {
        return false;
    }
    let Ok(grid_x) = u32::try_from(t1_tiles) else {
        return false;
    };
    let grid = (grid_x, 1, 1);
    let (x_scale, inv_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let xq8_ok = split_plan.is_none()
        && hiprtc_q8_gemm_t1_xq8_enabled()
        && total_elems <= (i32::MAX as usize) / 2
        && rt.has_fn("gemm_q8_0_t1_128x128_bk64_xq8")
        && x_q8_qs.is_some_and(|b| b.len >= (total_elems / 4).next_multiple_of(4))
        && x_q8_scales.is_some_and(|b| b.len >= total_elems / 32);
    if xq8_ok {
        let (Some(xq), Some(xsc)) = (x_q8_qs, x_q8_scales) else {
            return false;
        };
        let inputs = [
            xq.handle.clone(),
            xsc.handle.clone(),
            qs.handle.clone(),
            scales.handle.clone(),
        ];
        let outputs = [out.handle.clone()];
        let ok = unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_xq = ins[0];
                let mut p_xsc = ins[1];
                let mut p_qs = ins[2];
                let mut p_sc = ins[3];
                let mut p_y = outs[0];
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                // Q8_1 activations are dequantized without an extra x_scale factor.
                let mut p_inv = 1.0f32;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xsc as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_t1_128x128_bk64_xq8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64_xq8 failed"))
            })
        };
        if ok {
            dev.record_launch();
        }
        return ok;
    }
    if let Some((plan, ps)) = split_plan {
        if !rt.has_fn("gemm_q8_0_t1_128x128_bk64_split") {
            return false;
        }
        let ks = plan.k_split;
        let k_step = plan.k_step;
        let split_grid = (grid_x, 1, ks);
        let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
        let outputs = [ps.handle.clone()];
        let ok = unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_qs = ins[1];
                let mut p_sc = ins[2];
                let mut p_y = outs[0];
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_xscale = x_scale;
                let mut p_inv = inv_scale;
                let mut p_step = k_step as c_int;
                let mut params: [*mut c_void; 12] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_xscale as *mut f32).cast(),
                    (&mut p_inv as *mut f32).cast(),
                    (&mut p_step as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_t1_128x128_bk64_split",
                    split_grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64_split failed"))
            })
        };
        if ok {
            dev.record_launch();
            // Same reduce kernel as the baseline split-K path, so accumulation order
            // (and therefore the f32 bits) matches.
            crate::kernels::gemm::reduce_gemm_ksplit(dev, ps, out, batch, rows, ks);
        }
        return ok;
    }
    let raster_moe = hiprtc_q8_gemm_t1_raster_moe();
    let kname: &'static str = if hiprtc_q8_gemm_t1_diet_enabled() && !raster_moe {
        let diet = crate::kernels::t1_diet::t1_diet_variant_name(cols);
        if !rt.has_fn(diet) {
            return false;
        }
        diet
    } else if raster_moe {
        "gemm_q8_0_t1_128x128_bk64_moe"
    } else {
        "gemm_q8_0_t1_128x128_bk64"
    };
    if !rt.has_fn(kname) {
        return false;
    }
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_qs = ins[1];
            let mut p_sc = ins[2];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 11] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_128x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

struct Q8T1GateUpCPlan {
    rt: &'static HiprtcRuntime,
    qs_row_stride_u32: usize,
    scales_per_row_f16: usize,
    grid: (u32, u32, u32),
    x_scale: f32,
    inv_scale: f32,
}

/// Shared guard + launch shape for the Variant C fused gate/up kernels.
#[allow(clippy::too_many_arguments)]
fn q8_t1_gate_up_c_plan(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> Option<Q8T1GateUpCPlan> {
    if !hiprtc_q8_gemm_t1_gate_up_enabled()
        || !hiprtc_q8_gemm_t1_diet_enabled()
        || !hiprtc_gemm_enabled()
        || !can_use_hiprtc(dev)
        || !crate::kernels::gemm::q8_gemm_f16_wmma_mode()
        || hiprtc_q8_gemm_t1_xq8_enabled()
    {
        return None;
    }
    let rows_equal = gate_rows == up_rows && gate_rows > 0;
    let cols_equal = gate_cols == up_cols;
    let strides_equal = gate_qs_row_stride_u32 == up_qs_row_stride_u32
        && gate_scales_per_row_u32 == up_scales_per_row_u32;
    if !rows_equal || !cols_equal || !strides_equal {
        return None;
    }
    if !crate::kernels::t1_diet::gate_up_weight_layout_fits(
        gate_rows,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        gate_qs.len,
        gate_scales.len,
    ) || !crate::kernels::t1_diet::gate_up_weight_layout_fits(
        up_rows,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        up_qs.len,
        up_scales.len,
    ) {
        return None;
    }
    let baseline_ksplit = crate::kernels::gemm::q8_soa_baseline_ksplit(
        dev,
        Some(partial_scratch),
        batch,
        gate_rows,
        gate_cols,
    );
    let t1_enabled = crate::kernels::t1_layout::q8_gemm_t1_dispatch(
        crate::kernels::t1_layout::q8_gemm_t1_mode(),
        crate::kernels::t1_layout::Q8GemmT1Path::WithScratch,
        baseline_ksplit,
        batch,
    );
    let rt = runtime_strict()?;
    if !crate::kernels::t1_diet::q8_t1_gate_up_c_dispatch(
        rt.is_gfx11,
        batch,
        gate_rows,
        gate_cols,
        baseline_ksplit,
        rows_equal,
        strides_equal,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        x.len,
        !hiprtc_q8_gemm_t1_xq8_enabled(),
        crate::kernels::gemm::q8_gemm_f16_wmma_mode(),
        t1_enabled,
    ) {
        return None;
    }
    let (num_m, num_n) = crate::kernels::t1_diet::vc_tile_grid(batch, gate_rows);
    let grid_x = u32::try_from(num_m.checked_mul(num_n)?).ok()?;
    if grid_x == 0 {
        return None;
    }
    let (x_scale, inv_scale) = crate::kernels::t1_diet::t1_scales_for_cols(gate_cols);
    let scales_per_row_f16 = gate_scales_per_row_u32.checked_mul(2)?;
    Some(Q8T1GateUpCPlan {
        rt,
        qs_row_stride_u32: gate_qs_row_stride_u32,
        scales_per_row_f16,
        grid: (grid_x, 1, 1),
        x_scale,
        inv_scale,
    })
}

/// Env-gated Variant C fused gate/up + GLU prefill GEMM (`DUBU_DEV_Q8_T1_GATE_UP=1`,
/// default OFF). Consumes the two existing `Q8_0SoA` weight buffers directly
/// (virtual row interleave, no repack) and f32 `X`, writing the activated f32
/// result `[batch, features]` from the strict-IEEE HIPRTC module (`-O3`, no
/// `-ffast-math`) so `expf`/division match CubeCL's `fused_geglu`/`fused_swiglu`.
/// Returns `false` on any guard failure so callers fall back to the exact
/// separate gate/up GEMMs + activation path.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1_gate_up_c(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
    act: crate::kernels::t1_gate_up::GateUpAct,
) -> bool {
    let Some(plan) = q8_t1_gate_up_c_plan(
        dev,
        gate_qs,
        gate_scales,
        gate_rows,
        gate_cols,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        up_qs,
        up_scales,
        up_rows,
        up_cols,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        x,
        partial_scratch,
        batch,
    ) else {
        return false;
    };
    let Some(out_elems) = batch.checked_mul(gate_rows) else {
        return false;
    };
    if out.len < out_elems {
        return false;
    }
    let kname = crate::kernels::t1_diet::gate_up_c_kernel_name(
        matches!(act, crate::kernels::t1_gate_up::GateUpAct::SwiGlu),
        gate_cols,
    );
    if !plan.rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        gate_qs.handle.clone(),
        gate_scales.handle.clone(),
        up_qs.handle.clone(),
        up_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let rt = plan.rt;
    let grid = plan.grid;
    let qst = plan.qs_row_stride_u32 as c_int;
    let spr = plan.scales_per_row_f16 as c_int;
    let x_scale = plan.x_scale;
    let inv_scale = plan.inv_scale;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_gqs = ins[1];
            let mut p_gsc = ins[2];
            let mut p_uqs = ins[3];
            let mut p_usc = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = gate_rows as c_int;
            let mut p_k = gate_cols as c_int;
            let mut p_qst = qst;
            let mut p_spr = spr;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 13] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_gqs as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_uqs as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (512, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_gate_up_c failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Pre-activation debug epilogue launch for the microbench parity gate: writes
/// the raw gate and up accumulators to separate `[batch, features]` buffers so
/// fused C can be compared bit-exactly against separate T1 gate/up GEMMs.
/// Never called from production model dispatch.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_t1_gate_up_c_preact(
    dev: &Device,
    gate_qs: &GpuBuffer,
    gate_scales: &GpuBuffer,
    gate_rows: usize,
    gate_cols: usize,
    gate_qs_row_stride_u32: usize,
    gate_scales_per_row_u32: usize,
    up_qs: &GpuBuffer,
    up_scales: &GpuBuffer,
    up_rows: usize,
    up_cols: usize,
    up_qs_row_stride_u32: usize,
    up_scales_per_row_u32: usize,
    x: &GpuBuffer,
    gate_out: &GpuBuffer,
    up_out: &GpuBuffer,
    partial_scratch: &GpuBuffer,
    batch: usize,
) -> bool {
    let Some(plan) = q8_t1_gate_up_c_plan(
        dev,
        gate_qs,
        gate_scales,
        gate_rows,
        gate_cols,
        gate_qs_row_stride_u32,
        gate_scales_per_row_u32,
        up_qs,
        up_scales,
        up_rows,
        up_cols,
        up_qs_row_stride_u32,
        up_scales_per_row_u32,
        x,
        partial_scratch,
        batch,
    ) else {
        return false;
    };
    let Some(out_elems) = batch.checked_mul(gate_rows) else {
        return false;
    };
    if gate_out.len < out_elems || up_out.len < out_elems {
        return false;
    }
    let kname = crate::kernels::t1_diet::gate_up_c_preact_kernel_name(gate_cols);
    if !plan.rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x.handle.clone(),
        gate_qs.handle.clone(),
        gate_scales.handle.clone(),
        up_qs.handle.clone(),
        up_scales.handle.clone(),
    ];
    let outputs = [gate_out.handle.clone(), up_out.handle.clone()];
    let rt = plan.rt;
    let grid = plan.grid;
    let qst = plan.qs_row_stride_u32 as c_int;
    let spr = plan.scales_per_row_f16 as c_int;
    let x_scale = plan.x_scale;
    let inv_scale = plan.inv_scale;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_x = ins[0];
            let mut p_gqs = ins[1];
            let mut p_gsc = ins[2];
            let mut p_uqs = ins[3];
            let mut p_usc = ins[4];
            let mut p_yg = outs[0];
            let mut p_yu = outs[1];
            let mut p_m = batch as c_int;
            let mut p_n = gate_rows as c_int;
            let mut p_k = gate_cols as c_int;
            let mut p_qst = qst;
            let mut p_spr = spr;
            let mut p_xscale = x_scale;
            let mut p_inv = inv_scale;
            let mut params: [*mut c_void; 14] = [
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_gqs as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_uqs as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_yg as *mut HipDevicePtr).cast(),
                (&mut p_yu as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_xscale as *mut f32).cast(),
                (&mut p_inv as *mut f32).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (512, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_t1_gate_up_c_preact failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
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

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    if try_gemm_q8_0_t1(
        dev,
        qs,
        scales,
        x,
        out,
        None,
        None,
        None,
        batch,
        rows,
        cols,
        qs_row_stride_u32,
        scales_per_row_u32,
        crate::kernels::t1_layout::Q8GemmT1Path::Strided,
        1,
        32,
    ) {
        return true;
    }
    let Some(rt) = runtime() else { return false };
    let use_i8_wmma = hiprtc_gemm_enabled()
        && rt.is_gfx11
        && rt.has_fn("gemm_q8_0_soa_64x128_bk64_i8")
        && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
        && x.len.is_multiple_of(4);
    if use_i8_wmma {
        let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
        let outputs = [out.handle.clone()];
        let grid = (grid_64x128(batch, rows), 1, 1);
        let ok = unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                let mut p_x = ins[0];
                let mut p_qs = ins[1];
                let mut p_sc = ins[2];
                let mut p_y = outs[0];
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_64x128_bk64_i8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_64x128_bk64_i8 failed"))
            })
        };
        if ok {
            dev.record_launch();
            return true;
        }
    }
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, qs_ptr, sc_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    x_scale,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_qs = qs_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_inv = inv_x_scale;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_qs as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                ];
                let use_64x128 =
                    hiprtc_gemm_enabled() && std::env::var_os("DUBU_DEV_Q8_GEMM_128").is_none();
                let (kname, grid_x) = if use_64x128 {
                    ("gemm_q8_0_soa_64x128_bk64", grid_64x128(batch, rows))
                } else {
                    ("gemm_q8_0_soa_128x128_bk64", grid_128x128(batch, rows))
                };
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

pub fn try_gemm_q4k_direct(
    dev: &Device,
    raw_u32: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [x.handle.clone(), raw_u32.handle.clone()];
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
                let mut params: [*mut c_void; 6] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_w as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q4k_direct_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q4k_direct_gate_up_swiglu(
    dev: &Device,
    g_raw: &GpuBuffer,
    u_raw: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [x.handle.clone(), g_raw.handle.clone(), u_raw.handle.clone()];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, g_ptr, u_ptr], y_ptr, scratch| {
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
                let mut p_g = g_ptr;
                let mut p_u = u_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 7] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_g as *mut HipDevicePtr).cast(),
                    (&mut p_u as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q4k_direct_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| {
                    hiprtc_err("hiprtc gemm_q4k_direct_gate_up_swiglu_128x64_bk64 failed")
                })
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa(
    dev: &Device,
    ql: &GpuBuffer,
    qh: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        x.handle.clone(),
        ql.handle.clone(),
        qh.handle.clone(),
        scales.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, ql_ptr, qh_ptr, sc_ptr], y_ptr, scratch| {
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
                let mut p_ql = ql_ptr;
                let mut p_qh = qh_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_ql as *mut HipDevicePtr).cast(),
                    (&mut p_qh as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_128x128_bk64",
                    (grid_128x128(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_128x128_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q6k_soa_gate_up_swiglu(
    dev: &Device,
    g_ql: &GpuBuffer,
    g_qh: &GpuBuffer,
    g_sc: &GpuBuffer,
    u_ql: &GpuBuffer,
    u_qh: &GpuBuffer,
    u_sc: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 32 || rows < 32 || !cols.is_multiple_of(256) {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        x.handle.clone(),
        g_ql.handle.clone(),
        g_qh.handle.clone(),
        g_sc.handle.clone(),
        u_ql.handle.clone(),
        u_qh.handle.clone(),
        u_sc.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream,
                  [x_ptr, gql_ptr, gqh_ptr, gsc_ptr, uql_ptr, uqh_ptr, usc_ptr],
                  y_ptr,
                  scratch| {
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
                let mut p_gql = gql_ptr;
                let mut p_gqh = gqh_ptr;
                let mut p_gsc = gsc_ptr;
                let mut p_uql = uql_ptr;
                let mut p_uqh = uqh_ptr;
                let mut p_usc = usc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 11] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_gql as *mut HipDevicePtr).cast(),
                    (&mut p_gqh as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_uql as *mut HipDevicePtr).cast(),
                    (&mut p_uqh as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q6k_soa_gate_up_swiglu_128x64_bk64",
                    (grid_128x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q6k_soa_gate_up_swiglu_128x64_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_bidirectional_flash_attention(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    out: &GpuBuffer,
    m_q: usize,
    m_kv: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scale: f32,
) -> bool {
    if !can_use_hiprtc(dev)
        || m_q < 16
        || m_kv == 0
        || (head_dim != 64 && head_dim != 128)
        || n_kv_heads == 0
        || !n_heads.is_multiple_of(n_kv_heads)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (pack_qk_name, pack_vt_name, attn_name) = if head_dim == 64 {
        (
            "pack_qk_wmma_f16_d64",
            "pack_vt_wmma_f16_d64",
            "bidirectional_flash_attn_wmma_d64",
        )
    } else {
        (
            "pack_qk_wmma_f16_d128",
            "pack_vt_wmma_f16_d128",
            "bidirectional_flash_attn_wmma_d128",
        )
    };
    let Some(nq_pad) = m_q.checked_next_multiple_of(16) else {
        return false;
    };
    let Some(nk_pad) = m_kv.checked_next_multiple_of(64) else {
        return false;
    };
    // Padded rows of 64 or 128 half values already give 256-byte alignment.
    let bytes = |heads: usize, rows| heads.checked_mul(rows)?.checked_mul(head_dim * 2);
    let Some(q_bytes) = bytes(n_heads, nq_pad) else {
        return false;
    };
    let Some(kv_bytes) = bytes(n_kv_heads, nk_pad) else {
        return false;
    };
    let Some(total_bytes) = kv_bytes
        .checked_mul(2)
        .and_then(|kv| q_bytes.checked_add(kv))
    else {
        return false;
    };
    let inputs = [q.handle.clone(), k.handle.clone(), v.handle.clone()];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            total_bytes,
            move |stream, [q_ptr, k_ptr, v_ptr], o_ptr, base_ptr| {
                let qp_ptr = base_ptr;
                let kp_ptr = base_ptr.cast::<u8>().add(q_bytes).cast::<c_void>();
                let vp_ptr = base_ptr
                    .cast::<u8>()
                    .add(q_bytes + kv_bytes)
                    .cast::<c_void>();

                let mut p_src_q = q_ptr;
                let mut p_dst_q = qp_ptr;
                let mut p_mq = m_q as c_int;
                let mut p_nqp = nq_pad as c_int;
                let mut p_nh = n_heads as c_int;
                let mut q_params: [*mut c_void; 5] = [
                    (&mut p_src_q as *mut HipDevicePtr).cast(),
                    (&mut p_dst_q as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                ];

                let mut p_src_k = k_ptr;
                let mut p_dst_k = kp_ptr;
                let mut p_mkv = m_kv as c_int;
                let mut p_nkp = nk_pad as c_int;
                let mut p_nkv = n_kv_heads as c_int;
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

                let mut p_qp = qp_ptr;
                let mut p_kp = kp_ptr;
                let mut p_vp = vp_ptr;
                let mut p_o = o_ptr;
                let mut p_sc = scale;
                let mut a_params: [*mut c_void; 11] = [
                    (&mut p_qp as *mut HipDevicePtr).cast(),
                    (&mut p_kp as *mut HipDevicePtr).cast(),
                    (&mut p_vp as *mut HipDevicePtr).cast(),
                    (&mut p_o as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_sc as *mut f32).cast(),
                ];

                rt.launch_on_stream(
                    stream,
                    pack_qk_name,
                    ((nq_pad / 16) as u32, n_heads as u32, 1),
                    (256, 1, 1),
                    &mut q_params,
                )
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_qk_name,
                        ((nk_pad / 16) as u32, n_kv_heads as u32, 1),
                        (256, 1, 1),
                        &mut k_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_vt_name,
                        (
                            ((nk_pad / 16) * (head_dim / 32)) as u32,
                            n_kv_heads as u32,
                            1,
                        ),
                        (64, 1, 1),
                        &mut v_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        attn_name,
                        (nq_pad.div_ceil(64) as u32, n_heads as u32, 1),
                        (128, 1, 1),
                        &mut a_params,
                    )
                })
                .map_err(|()| hiprtc_err("hiprtc bidirectional flash attention failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Zero-copy UMA / stream-local TP2 BF16 RDMA exchange via HIPRTC + `hipHostRegister` +
/// `hipEventQuery` spin.
///
/// Returns `Ok(Some(true))` when the exchange completed on-stream (with `buf` updated in place
/// if `inplace_add`, or peer BF16 copied into `rx_buf` otherwise), `Ok(None)` when ineligible
/// (caller should fall back to `dist_exchange_gpu_bf16_peer_into`), or `Err` on transport failure.
pub fn try_dist_exchange_bf16_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    buf: &GpuBuffer,
    tx_buf: &GpuBuffer,
    rx_buf: &GpuBuffer,
    len: usize,
    inplace_add: bool,
) -> Result<Option<bool>, String> {
    if !can_use_hiprtc(dev)
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
        || len == 0
        || !len.is_multiple_of(2)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_bytes = len * 2;
    let n_pairs = len / 2;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else {
        return Ok(None);
    };
    let mr_d_addrs =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize));
    let send_h_addr = send_hptr as usize;
    let recv_h_addr = recv_hptr as usize;
    let comm_cl = Arc::clone(comm);

    let (reads, writes) = if inplace_add {
        (vec![], vec![buf.handle.clone(), tx_buf.handle.clone()])
    } else {
        (
            vec![buf.handle.clone()],
            vec![tx_buf.handle.clone(), rx_buf.handle.clone()],
        )
    };

    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &reads,
            &writes,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "HIPRTC RDMA exchange cannot run during graph capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let (buf_ptr, tx_ptr, rx_ptr) = if inplace_add {
                    (
                        writes[0].ptr.cast::<c_void>(),
                        writes[1].ptr.cast::<c_void>(),
                        std::ptr::null_mut(),
                    )
                } else {
                    (
                        reads[0].ptr.cast::<c_void>(),
                        writes[0].ptr.cast::<c_void>(),
                        writes[1].ptr.cast::<c_void>(),
                    )
                };
                if buf_ptr.is_null() || tx_ptr.is_null() || (!inplace_add && rx_ptr.is_null()) {
                    return Err(hiprtc_err(
                        "HIPRTC RDMA exchange received null device pointer",
                    ));
                }
                let np_i32 = n_pairs as c_int;
                let vec4_grid = move |a: usize, b: usize| -> u32 {
                    if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
                        (n_pairs / 4).div_ceil(256).max(1) as u32
                    } else {
                        n_pairs.div_ceil(256).max(1) as u32
                    }
                };

                if let Some((send_d_addr, recv_d_addr)) = mr_d_addrs {
                    let send_dptr = send_d_addr as HipDevicePtr;
                    let recv_dptr = recv_d_addr as HipDevicePtr;
                    rt.pack_bf16_and_sync(
                        stream,
                        buf_ptr,
                        send_dptr,
                        n_pairs,
                        vec4_grid(buf_ptr as usize, send_d_addr),
                    )?;

                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                    if inplace_add {
                        let mut p_dst2 = buf_ptr;
                        let mut p_peer = peer_dptr;
                        let mut p_np2 = np_i32;
                        let mut add_params: [*mut c_void; 3] = [
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_peer as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (vec4_grid(buf_ptr as usize, peer_dptr as usize), 1, 1),
                            (256, 1, 1),
                            &mut add_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))?;
                    } else {
                        let mut p_src2 = peer_dptr;
                        let mut p_dst2 = rx_ptr;
                        let mut p_np2 = np_i32;
                        let mut cpy_params: [*mut c_void; 3] = [
                            (&mut p_src2 as *mut HipDevicePtr).cast(),
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "copy_u32_fast",
                            (vec4_grid(peer_dptr as usize, rx_ptr as usize), 1, 1),
                            (256, 1, 1),
                            &mut cpy_params,
                        )
                        .map_err(|()| hiprtc_err("copy_u32_fast failed"))?;
                    }
                    Ok(())
                } else {
                    // Fallback: stream-local async copies without null-stream stalls.
                    let mut p_src = buf_ptr;
                    let mut p_dst = tx_ptr;
                    let mut p_np = np_i32;
                    let mut pack_params: [*mut c_void; 3] = [
                        (&mut p_src as *mut HipDevicePtr).cast(),
                        (&mut p_dst as *mut HipDevicePtr).cast(),
                        (&mut p_np as *mut c_int).cast(),
                    ];
                    rt.launch_on_stream(
                        stream,
                        "pack_f32_to_bf16_u32_fast",
                        (vec4_grid(buf_ptr as usize, tx_ptr as usize), 1, 1),
                        (256, 1, 1),
                        &mut pack_params,
                    )
                    .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast failed"))?;
                    let rc1 = (rt.api.hip_memcpy_async)(
                        send_h_addr as *mut c_void,
                        tx_ptr,
                        n_bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    );
                    if rc1 != HIP_SUCCESS {
                        return Err(hiprtc_err("hipMemcpyAsync D2H before RDMA failed"));
                    }
                    rt.sync_stream_fast(stream)
                        .map_err(|()| hiprtc_err("HIP stream sync before RDMA failed"))?;
                    let remote_off = comm_cl.exchange_peer_mr_raw(n_bytes).map_err(|e| {
                        ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        }
                    })?;
                    let dst_rx = if inplace_add { tx_ptr } else { rx_ptr };
                    let rc2 = (rt.api.hip_memcpy_async)(
                        dst_rx,
                        (recv_h_addr + remote_off) as *const c_void,
                        n_bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    );
                    if rc2 != HIP_SUCCESS {
                        return Err(hiprtc_err("hipMemcpyAsync H2D after RDMA failed"));
                    }
                    if inplace_add {
                        let mut p_dst2 = buf_ptr;
                        let mut p_peer = dst_rx;
                        let mut p_np2 = np_i32;
                        let mut add_params: [*mut c_void; 3] = [
                            (&mut p_dst2 as *mut HipDevicePtr).cast(),
                            (&mut p_peer as *mut HipDevicePtr).cast(),
                            (&mut p_np2 as *mut c_int).cast(),
                        ];
                        rt.launch_on_stream(
                            stream,
                            "add_f32_with_bf16_u32_fast",
                            (vec4_grid(buf_ptr as usize, dst_rx as usize), 1, 1),
                            (256, 1, 1),
                            &mut add_params,
                        )
                        .map_err(|()| hiprtc_err("add_f32_with_bf16_u32_fast failed"))?;
                    }
                    Ok(())
                }
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-1 MoE kernel for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_u3_u2_sdot4(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_b2_stride: usize,
    gu_b1_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    has_b1: bool,
    act_type: u32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !d_ff.is_multiple_of(32)
        || !h.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        x_q8_sums.handle.clone(),
        top_idx.handle.clone(),
    ];
    let outputs = [
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
    ];
    let grid = ((d_ff / 32) as u32, (batch * k_used) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gb2 = ins[0];
            let mut p_gb1 = ins[1];
            let mut p_gsc = ins[2];
            let mut p_ub2 = ins[3];
            let mut p_ub1 = ins[4];
            let mut p_usc = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xsum = ins[8];
            let mut p_tidx = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_asum = outs[2];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_gb2s = gu_b2_stride as u32;
            let mut p_gb1s = gu_b1_stride as u32;
            let mut p_gscs = gu_sc_stride as u32;
            let mut p_alpha = alpha;
            let mut p_limit = limit;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 23] = [
                (&mut p_gb2 as *mut HipDevicePtr).cast(),
                (&mut p_gb1 as *mut HipDevicePtr).cast(),
                (&mut p_gsc as *mut HipDevicePtr).cast(),
                (&mut p_ub2 as *mut HipDevicePtr).cast(),
                (&mut p_ub1 as *mut HipDevicePtr).cast(),
                (&mut p_usc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_gb2s as *mut u32).cast(),
                (&mut p_gb1s as *mut u32).cast(),
                (&mut p_gscs as *mut u32).cast(),
                (&mut p_alpha as *mut f32).cast(),
                (&mut p_limit as *mut f32).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage1_u3_u2_sdot4_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage1_u3_u2_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-2 MoE kernel for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_u3_u2_sdot4(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: &GpuBuffer,
    shared_gate: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    has_b1: bool,
    has_shared: bool,
    has_shared_gate: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !h.is_multiple_of(32)
        || !d_ff.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
        top_idx.handle.clone(),
        top_w.handle.clone(),
        shared_out.handle.clone(),
        shared_gate.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_quads = h.div_ceil(4);
    let grid = (row_quads.div_ceil(4) as u32, 1, batch as u32);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_db2 = ins[0];
            let mut p_db1 = ins[1];
            let mut p_dsc = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_asum = ins[5];
            let mut p_tidx = ins[6];
            let mut p_tw = ins[7];
            let mut p_so = ins[8];
            let mut p_sg = ins[9];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_db2s = dn_b2_v4_stride as u32;
            let mut p_db1s = dn_b1_v4_stride as u32;
            let mut p_dscs = dn_sc_stride as u32;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_hsh = has_shared as c_int;
            let mut p_hsg = has_shared_gate as c_int;
            let mut params: [*mut c_void; 20] = [
                (&mut p_db2 as *mut HipDevicePtr).cast(),
                (&mut p_db1 as *mut HipDevicePtr).cast(),
                (&mut p_dsc as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_sg as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_db2s as *mut u32).cast(),
                (&mut p_db1s as *mut u32).cast(),
                (&mut p_dscs as *mut u32).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_hsh as *mut c_int).cast(),
                (&mut p_hsg as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage2_u3_u2_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage2_u3_u2_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-1 MoE kernel for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_uprog24_sdot4(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    x_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    gu_bp_v2_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: u32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !d_ff.is_multiple_of(32)
        || !h.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        x_q8_sums.handle.clone(),
        top_idx.handle.clone(),
    ];
    let outputs = [
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
    ];
    let grid = ((d_ff / 32) as u32, (batch * k_used) as u32, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_xq = ins[6];
            let mut p_xs = ins[7];
            let mut p_xsum = ins[8];
            let mut p_tidx = ins[9];
            let mut p_aq = outs[0];
            let mut p_as = outs[1];
            let mut p_asum = outs[2];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_gbps = gu_bp_v2_stride as u32;
            let mut p_gscs = gu_sc_stride as u32;
            let mut p_alpha = alpha;
            let mut p_limit = limit;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 21] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_gbps as *mut u32).cast(),
                (&mut p_gscs as *mut u32).cast(),
                (&mut p_alpha as *mut f32).cast(),
                (&mut p_limit as *mut f32).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage1_uprog24_sdot4_w32",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage1_uprog24_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 single-pass combined-`sudot4` Stage-2 MoE kernel for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_uprog24_sdot4(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_q8_qs: &GpuBuffer,
    act_q8_scales: &GpuBuffer,
    act_q8_sums: &GpuBuffer,
    top_idx: &GpuBuffer,
    top_w: &GpuBuffer,
    shared_out: &GpuBuffer,
    shared_gate: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    dn_bp_v2_stride: usize,
    dn_sc_stride: usize,
    has_shared: bool,
    has_shared_gate: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || batch == 0
        || k_used == 0
        || !h.is_multiple_of(32)
        || !d_ff.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_q8_qs.handle.clone(),
        act_q8_scales.handle.clone(),
        act_q8_sums.handle.clone(),
        top_idx.handle.clone(),
        top_w.handle.clone(),
        shared_out.handle.clone(),
        shared_gate.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = h.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, batch as u32);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_aq = ins[3];
            let mut p_as = ins[4];
            let mut p_asum = ins[5];
            let mut p_tidx = ins[6];
            let mut p_tw = ins[7];
            let mut p_so = ins[8];
            let mut p_sg = ins[9];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_dbps = dn_bp_v2_stride as u32;
            let mut p_dscs = dn_sc_stride as u32;
            let mut p_hsh = has_shared as c_int;
            let mut p_hsg = has_shared_gate as c_int;
            let mut params: [*mut c_void; 18] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_aq as *mut HipDevicePtr).cast(),
                (&mut p_as as *mut HipDevicePtr).cast(),
                (&mut p_asum as *mut HipDevicePtr).cast(),
                (&mut p_tidx as *mut HipDevicePtr).cast(),
                (&mut p_tw as *mut HipDevicePtr).cast(),
                (&mut p_so as *mut HipDevicePtr).cast(),
                (&mut p_sg as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_dbps as *mut u32).cast(),
                (&mut p_dscs as *mut u32).cast(),
                (&mut p_hsh as *mut c_int).cast(),
                (&mut p_hsg as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_stage2_uprog24_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_stage2_uprog24_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused TP2 BF16 RDMA exchange + DeepSeek V4.1 mHC post update reading zero-copy `recv_dptr`
/// directly after `exchange_peer_mr_raw` (eliminates `copy_u32_fast` launch & 4x redundant reads).
#[allow(clippy::too_many_arguments)]
/// Single-CTA parallel super-tile + legacy tile16 metadata builder (Qwen4 DQ4/DQ3 MoE).
/// Writes 68-stride super-tile metadata (`super_meta`/`super_count`) and 34-stride
/// legacy tile16 metadata (`legacy_meta`/`legacy_count`) from `top_idx`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_build(
    dev: &Device,
    top_idx: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    legacy_meta: &GpuBuffer,
    legacy_count: &GpuBuffer,
    n_slots: usize,
    k_used: usize,
    n_experts: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || n_slots == 0
        || k_used == 0
        || n_experts == 0
        || n_experts > 512
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [top_idx.handle.clone()];
    let outputs = [
        super_meta.handle.clone(),
        super_count.handle.clone(),
        legacy_meta.handle.clone(),
        legacy_count.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_top = ins[0];
            let mut p_sm = outs[0];
            let mut p_sc = outs[1];
            let mut p_lm = outs[2];
            let mut p_lc = outs[3];
            let mut p_ns = n_slots as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_ne = n_experts as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_top as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_lm as *mut HipDevicePtr).cast(),
                (&mut p_lc as *mut HipDevicePtr).cast(),
                (&mut p_ns as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_ne as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_build_kernel",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_build_kernel failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 gate+up+SwiGLU+FWHT-32 super-tile stage-1 kernel (HIPRTC).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage1_uprog24(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    act_out: &GpuBuffer,
    d_ff: usize,
    h: usize,
    k_used: usize,
    nb_blocks: usize,
    gu_bp_stride_u32: usize,
    gu_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [act_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_gh = ins[0];
            let mut p_gl = ins[1];
            let mut p_gs = ins[2];
            let mut p_uh = ins[3];
            let mut p_ul = ins[4];
            let mut p_us = ins[5];
            let mut p_x = ins[6];
            let mut p_sm = ins[7];
            let mut p_tc = ins[8];
            let mut p_out = outs[0];
            let mut p_dff = d_ff as c_int;
            let mut p_h = h as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = gu_bp_stride_u32 as u32;
            let mut p_scs = gu_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 16] = [
                (&mut p_gh as *mut HipDevicePtr).cast(),
                (&mut p_gl as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uh as *mut HipDevicePtr).cast(),
                (&mut p_ul as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage1_uprog24_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage1_uprog24_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ4 down_proj super-tile stage-2 kernel (HIPRTC), writes `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_uprog24(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_bp_stride_u32: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [slot_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_dh = ins[0];
            let mut p_dl = ins[1];
            let mut p_ds = ins[2];
            let mut p_act = ins[3];
            let mut p_sm = ins[4];
            let mut p_tc = ins[5];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_bps = dn_bp_stride_u32 as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 13] = [
                (&mut p_dh as *mut HipDevicePtr).cast(),
                (&mut p_dl as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_act as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_bps as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage2_uprog24_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage2_uprog24_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Qwen4 DQ3/U3Sliced down_proj super-tile stage-2 kernel (HIPRTC), writes `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_supertile_stage2_u3(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    super_meta: &GpuBuffer,
    super_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    h: usize,
    d_ff: usize,
    k_used: usize,
    nb_blocks: usize,
    dn_b2_u32_stride: usize,
    dn_b1_u32_stride: usize,
    dn_sc_stride_u32: usize,
    max_tiles: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || nb_blocks == 0
        || max_tiles == 0
        || h == 0
        || d_ff == 0
        || k_used == 0
        || !h.is_multiple_of(128)
        || !d_ff.is_multiple_of(128)
        || !dn_sc_stride_u32.is_multiple_of(2)
    {
        return false;
    }
    let Some(rt) = runtime_strict() else {
        return false;
    };
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        super_meta.handle.clone(),
        super_count.handle.clone(),
    ];
    let outputs = [slot_out.handle.clone()];
    let grid_x = (nb_blocks * max_tiles) as u32;
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_ds = ins[2];
            let mut p_act = ins[3];
            let mut p_sm = ins[4];
            let mut p_tc = ins[5];
            let mut p_out = outs[0];
            let mut p_h = h as c_int;
            let mut p_dff = d_ff as c_int;
            let mut p_ku = k_used as c_int;
            let mut p_nb = nb_blocks as c_int;
            let mut p_b2s = dn_b2_u32_stride as u32;
            let mut p_b1s = dn_b1_u32_stride as u32;
            let mut p_scs = dn_sc_stride_u32 as u32;
            let mut params: [*mut c_void; 14] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_ds as *mut HipDevicePtr).cast(),
                (&mut p_act as *mut HipDevicePtr).cast(),
                (&mut p_sm as *mut HipDevicePtr).cast(),
                (&mut p_tc as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_dff as *mut c_int).cast(),
                (&mut p_ku as *mut c_int).cast(),
                (&mut p_nb as *mut c_int).cast(),
                (&mut p_b2s as *mut u32).cast(),
                (&mut p_b1s as *mut u32).cast(),
                (&mut p_scs as *mut u32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "moe_supertile_stage2_u3_wmma",
                (grid_x, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("moe_supertile_stage2_u3_wmma failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_dsv41_mhc_post_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    block_out: &GpuBuffer,
    residual: &GpuBuffer,
    post_w: &GpuBuffer,
    comb_w: &GpuBuffer,
    out_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
) -> Result<Option<bool>, String> {
    let n_f32 = batch * hidden;
    if !can_use_hiprtc(dev)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || hc == 0
        || hc > 4
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_pairs = n_f32 / 2;
    let n_bytes = n_pairs * 4;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else { return Ok(None) };
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    let vec4_grid = move |a: usize, b: usize| -> u32 {
        if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
            (n_pairs / 4).div_ceil(256).max(1) as u32
        } else {
            n_pairs.div_ceil(256).max(1) as u32
        }
    };
    let inputs = [
        block_out.handle.clone(),
        residual.handle.clone(),
        post_w.handle.clone(),
        comb_w.handle.clone(),
    ];
    let outputs = [out_streams.handle.clone()];
    let comm_cl = Arc::clone(comm);
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err("fused RDMA mhc_post disallowed during capture"));
                }
                let stream: HipStream = stream.cast();
                let b_ptr: HipDevicePtr = reads[0].ptr.cast();
                let r_ptr: HipDevicePtr = reads[1].ptr.cast();
                let pw_ptr: HipDevicePtr = reads[2].ptr.cast();
                let cw_ptr: HipDevicePtr = reads[3].ptr.cast();
                let o_ptr: HipDevicePtr = writes[0].ptr.cast();
                if b_ptr.is_null()
                    || r_ptr.is_null()
                    || pw_ptr.is_null()
                    || cw_ptr.is_null()
                    || o_ptr.is_null()
                {
                    return Err(hiprtc_err(
                        "fused RDMA mhc_post received null device pointer",
                    ));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                rt.pack_bf16_and_sync(
                    stream,
                    b_ptr,
                    send_dptr,
                    n_pairs,
                    vec4_grid(b_ptr as usize, send_d_addr),
                )?;

                let remote_off =
                    comm_cl
                        .exchange_peer_mr_raw(n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                let mut p_bo = b_ptr;
                let mut p_peer = peer_dptr;
                let mut p_res = r_ptr;
                let mut p_pw = pw_ptr;
                let mut p_cw = cw_ptr;
                let mut p_out = o_ptr;
                let mut p_b = batch as c_int;
                let mut p_hc = hc as c_int;
                let mut p_h = hidden as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_bo as *mut HipDevicePtr).cast(),
                    (&mut p_peer as *mut HipDevicePtr).cast(),
                    (&mut p_res as *mut HipDevicePtr).cast(),
                    (&mut p_pw as *mut HipDevicePtr).cast(),
                    (&mut p_cw as *mut HipDevicePtr).cast(),
                    (&mut p_out as *mut HipDevicePtr).cast(),
                    (&mut p_b as *mut c_int).cast(),
                    (&mut p_hc as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                ];
                let post_grid = n_f32.div_ceil(256).max(1) as u32;
                rt.launch_on_stream(
                    stream,
                    "dsv41_mhc_post_add_peer_bf16_w32",
                    (post_grid, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("dsv41_mhc_post_add_peer_bf16_w32 failed"))
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

/// Fused single-pass Engram conditional memory gate (`2x extract + 2x rms_norm + signed_sqrt_dot_gate`).
#[allow(clippy::too_many_arguments)]
pub fn try_dsv41_engram_gate_fused(
    dev: &Device,
    eg_kv: &GpuBuffer,
    eg_gate_w: Option<&GpuBuffer>,
    res_streams: &GpuBuffer,
    batch: usize,
    hc: usize,
    hidden: usize,
    eps: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev) || batch == 0 || hc == 0 || hidden == 0 {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let has_w = eg_gate_w.is_some();
    let gw_handle = eg_gate_w.map_or_else(|| eg_kv.handle.clone(), |b| b.handle.clone());
    let inputs = [eg_kv.handle.clone(), gw_handle];
    let outputs = [res_streams.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_kv = ins[0];
            let mut p_gw = ins[1];
            let mut p_res = outs[0];
            let mut p_hc = hc as c_int;
            let mut p_h = hidden as c_int;
            let mut p_eps = eps;
            let mut p_hw = has_w as c_int;
            let mut params: [*mut c_void; 7] = [
                (&mut p_kv as *mut HipDevicePtr).cast(),
                (&mut p_gw as *mut HipDevicePtr).cast(),
                (&mut p_res as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
                (&mut p_hw as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dsv41_engram_gate_fused_w32",
                (batch as u32, hc as u32, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dsv41_engram_gate_fused_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused DeepSeek V4.1 mHC pre collapse + RMSNorm + FWHT-32 + Q8_1 blocksum (`B=1`).
#[allow(clippy::too_many_arguments)]
pub fn try_dsv41_mhc_pre_rms_norm_fwht_q8_1(
    dev: &Device,
    streams: &GpuBuffer,
    pre_w: &GpuBuffer,
    norm_w: &GpuBuffer,
    cur_out: &GpuBuffer,
    normed_out: &GpuBuffer,
    q8_qs: &GpuBuffer,
    q8_scales: &GpuBuffer,
    q8_sums: &GpuBuffer,
    hc: usize,
    hidden: usize,
    eps: f32,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || hc == 0
        || hc > 8
        || hidden == 0
        || !hidden.is_multiple_of(32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        streams.handle.clone(),
        pre_w.handle.clone(),
        norm_w.handle.clone(),
    ];
    let outputs = [
        cur_out.handle.clone(),
        normed_out.handle.clone(),
        q8_qs.handle.clone(),
        q8_scales.handle.clone(),
        q8_sums.handle.clone(),
    ];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_st = ins[0];
            let mut p_pw = ins[1];
            let mut p_nw = ins[2];
            let mut p_cur = outs[0];
            let mut p_nrm = outs[1];
            let mut p_qq = outs[2];
            let mut p_qs = outs[3];
            let mut p_qm = outs[4];
            let mut p_hc = hc as c_int;
            let mut p_h = hidden as c_int;
            let mut p_eps = eps;
            let mut params: [*mut c_void; 11] = [
                (&mut p_st as *mut HipDevicePtr).cast(),
                (&mut p_pw as *mut HipDevicePtr).cast(),
                (&mut p_nw as *mut HipDevicePtr).cast(),
                (&mut p_cur as *mut HipDevicePtr).cast(),
                (&mut p_nrm as *mut HipDevicePtr).cast(),
                (&mut p_qq as *mut HipDevicePtr).cast(),
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_qm as *mut HipDevicePtr).cast(),
                (&mut p_hc as *mut c_int).cast(),
                (&mut p_h as *mut c_int).cast(),
                (&mut p_eps as *mut f32).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "dsv41_mhc_pre_rms_norm_fwht_q8_1_w32",
                (1, 1, 1),
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("dsv41_mhc_pre_rms_norm_fwht_q8_1_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Fused TP2 BF16 RDMA exchange + NemoChonk `wide_res_write_inplace` reading zero-copy `recv_dptr`.
#[allow(clippy::too_many_arguments)]
pub fn try_dist_exchange_bf16_nemochonk_wide_res_write_hip(
    dev: &Device,
    comm: &Arc<dyn crate::dist::CommBackend>,
    streams: &GpuBuffer,
    mix: &GpuBuffer,
    write_w: &GpuBuffer,
    update: &GpuBuffer,
    batch: usize,
    hidden: usize,
    hc: usize,
) -> Result<Option<bool>, String> {
    let n_f32 = batch * hidden;
    if !can_use_hiprtc(dev)
        || n_f32 == 0
        || !n_f32.is_multiple_of(2)
        || hc == 0
        || hc > 8
        || comm.world_size() != 2
        || !matches!(comm.wire_dtype(), crate::dist::WireDType::Bf16)
    {
        return Ok(None);
    }
    let Some((send_hptr, send_len, recv_hptr, recv_len)) = comm.rdma_mr_ptrs() else {
        return Ok(None);
    };
    let n_pairs = n_f32 / 2;
    let n_bytes = n_pairs * 4;
    if n_bytes > send_len || n_bytes > recv_len / 2 {
        return Ok(None);
    }
    let Some(rt) = runtime() else { return Ok(None) };
    let Some((send_d_addr, recv_d_addr)) =
        get_or_register_rdma_mrs(rt.api, comm, send_hptr, send_len, recv_hptr, recv_len)
            .map(|(s, r)| (s as usize, r as usize))
    else {
        return Ok(None);
    };
    let vec4_grid = move |a: usize, b: usize| -> u32 {
        if n_pairs.is_multiple_of(4) && (a & 15) == 0 && (b & 15) == 0 {
            (n_pairs / 4).div_ceil(256).max(1) as u32
        } else {
            n_pairs.div_ceil(256).max(1) as u32
        }
    };
    let inputs = [
        mix.handle.clone(),
        write_w.handle.clone(),
        update.handle.clone(),
    ];
    let outputs = [streams.handle.clone()];
    let comm_cl = Arc::clone(comm);
    let res = unsafe {
        dev.client.enqueue_external::<HipServer, ()>(
            &inputs,
            &outputs,
            move |stream, reads, writes, capturing| {
                if capturing {
                    return Err(hiprtc_err(
                        "fused RDMA wide_res_write disallowed during capture",
                    ));
                }
                let stream: HipStream = stream.cast();
                let m_ptr: HipDevicePtr = reads[0].ptr.cast();
                let w_ptr: HipDevicePtr = reads[1].ptr.cast();
                let u_ptr: HipDevicePtr = reads[2].ptr.cast();
                let s_ptr: HipDevicePtr = writes[0].ptr.cast();
                if m_ptr.is_null() || w_ptr.is_null() || u_ptr.is_null() || s_ptr.is_null() {
                    return Err(hiprtc_err("fused RDMA wide_res_write received null ptr"));
                }
                let send_dptr = send_d_addr as HipDevicePtr;
                let recv_dptr = recv_d_addr as HipDevicePtr;
                rt.pack_bf16_and_sync(
                    stream,
                    u_ptr,
                    send_dptr,
                    n_pairs,
                    vec4_grid(u_ptr as usize, send_d_addr),
                )?;

                let remote_off =
                    comm_cl
                        .exchange_peer_mr_raw(n_bytes)
                        .map_err(|e| ServerError::Generic {
                            reason: format!("rdma exchange failed: {e}"),
                            backtrace: Default::default(),
                        })?;
                let peer_dptr = recv_dptr.cast::<u8>().add(remote_off).cast::<c_void>();

                let mut p_st = s_ptr;
                let mut p_mx = m_ptr;
                let mut p_ww = w_ptr;
                let mut p_up = u_ptr;
                let mut p_pr = peer_dptr;
                let mut p_b = batch as c_int;
                let mut p_h = hidden as c_int;
                let mut p_hc = hc as c_int;
                let mut params: [*mut c_void; 8] = [
                    (&mut p_st as *mut HipDevicePtr).cast(),
                    (&mut p_mx as *mut HipDevicePtr).cast(),
                    (&mut p_ww as *mut HipDevicePtr).cast(),
                    (&mut p_up as *mut HipDevicePtr).cast(),
                    (&mut p_pr as *mut HipDevicePtr).cast(),
                    (&mut p_b as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_hc as *mut c_int).cast(),
                ];
                let post_grid = n_f32.div_ceil(256).max(1) as u32;
                rt.launch_on_stream(
                    stream,
                    "nemochonk_wide_res_write_add_peer_bf16_w32",
                    (post_grid, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("nemochonk_wide_res_write_add_peer_bf16_w32 failed"))
            },
        )
    };
    match res {
        Ok(()) => {
            dev.record_launch();
            dev.record_launch();
            dev.hal_progress().mark_all_completed_up_to_submitted();
            Ok(Some(true))
        }
        Err(e) => Err(format!("{e:?}")),
    }
}

/// HIPRTC Wave32 dense `B=1` Row-Quad `sudot4` GEMV for `U3Sliced`/`U2I8`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u3_u2_sdot4(
    dev: &Device,
    plane_b2: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    has_b1: bool,
    group64: bool,
    prefix_2bit: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b2.len.is_multiple_of(4)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b2.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_quads = rows.div_ceil(4);
    let use_mw = rows <= 64 && (cols >> 5) >= 64;
    let (kname, grid, block) = if use_mw {
        ("gemv_u3_u2_sdot4_mw_w32", (rows as u32, 1, 1), (256, 1, 1))
    } else {
        (
            "gemv_u3_u2_sdot4_w32",
            (row_quads.div_ceil(4) as u32, 1, 1),
            (128, 1, 1),
        )
    };
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b2 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_hb1 = has_b1 as c_int;
            let mut p_g64 = group64 as c_int;
            let mut p_p2 = prefix_2bit as c_int;
            let mut params: [*mut c_void; 12] = [
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_hb1 as *mut c_int).cast(),
                (&mut p_g64 as *mut c_int).cast(),
                (&mut p_p2 as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, block, &mut params)
                .map_err(|()| hiprtc_err("gemv_u3_u2_sdot4 launch failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg24`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog24_sdot4(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    x_blk_offset: usize,
    y_offset: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_hi.len.is_multiple_of(2)
        || !plane_lo.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_xb = x_blk_offset as c_int;
            let mut p_yo = y_offset as c_int;
            let mut params: [*mut c_void; 11] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_xb as *mut c_int).cast(),
                (&mut p_yo as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog24_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog24_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg46`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog46_sdot4(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b2: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_bits: u8,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(2)
        || !plane_b2.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b4.handle.clone(),
        plane_b2.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let pb = (prefix_bits as c_int).clamp(4, 6);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b4 = ins[0];
            let mut p_b2 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_pb = pb;
            let mut params: [*mut c_void; 10] = [
                (&mut p_b4 as *mut HipDevicePtr).cast(),
                (&mut p_b2 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_pb as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog46_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog46_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass combined-`sudot4` GEMV for `UProg45`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_uprog45_sdot4(
    dev: &Device,
    plane_b4: &GpuBuffer,
    plane_b1: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    x_sums: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
    prefix_4bit: bool,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !plane_b4.len.is_multiple_of(2)
        || !plane_b1.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_b4.handle.clone(),
        plane_b1.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
        x_sums.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_b4 = ins[0];
            let mut p_b1 = ins[1];
            let mut p_sc = ins[2];
            let mut p_xq = ins[3];
            let mut p_xs = ins[4];
            let mut p_xsum = ins[5];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut p_p4 = prefix_4bit as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_b4 as *mut HipDevicePtr).cast(),
                (&mut p_b1 as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_xsum as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
                (&mut p_p4 as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_uprog45_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_uprog45_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 dense `B=1` Row-Pair single-pass `sudot4` GEMV for `U8_H`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemv_u8_h_sdot4(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_qs: &GpuBuffer,
    x_scales: &GpuBuffer,
    out: &GpuBuffer,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc_in_graph(dev)
        || rows == 0
        || !cols.is_multiple_of(32)
        || !qs.len.is_multiple_of(2)
        || !x_qs.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        qs.handle.clone(),
        scales.handle.clone(),
        x_qs.handle.clone(),
        x_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let row_pairs = rows.div_ceil(2);
    let grid = (row_pairs.div_ceil(4) as u32, 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, true, move |stream, ins, outs| {
            let mut p_qs = ins[0];
            let mut p_sc = ins[1];
            let mut p_xq = ins[2];
            let mut p_xs = ins[3];
            let mut p_out = outs[0];
            let mut p_r = rows as c_int;
            let mut p_c = cols as c_int;
            let mut params: [*mut c_void; 7] = [
                (&mut p_qs as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_out as *mut HipDevicePtr).cast(),
                (&mut p_r as *mut c_int).cast(),
                (&mut p_c as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemv_u8_h_sdot4_w32",
                grid,
                (128, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("gemv_u8_h_sdot4_w32 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 fused `Q8_0 SoA` `gate + up + act` (`0=SwiGLU`, `1=GeGLU`) `64x64x64` WMMA GEMM.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (x_scale, inv_x_scale) = if cols > 16384 {
        (1.0f32 / 32.0f32, 32.0f32)
    } else {
        (1.0f32, 1.0f32)
    };
    let inputs = [
        x.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let Some((elements, scratch_bytes)) = conversion_layout(batch, cols) else {
        return false;
    };
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, gq_ptr, gs_ptr, uq_ptr, us_ptr], y_ptr, scratch| {
                let x_f16 = convert_x(
                    rt,
                    stream,
                    "cvt_f32_to_f16_vec4",
                    x_ptr,
                    scratch,
                    elements,
                    x_scale,
                )
                .map_err(|()| hiprtc_err("hiprtc cvt_f32_to_f16_vec4 failed"))?;
                let mut p_x = x_f16;
                let mut p_gq = gq_ptr;
                let mut p_gs = gs_ptr;
                let mut p_uq = uq_ptr;
                let mut p_us = us_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_inv = inv_x_scale;
                let mut p_act = act_type as c_int;
                let mut params: [*mut c_void; 13] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_gq as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uq as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_inv as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_gate_up_act_64x64_bk64",
                    (grid_64x64(batch, rows), 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_64x64_bk64 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 `UProg24` `64x128x64` WMMA GEMM (direct `float4` `x_rot`, zero conversion launch).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_64x128(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_hi = ins[0];
            let mut p_lo = ins[1];
            let mut p_sc = ins[2];
            let mut p_x = ins[3];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 8] = [
                (&mut p_hi as *mut HipDevicePtr).cast(),
                (&mut p_lo as *mut HipDevicePtr).cast(),
                (&mut p_sc as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_uprog24_64x128_bk64",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_64x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// HIPRTC Wave32 Row-Quad `64x128x64` WMMA GEMM for `fmt_id in 0..=6` (direct `float4` `x_rot`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_64x128(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    const NAMES: [&str; 7] = [
        "gemm_rq_fmt0_64x128_bk64",
        "gemm_rq_fmt1_64x128_bk64",
        "gemm_rq_fmt2_64x128_bk64",
        "gemm_rq_fmt3_64x128_bk64",
        "gemm_rq_fmt4_64x128_bk64",
        "gemm_rq_fmt5_64x128_bk64",
        "gemm_rq_fmt6_64x128_bk64",
    ];
    let Some(&kname) = NAMES.get(fmt_id as usize) else {
        return false;
    };
    if !can_use_hiprtc(dev)
        || !hiprtc_gemm_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_rot.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_64x128(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_pa = ins[0];
            let mut p_pb = ins[1];
            let mut p_sa = ins[2];
            let mut p_sb = ins[3];
            let mut p_x = ins[4];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut params: [*mut c_void; 9] = [
                (&mut p_pa as *mut HipDevicePtr).cast(),
                (&mut p_pb as *mut HipDevicePtr).cast(),
                (&mut p_sa as *mut HipDevicePtr).cast(),
                (&mut p_sb as *mut HipDevicePtr).cast(),
                (&mut p_x as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_rq_64x128_bk64 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[inline]
fn i8_q8_wmma_enabled() -> bool {
    hiprtc_gemm_enabled() && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
}

#[inline]
fn i8_rq_wmma_enabled() -> bool {
    hiprtc_gemm_enabled() && std::env::var_os("DUBU_DEV_NO_I8_RQ_WMMA").is_none()
}

#[inline]
fn pick_preq_q8_tile(batch: usize, rows: usize) -> (&'static str, u32) {
    let force_128 = std::env::var_os("DUBU_DEV_Q8_GEMM_128").is_some();
    let force_64 = std::env::var_os("DUBU_DEV_Q8_GEMM_64").is_some();
    let use_128 = if force_64 {
        false
    } else if force_128 {
        true
    } else {
        batch >= 192 && rows >= 128 && (batch.div_ceil(128) * rows.div_ceil(128)) >= 24
    };
    if use_128 {
        (
            "gemm_q8_0_soa_preq_128x128_bk64_i8",
            grid_128x128(batch, rows),
        )
    } else {
        (
            "gemm_q8_0_soa_preq_64x128_bk64_i8",
            grid_64x128(batch, rows),
        )
    }
}

#[inline]
fn q8_1_scratch_layout(batch: usize, cols: usize) -> Option<(usize, usize, usize)> {
    let total_blocks = batch.checked_mul(cols / 32)?;
    let qs_bytes = total_blocks.checked_mul(32)?;
    let sc_bytes = total_blocks.checked_mul(4)?;
    let total_bytes = qs_bytes.checked_add(sc_bytes)?;
    Some((total_blocks, qs_bytes, total_bytes))
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` INT8 WMMA (`118 TOPS` on `gfx1151`).
/// Consumes `Q8_1` activations (`x_q8_qs: [M, K/4] u32`, `x_q8_scales: [M, K/32] f32`).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_preq_i8(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || batch < 32
        || rows < 16
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = pick_preq_q8_tile(batch, rows);
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let inputs = [
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        qs.handle.clone(),
        scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_xq = ins[0];
            let mut p_xs = ins[1];
            let mut p_wq = ins[2];
            let mut p_ws = ins[3];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut params: [*mut c_void; 10] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_wq as *mut HipDevicePtr).cast(),
                (&mut p_ws as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
            ];
            rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

/// Quantize `f32` `x` once into scratch `Q8_1` and run double-buffered XOR-swizzled `Q8_0 SoA` INT8 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_i8_from_f32(
    dev: &Device,
    qs: &GpuBuffer,
    scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || batch < 32
        || rows < 16
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (kname, grid_x) = pick_preq_q8_tile(batch, rows);
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [x.handle.clone(), qs.handle.clone(), scales.handle.clone()];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, wq_ptr, ws_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_wq = wq_ptr;
                let mut p_ws = ws_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_wq as *mut HipDevicePtr).cast(),
                    (&mut p_ws as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, (grid_x, 1, 1), (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_i8_from_f32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` fused `gate+up+act` `128x64x64` INT8 WMMA.
/// Quantizes `f32` `x` once into internal scratch `Q8_1` (`act_type`: `0` = SwiGLU, `1` = GeGLU).
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act_i8_from_f32(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || !x.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8") {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        x.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let grid = (grid_128x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [x_ptr, gq_ptr, gs_ptr, uq_ptr, us_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_gq = gq_ptr;
                let mut p_gs = gs_ptr;
                let mut p_uq = uq_ptr;
                let mut p_us = us_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut p_qst = qs_row_stride_u32 as c_int;
                let mut p_spr = (scales_per_row_u32 * 2) as c_int;
                let mut p_act = act_type as c_int;
                let mut params: [*mut c_void; 13] = [
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_gq as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uq as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                    (&mut p_qst as *mut c_int).cast(),
                    (&mut p_spr as *mut c_int).cast(),
                    (&mut p_act as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
                    grid,
                    (256, 1, 1),
                    &mut params,
                )
                .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_i8_from_f32 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Pre-quantized double-buffered XOR-swizzled `Q8_0 SoA` fused `gate+up+act` `128x64x64` INT8 WMMA.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_q8_0_soa_gate_up_act_preq_i8(
    dev: &Device,
    g_qs: &GpuBuffer,
    g_scales: &GpuBuffer,
    u_qs: &GpuBuffer,
    u_scales: &GpuBuffer,
    x_q8_qs: &GpuBuffer,
    x_q8_scales: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    qs_row_stride_u32: usize,
    scales_per_row_u32: usize,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_q8_wmma_enabled()
        || batch < 32
        || rows < 32
        || !cols.is_multiple_of(64)
        || !qs_row_stride_u32.is_multiple_of(4)
        || x_q8_qs.len < batch * (cols / 4)
        || x_q8_scales.len < batch * (cols / 32)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8") {
        return false;
    }
    let inputs = [
        x_q8_qs.handle.clone(),
        x_q8_scales.handle.clone(),
        g_qs.handle.clone(),
        g_scales.handle.clone(),
        u_qs.handle.clone(),
        u_scales.handle.clone(),
    ];
    let outputs = [out.handle.clone()];
    let grid = (grid_128x64(batch, rows), 1, 1);
    let ok = unsafe {
        enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
            let mut p_xq = ins[0];
            let mut p_xs = ins[1];
            let mut p_gq = ins[2];
            let mut p_gs = ins[3];
            let mut p_uq = ins[4];
            let mut p_us = ins[5];
            let mut p_y = outs[0];
            let mut p_m = batch as c_int;
            let mut p_n = rows as c_int;
            let mut p_k = cols as c_int;
            let mut p_qst = qs_row_stride_u32 as c_int;
            let mut p_spr = (scales_per_row_u32 * 2) as c_int;
            let mut p_act = act_type as c_int;
            let mut params: [*mut c_void; 13] = [
                (&mut p_xq as *mut HipDevicePtr).cast(),
                (&mut p_xs as *mut HipDevicePtr).cast(),
                (&mut p_gq as *mut HipDevicePtr).cast(),
                (&mut p_gs as *mut HipDevicePtr).cast(),
                (&mut p_uq as *mut HipDevicePtr).cast(),
                (&mut p_us as *mut HipDevicePtr).cast(),
                (&mut p_y as *mut HipDevicePtr).cast(),
                (&mut p_m as *mut c_int).cast(),
                (&mut p_n as *mut c_int).cast(),
                (&mut p_k as *mut c_int).cast(),
                (&mut p_qst as *mut c_int).cast(),
                (&mut p_spr as *mut c_int).cast(),
                (&mut p_act as *mut c_int).cast(),
            ];
            rt.launch_on_stream(
                stream,
                "gemm_q8_0_soa_gate_up_act_preq_128x64_bk64_i8",
                grid,
                (256, 1, 1),
                &mut params,
            )
            .map_err(|()| hiprtc_err("hiprtc gemm_q8_0_soa_gate_up_act_preq_i8 failed"))
        })
    };
    if ok {
        dev.record_launch();
    }
    ok
}

#[inline]
fn pick_preq_rq_tile(batch: usize, rows: usize) -> (bool, u32) {
    let force_128 = std::env::var_os("DUBU_DEV_RQ_GEMM_128").is_some();
    let force_64 = std::env::var_os("DUBU_DEV_RQ_GEMM_64").is_some();
    let use_128 = if force_64 {
        false
    } else if force_128 {
        true
    } else {
        batch >= 192 && rows >= 128 && (batch.div_ceil(128) * rows.div_ceil(128)) >= 24
    };
    if use_128 {
        (true, grid_128x128(batch, rows))
    } else {
        (false, grid_64x128(batch, rows))
    }
}

/// W4A8 double-buffered XOR-swizzled `UProg24` INT8 WMMA (`128x128` at large M, `64x128` otherwise).
/// Returns `false` when disabled (`DUBU_DEV_NO_I8_RQ_WMMA=1`) so callers use CubeCL `128x128_k32`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_uprog24_i8_from_f32(
    dev: &Device,
    plane_hi: &GpuBuffer,
    plane_lo: &GpuBuffer,
    scales: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = if use_128 {
        "gemm_uprog24_preq_128x128_bk64_i8"
    } else {
        "gemm_uprog24_preq_64x128_bk64_i8"
    };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        plane_hi.handle.clone(),
        plane_lo.handle.clone(),
        scales.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [hi_ptr, lo_ptr, sc_ptr, x_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_hi = hi_ptr;
                let mut p_lo = lo_ptr;
                let mut p_sc = sc_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 9] = [
                    (&mut p_hi as *mut HipDevicePtr).cast(),
                    (&mut p_lo as *mut HipDevicePtr).cast(),
                    (&mut p_sc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_uprog24_preq_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Exact W{2,3,5,6,8}A8 double-buffered XOR-swizzled Row-Quad INT8 WMMA (`fmt_id != 2`).
/// Uses `128x128` at large M and `64x128` otherwise; skips `DQ2` at `batch < 96`.
/// Returns `false` when disabled (`DUBU_DEV_NO_I8_RQ_WMMA=1`) so callers use CubeCL `128x128_k32`.
#[allow(clippy::too_many_arguments)]
pub fn try_gemm_rq_i8_from_f32(
    dev: &Device,
    plane_a: &GpuBuffer,
    plane_b: &GpuBuffer,
    scales_a: &GpuBuffer,
    scales_b: &GpuBuffer,
    x_rot: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    rows: usize,
    cols: usize,
    fmt_id: u32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !i8_rq_wmma_enabled()
        || batch < 16
        || rows < 32
        || !cols.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || !plane_a.len.is_multiple_of(4)
        || !plane_b.len.is_multiple_of(4)
        || ((fmt_id == 0 || fmt_id == 6) && batch < 96)
        || (fmt_id == 4 && batch >= 192 && std::env::var_os("DUBU_DEV_I8_DQ56_128").is_none())
        || (fmt_id == 3
            && batch >= 192
            && std::env::var_os("DUBU_DEV_I8_DQ56_128").is_none()
            && std::env::var_os("DUBU_DEV_I8_DQ5_128").is_none())
    {
        return false;
    }
    let (use_128, grid_x) = pick_preq_rq_tile(batch, rows);
    let kname = match (use_128, fmt_id) {
        (true, 0) => "gemm_rq_fmt0_preq_128x128_bk64_i8",
        (true, 1) => "gemm_rq_fmt1_preq_128x128_bk64_i8",
        (true, 3) => "gemm_rq_fmt3_preq_128x128_bk64_i8",
        (true, 4) => "gemm_rq_fmt4_preq_128x128_bk64_i8",
        (true, 5) => "gemm_rq_fmt5_preq_128x128_bk64_i8",
        (true, 6) => "gemm_rq_fmt6_preq_128x128_bk64_i8",
        (false, 0) => "gemm_rq_fmt0_preq_64x128_bk64_i8",
        (false, 1) => "gemm_rq_fmt1_preq_64x128_bk64_i8",
        (false, 3) => "gemm_rq_fmt3_preq_64x128_bk64_i8",
        (false, 4) => "gemm_rq_fmt4_preq_64x128_bk64_i8",
        (false, 5) => "gemm_rq_fmt5_preq_64x128_bk64_i8",
        (false, 6) => "gemm_rq_fmt6_preq_64x128_bk64_i8",
        _ => return false,
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let Some((total_blocks, qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, cols) else {
        return false;
    };
    let inputs = [
        plane_a.handle.clone(),
        plane_b.handle.clone(),
        scales_a.handle.clone(),
        scales_b.handle.clone(),
        x_rot.handle.clone(),
    ];
    let grid = (grid_x, 1, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            scratch_bytes,
            move |stream, [pa_ptr, pb_ptr, sa_ptr, sb_ptr, x_ptr], y_ptr, scratch| {
                let mut p_x = x_ptr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(qs_bytes).cast::<c_void>();
                let mut p_nb = total_blocks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((total_blocks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc quantize_f32_to_q8_1_w32 failed"))?;
                let mut p_pa = pa_ptr;
                let mut p_pb = pb_ptr;
                let mut p_sa = sa_ptr;
                let mut p_sb = sb_ptr;
                let mut p_y = y_ptr;
                let mut p_m = batch as c_int;
                let mut p_n = rows as c_int;
                let mut p_k = cols as c_int;
                let mut params: [*mut c_void; 10] = [
                    (&mut p_pa as *mut HipDevicePtr).cast(),
                    (&mut p_pb as *mut HipDevicePtr).cast(),
                    (&mut p_sa as *mut HipDevicePtr).cast(),
                    (&mut p_sb as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_y as *mut HipDevicePtr).cast(),
                    (&mut p_m as *mut c_int).cast(),
                    (&mut p_n as *mut c_int).cast(),
                    (&mut p_k as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, grid, (256, 1, 1), &mut params)
                    .map_err(|()| hiprtc_err("hiprtc gemm_rq_preq_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

// =========================================================================
// Wave 2C: Grouped Tile-16 Double-Buffered INT8 WMMA MoE Wrappers (gfx11*)
// =========================================================================

#[inline]
pub fn moe_wmma_i8_enabled() -> bool {
    hiprtc_gemm_enabled() && std::env::var_os("DUBU_DEV_HIPRTC_MOE_WMMA").is_some()
}

/// Fused `quantize(x) -> MoE Stage-1 UProg24 INT8 WMMA (FWHT_32+Q8_1) -> Stage-2 UProg24 INT8 WMMA`.
/// Writes `slot_out` (`[batch*k_used, h] f32`); caller runs `launch_moe_reduce_slots_with_shared`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_forward_uprog24_wmma_i8(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_bp_stride: usize,
    gu_sc_stride: usize,
    dn_bp_stride: usize,
    dn_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11
        || !rt.has_fn("moe_stage1_uprog24_wmma_tile16_k64_i8")
        || !rt.has_fn("moe_stage2_uprog24_wmma_tile16_k64_i8")
    {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((x_blks, x_qs_bytes, x_raw)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let x_end = x_raw.next_multiple_of(16);
    let Some((act_blks, act_qs_bytes, act_raw)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let Some(scratch_bytes) = x_end.checked_add(act_raw) else {
        return false;
    };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [gh, gl, gs, uh, ul, us, dh, dl, ds, xr, tm, tc], so_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe quantize_x failed"))?;

                let mut p_aq = scratch.cast::<u8>().add(x_end).cast::<c_void>();
                let mut p_as = scratch
                    .cast::<u8>()
                    .add(x_end + act_qs_bytes)
                    .cast::<c_void>();
                let mut p_gh = gh;
                let mut p_gl = gl;
                let mut p_gs = gs;
                let mut p_uh = uh;
                let mut p_ul = ul;
                let mut p_us = us;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gubs = gu_bp_stride as c_uint;
                let mut p_guss = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = 1;
                let mut p_mode: c_int = 1;
                let mut s1p: [*mut c_void; 23] = [
                    (&mut p_gh as *mut HipDevicePtr).cast(),
                    (&mut p_gl as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uh as *mut HipDevicePtr).cast(),
                    (&mut p_ul as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gubs as *mut c_uint).cast(),
                    (&mut p_guss as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage1_uprog24_wmma_tile16_k64_i8",
                    g1,
                    (128, 1, 1),
                    &mut s1p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage1_uprog24_wmma_i8 failed"))?;

                let _ = act_blks;
                let mut p_dh = dh;
                let mut p_dl = dl;
                let mut p_ds = ds;
                let mut p_so = so_ptr;
                let mut p_dnbs = dn_bp_stride as c_uint;
                let mut p_dnss = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 13] = [
                    (&mut p_dh as *mut HipDevicePtr).cast(),
                    (&mut p_dl as *mut HipDevicePtr).cast(),
                    (&mut p_ds as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_dnbs as *mut c_uint).cast(),
                    (&mut p_dnss as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage2_uprog24_wmma_tile16_k64_i8",
                    g2,
                    (128, 1, 1),
                    &mut s2p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage2_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-1 `UProg24` `M16xN64xK64` INT8 WMMA writing `f32` `act_out` (supports `fuse_fwht`).
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_uprog24_wmma_i8(
    dev: &Device,
    gate_hi: &GpuBuffer,
    gate_lo: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_hi: &GpuBuffer,
    up_lo: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_bp_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    fuse_fwht: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("moe_stage1_uprog24_wmma_tile16_k64_i8") {
        return false;
    }
    let Some((x_blks, x_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let inputs = [
        gate_hi.handle.clone(),
        gate_lo.handle.clone(),
        gate_sc.handle.clone(),
        up_hi.handle.clone(),
        up_lo.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            act_out,
            scratch_bytes,
            move |stream, [gh, gl, gs, uh, ul, us, xr, tm, tc], ao_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_s1 quantize_x failed"))?;
                let mut p_gh = gh;
                let mut p_gl = gl;
                let mut p_gs = gs;
                let mut p_uh = uh;
                let mut p_ul = ul;
                let mut p_us = us;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32 = ao_ptr;
                let mut p_aq: HipDevicePtr = std::ptr::null_mut();
                let mut p_as: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gubs = gu_bp_stride as c_uint;
                let mut p_guss = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = if fuse_fwht { 1 } else { 0 };
                let mut p_mode: c_int = 0;
                let mut s1p: [*mut c_void; 23] = [
                    (&mut p_gh as *mut HipDevicePtr).cast(),
                    (&mut p_gl as *mut HipDevicePtr).cast(),
                    (&mut p_gs as *mut HipDevicePtr).cast(),
                    (&mut p_uh as *mut HipDevicePtr).cast(),
                    (&mut p_ul as *mut HipDevicePtr).cast(),
                    (&mut p_us as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gubs as *mut c_uint).cast(),
                    (&mut p_guss as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage1_uprog24_wmma_tile16_k64_i8",
                    g1,
                    (128, 1, 1),
                    &mut s1p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage1_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-2 `UProg24` `M16xN64xK64` INT8 WMMA consuming `f32` `act_rot` -> `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_uprog24_wmma_i8(
    dev: &Device,
    down_hi: &GpuBuffer,
    down_lo: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    dn_bp_stride: usize,
    dn_sc_stride: usize,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !d_ff.is_multiple_of(64)
        || !h.is_multiple_of(64)
        || !act_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn("moe_stage2_uprog24_wmma_tile16_k64_i8") {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((act_blks, act_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let inputs = [
        down_hi.handle.clone(),
        down_lo.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [dh, dl, ds, ar, tm, tc], so_ptr, scratch| {
                let mut p_x = ar;
                let mut p_aq = scratch;
                let mut p_as = scratch.cast::<u8>().add(act_qs_bytes).cast::<c_void>();
                let mut p_nb = act_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((act_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_s2 quantize_act failed"))?;
                let mut p_dh = dh;
                let mut p_dl = dl;
                let mut p_ds = ds;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_so = so_ptr;
                let mut p_h = h as c_int;
                let mut p_dff = d_ff as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_dnbs = dn_bp_stride as c_uint;
                let mut p_dnss = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 13] = [
                    (&mut p_dh as *mut HipDevicePtr).cast(),
                    (&mut p_dl as *mut HipDevicePtr).cast(),
                    (&mut p_ds as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_dnbs as *mut c_uint).cast(),
                    (&mut p_dnss as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "moe_stage2_uprog24_wmma_tile16_k64_i8",
                    g2,
                    (128, 1, 1),
                    &mut s2p,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_stage2_uprog24_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-1 Row-Quad `U3_SLICED`/`U2_I8` `M16xN64xK64` INT8 WMMA writing `f32` `act_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage1_rq_wmma_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    act_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_b2_v4_stride: usize,
    gu_b1_v4_stride: usize,
    gu_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    has_b1: bool,
    fuse_fwht: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let kname = if has_b1 {
        "moe_stage1_rq_fmt1_wmma_tile16_k64_i8"
    } else {
        "moe_stage1_rq_fmt0_wmma_tile16_k64_i8"
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let Some((x_blks, x_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            act_out,
            scratch_bytes,
            move |stream, [gb2, gb1, gsc, ub2, ub1, usc, xr, tm, tc], ao_ptr, scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_s1 quantize_x failed"))?;
                let mut p_gb2 = gb2;
                let mut p_gb1 = gb1;
                let mut p_gsc = gsc;
                let mut p_ub2 = ub2;
                let mut p_ub1 = ub1;
                let mut p_usc = usc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32 = ao_ptr;
                let mut p_aq: HipDevicePtr = std::ptr::null_mut();
                let mut p_as: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_b2s = gu_b2_v4_stride as c_uint;
                let mut p_b1s = gu_b1_v4_stride as c_uint;
                let mut p_scs = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = if fuse_fwht { 1 } else { 0 };
                let mut p_mode: c_int = 0;
                let mut s1p: [*mut c_void; 24] = [
                    (&mut p_gb2 as *mut HipDevicePtr).cast(),
                    (&mut p_gb1 as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_ub2 as *mut HipDevicePtr).cast(),
                    (&mut p_ub1 as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_b2s as *mut c_uint).cast(),
                    (&mut p_b1s as *mut c_uint).cast(),
                    (&mut p_scs as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, kname, g1, (128, 1, 1), &mut s1p)
                    .map_err(|()| hiprtc_err("hiprtc moe_stage1_rq_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// MoE Stage-2 Row-Quad `U3_SLICED`/`U2_I8` `M16xN64xK64` INT8 WMMA consuming `f32` `act_rot` -> `slot_out`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_stage2_rq_wmma_i8(
    dev: &Device,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    act_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    has_b1: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !d_ff.is_multiple_of(64)
        || !h.is_multiple_of(64)
        || !act_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let kname = if has_b1 {
        "moe_stage2_rq_fmt1_wmma_tile16_k64_i8"
    } else {
        "moe_stage2_rq_fmt0_wmma_tile16_k64_i8"
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(kname) {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((act_blks, act_qs_bytes, scratch_bytes)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let inputs = [
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        act_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream, [db2, db1, dsc, ar, tm, tc], so_ptr, scratch| {
                let mut p_x = ar;
                let mut p_aq = scratch;
                let mut p_as = scratch.cast::<u8>().add(act_qs_bytes).cast::<c_void>();
                let mut p_nb = act_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((act_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_s2 quantize_act failed"))?;
                let mut p_db2 = db2;
                let mut p_db1 = db1;
                let mut p_dsc = dsc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_so = so_ptr;
                let mut p_h = h as c_int;
                let mut p_dff = d_ff as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_b2s = dn_b2_v4_stride as c_uint;
                let mut p_b1s = dn_b1_v4_stride as c_uint;
                let mut p_scs = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 14] = [
                    (&mut p_db2 as *mut HipDevicePtr).cast(),
                    (&mut p_db1 as *mut HipDevicePtr).cast(),
                    (&mut p_dsc as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_b2s as *mut c_uint).cast(),
                    (&mut p_b1s as *mut c_uint).cast(),
                    (&mut p_scs as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(stream, kname, g2, (128, 1, 1), &mut s2p)
                    .map_err(|()| hiprtc_err("hiprtc moe_stage2_rq_wmma_i8 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Fused `quantize(x) -> MoE Stage-1 RQ INT8 WMMA (FWHT_32+Q8_1) -> Stage-2 RQ INT8 WMMA`.
#[allow(clippy::too_many_arguments)]
pub fn try_moe_forward_rq_wmma_i8(
    dev: &Device,
    gate_b2: &GpuBuffer,
    gate_b1: &GpuBuffer,
    gate_sc: &GpuBuffer,
    up_b2: &GpuBuffer,
    up_b1: &GpuBuffer,
    up_sc: &GpuBuffer,
    down_b2: &GpuBuffer,
    down_b1: &GpuBuffer,
    down_sc: &GpuBuffer,
    x_rot: &GpuBuffer,
    tile_meta: &GpuBuffer,
    tile_count: &GpuBuffer,
    slot_out: &GpuBuffer,
    batch: usize,
    h: usize,
    d_ff: usize,
    k_used: usize,
    max_tiles: usize,
    gu_b2_v4_stride: usize,
    gu_b1_v4_stride: usize,
    gu_sc_stride: usize,
    dn_b2_v4_stride: usize,
    dn_b1_v4_stride: usize,
    dn_sc_stride: usize,
    alpha: f32,
    limit: f32,
    act_type: i32,
    has_b1: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !moe_wmma_i8_enabled()
        || batch < 16
        || !h.is_multiple_of(64)
        || !d_ff.is_multiple_of(64)
        || !x_rot.len.is_multiple_of(4)
        || max_tiles == 0
    {
        return false;
    }
    let (k1, k2) = if has_b1 {
        (
            "moe_stage1_rq_fmt1_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt1_wmma_tile16_k64_i8",
        )
    } else {
        (
            "moe_stage1_rq_fmt0_wmma_tile16_k64_i8",
            "moe_stage2_rq_fmt0_wmma_tile16_k64_i8",
        )
    };
    let Some(rt) = runtime() else { return false };
    if !rt.is_gfx11 || !rt.has_fn(k1) || !rt.has_fn(k2) {
        return false;
    }
    let n_slots = batch * k_used;
    let Some((x_blks, x_qs_bytes, x_raw)) = q8_1_scratch_layout(batch, h) else {
        return false;
    };
    let x_end = x_raw.next_multiple_of(16);
    let Some((_act_blks, act_qs_bytes, act_raw)) = q8_1_scratch_layout(n_slots, d_ff) else {
        return false;
    };
    let Some(scratch_bytes) = x_end.checked_add(act_raw) else {
        return false;
    };
    let inputs = [
        gate_b2.handle.clone(),
        gate_b1.handle.clone(),
        gate_sc.handle.clone(),
        up_b2.handle.clone(),
        up_b1.handle.clone(),
        up_sc.handle.clone(),
        down_b2.handle.clone(),
        down_b1.handle.clone(),
        down_sc.handle.clone(),
        x_rot.handle.clone(),
        tile_meta.handle.clone(),
        tile_count.handle.clone(),
    ];
    let g1 = (d_ff.div_ceil(64) as u32, max_tiles as u32, 1);
    let g2 = (h.div_ceil(64) as u32, max_tiles as u32, 1);
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            slot_out,
            scratch_bytes,
            move |stream,
                  [gb2, gb1, gsc, ub2, ub1, usc, db2, db1, dsc, xr, tm, tc],
                  so_ptr,
                  scratch| {
                let mut p_x = xr;
                let mut p_xq = scratch;
                let mut p_xs = scratch.cast::<u8>().add(x_qs_bytes).cast::<c_void>();
                let mut p_nb = x_blks as c_int;
                let mut qp: [*mut c_void; 4] = [
                    (&mut p_x as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_nb as *mut c_int).cast(),
                ];
                rt.launch_on_stream(
                    stream,
                    "quantize_f32_to_q8_1_w32",
                    ((x_blks as u32).div_ceil(8), 1, 1),
                    (256, 1, 1),
                    &mut qp,
                )
                .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd quantize_x failed"))?;

                let mut p_aq = scratch.cast::<u8>().add(x_end).cast::<c_void>();
                let mut p_as = scratch
                    .cast::<u8>()
                    .add(x_end + act_qs_bytes)
                    .cast::<c_void>();
                let mut p_gb2 = gb2;
                let mut p_gb1 = gb1;
                let mut p_gsc = gsc;
                let mut p_ub2 = ub2;
                let mut p_ub1 = ub1;
                let mut p_usc = usc;
                let mut p_tm = tm;
                let mut p_tc = tc;
                let mut p_af32: HipDevicePtr = std::ptr::null_mut();
                let mut p_dff = d_ff as c_int;
                let mut p_h = h as c_int;
                let mut p_ku = k_used as c_int;
                let mut p_gb2s = gu_b2_v4_stride as c_uint;
                let mut p_gb1s = gu_b1_v4_stride as c_uint;
                let mut p_gscs = gu_sc_stride as c_uint;
                let mut p_alpha = alpha;
                let mut p_limit = limit;
                let mut p_act = act_type as c_int;
                let mut p_fwht: c_int = 1;
                let mut p_mode: c_int = 1;
                let mut s1p: [*mut c_void; 24] = [
                    (&mut p_gb2 as *mut HipDevicePtr).cast(),
                    (&mut p_gb1 as *mut HipDevicePtr).cast(),
                    (&mut p_gsc as *mut HipDevicePtr).cast(),
                    (&mut p_ub2 as *mut HipDevicePtr).cast(),
                    (&mut p_ub1 as *mut HipDevicePtr).cast(),
                    (&mut p_usc as *mut HipDevicePtr).cast(),
                    (&mut p_xq as *mut HipDevicePtr).cast(),
                    (&mut p_xs as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_af32 as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_gb2s as *mut c_uint).cast(),
                    (&mut p_gb1s as *mut c_uint).cast(),
                    (&mut p_gscs as *mut c_uint).cast(),
                    (&mut p_alpha as *mut f32).cast(),
                    (&mut p_limit as *mut f32).cast(),
                    (&mut p_act as *mut c_int).cast(),
                    (&mut p_fwht as *mut c_int).cast(),
                    (&mut p_mode as *mut c_int).cast(),
                ];
                rt.launch_on_stream(stream, k1, g1, (128, 1, 1), &mut s1p)
                    .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd s1 failed"))?;

                let mut p_db2 = db2;
                let mut p_db1 = db1;
                let mut p_dsc = dsc;
                let mut p_so = so_ptr;
                let mut p_db2s = dn_b2_v4_stride as c_uint;
                let mut p_db1s = dn_b1_v4_stride as c_uint;
                let mut p_dscs = dn_sc_stride as c_uint;
                let mut s2p: [*mut c_void; 14] = [
                    (&mut p_db2 as *mut HipDevicePtr).cast(),
                    (&mut p_db1 as *mut HipDevicePtr).cast(),
                    (&mut p_dsc as *mut HipDevicePtr).cast(),
                    (&mut p_aq as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_tm as *mut HipDevicePtr).cast(),
                    (&mut p_tc as *mut HipDevicePtr).cast(),
                    (&mut p_so as *mut HipDevicePtr).cast(),
                    (&mut p_h as *mut c_int).cast(),
                    (&mut p_dff as *mut c_int).cast(),
                    (&mut p_ku as *mut c_int).cast(),
                    (&mut p_db2s as *mut c_uint).cast(),
                    (&mut p_db1s as *mut c_uint).cast(),
                    (&mut p_dscs as *mut c_uint).cast(),
                ];
                rt.launch_on_stream(stream, k2, g2, (128, 1, 1), &mut s2p)
                    .map_err(|()| hiprtc_err("hiprtc moe_rq_fwd s2 failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

// =========================================================================
// Wave 2D-1: HIPRTC Wave32 Chunked WY Gated DeltaNet
// =========================================================================

#[inline]
pub fn deltanet_wy_hiprtc_enabled() -> bool {
    std::env::var("DUBU_DN_PREFILL_WY")
        .map(|v| v == "1")
        .unwrap_or(false)
        && runtime().is_some_and(|rt| {
            rt.has_fn("deltanet_wy_prep_w32") && rt.has_fn("deltanet_wy_recurrence_w32")
        })
}

/// Wave32 HIPRTC Chunked WY-Transform (`C = 32, d_k = 128, d_v % 32 == 0`) Gated DeltaNet prefill.
#[allow(clippy::too_many_arguments)]
pub fn try_deltanet_prefill_chunked_wy(
    dev: &Device,
    q: &GpuBuffer,
    k: &GpuBuffer,
    v: &GpuBuffer,
    beta_in: &GpuBuffer,
    g_or_dt: &GpuBuffer,
    ssm_a: &GpuBuffer,
    wy_w: &GpuBuffer,
    wy_u: &GpuBuffer,
    wy_gcum: &GpuBuffer,
    wy_m: Option<&GpuBuffer>,
    ssm_state: &GpuBuffer,
    out: &GpuBuffer,
    batch: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    ba_offset: usize,
    ba_stride: usize,
    fused_gates: bool,
) -> bool {
    if !can_use_hiprtc(dev)
        || !deltanet_wy_hiprtc_enabled()
        || d_k != 128
        || !d_v.is_multiple_of(32)
        || batch < 32
        || !n_v_heads.is_multiple_of(n_k_heads)
    {
        return false;
    }
    let Some(rt) = runtime() else { return false };
    if !rt.has_fn("deltanet_wy_prep_w32") || !rt.has_fn("deltanet_wy_recurrence_w32") {
        return false;
    }
    let n_chunks = batch.div_ceil(32);
    let m_bytes = n_chunks * n_v_heads * 1024 * 2;
    let w_bytes = batch * n_v_heads * 128 * 2;
    if wy_w.byte_len() < w_bytes
        || wy_u.len < batch * n_v_heads * d_v
        || wy_gcum.len < batch * n_v_heads
    {
        return false;
    }
    let launch_pair = move |stream: HipStream,
                            q_p: HipDevicePtr,
                            k_p: HipDevicePtr,
                            v_p: HipDevicePtr,
                            b_p: HipDevicePtr,
                            g_p: HipDevicePtr,
                            a_p: HipDevicePtr,
                            w_p: HipDevicePtr,
                            u_p: HipDevicePtr,
                            gc_p: HipDevicePtr,
                            m_p: HipDevicePtr,
                            s_p: HipDevicePtr,
                            o_p: HipDevicePtr|
          -> Result<(), ServerError> {
        let mut p_q = q_p;
        let mut p_k = k_p;
        let mut p_v = v_p;
        let mut p_b = b_p;
        let mut p_g = g_p;
        let mut p_a = a_p;
        let mut p_w = w_p;
        let mut p_u = u_p;
        let mut p_gc = gc_p;
        let mut p_m = m_p;
        let mut p_batch = batch as c_int;
        let mut p_nkh = n_k_heads as c_int;
        let mut p_nvh = n_v_heads as c_int;
        let mut p_dv = d_v as c_int;
        let mut p_qs = q_scale;
        let mut p_bao = ba_offset as c_int;
        let mut p_bas = ba_stride as c_int;
        let mut p_fg: c_int = if fused_gates { 1 } else { 0 };
        let mut prep_params: [*mut c_void; 18] = [
            (&mut p_q as *mut HipDevicePtr).cast(),
            (&mut p_k as *mut HipDevicePtr).cast(),
            (&mut p_v as *mut HipDevicePtr).cast(),
            (&mut p_b as *mut HipDevicePtr).cast(),
            (&mut p_g as *mut HipDevicePtr).cast(),
            (&mut p_a as *mut HipDevicePtr).cast(),
            (&mut p_w as *mut HipDevicePtr).cast(),
            (&mut p_u as *mut HipDevicePtr).cast(),
            (&mut p_gc as *mut HipDevicePtr).cast(),
            (&mut p_m as *mut HipDevicePtr).cast(),
            (&mut p_batch as *mut c_int).cast(),
            (&mut p_nkh as *mut c_int).cast(),
            (&mut p_nvh as *mut c_int).cast(),
            (&mut p_dv as *mut c_int).cast(),
            (&mut p_qs as *mut f32).cast(),
            (&mut p_bao as *mut c_int).cast(),
            (&mut p_bas as *mut c_int).cast(),
            (&mut p_fg as *mut c_int).cast(),
        ];

        let mut p_s = s_p;
        let mut p_o = o_p;
        let mut rec_params: [*mut c_void; 13] = [
            (&mut p_q as *mut HipDevicePtr).cast(),
            (&mut p_k as *mut HipDevicePtr).cast(),
            (&mut p_w as *mut HipDevicePtr).cast(),
            (&mut p_u as *mut HipDevicePtr).cast(),
            (&mut p_gc as *mut HipDevicePtr).cast(),
            (&mut p_m as *mut HipDevicePtr).cast(),
            (&mut p_s as *mut HipDevicePtr).cast(),
            (&mut p_o as *mut HipDevicePtr).cast(),
            (&mut p_batch as *mut c_int).cast(),
            (&mut p_nkh as *mut c_int).cast(),
            (&mut p_nvh as *mut c_int).cast(),
            (&mut p_dv as *mut c_int).cast(),
            (&mut p_qs as *mut f32).cast(),
        ];
        unsafe {
            rt.launch_on_stream(
                stream,
                "deltanet_wy_prep_w32",
                (n_chunks as u32, n_v_heads as u32, 1),
                (128, 1, 1),
                &mut prep_params,
            )
            .and_then(|()| {
                rt.launch_on_stream(
                    stream,
                    "deltanet_wy_recurrence_w32",
                    (n_v_heads as u32, (d_v / 32) as u32, 1),
                    (128, 1, 1),
                    &mut rec_params,
                )
            })
        }
        .map_err(|()| hiprtc_err("hiprtc deltanet_wy failed"))
    };

    let inputs = [
        q.handle.clone(),
        k.handle.clone(),
        v.handle.clone(),
        beta_in.handle.clone(),
        g_or_dt.handle.clone(),
        ssm_a.handle.clone(),
    ];
    let ok = if let Some(m_buf) = wy_m.filter(|m| m.byte_len() >= m_bytes) {
        let outputs = [
            wy_w.handle.clone(),
            wy_u.handle.clone(),
            wy_gcum.handle.clone(),
            m_buf.handle.clone(),
            ssm_state.handle.clone(),
            out.handle.clone(),
        ];
        unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                launch_pair(
                    stream, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], outs[0], outs[1],
                    outs[2], outs[3], outs[4], outs[5],
                )
            })
        }
    } else {
        let m_tmp = dev.client.empty(m_bytes);
        let outputs = [
            wy_w.handle.clone(),
            wy_u.handle.clone(),
            wy_gcum.handle.clone(),
            m_tmp,
            ssm_state.handle.clone(),
            out.handle.clone(),
        ];
        unsafe {
            enqueue_noscratch(dev, &inputs, &outputs, false, move |stream, ins, outs| {
                launch_pair(
                    stream, ins[0], ins[1], ins[2], ins[3], ins[4], ins[5], outs[0], outs[1],
                    outs[2], outs[3], outs[4], outs[5],
                )
            })
        }
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Zero-LDS Wave32 WMMA causal paged FlashAttention-2 prefill (`head_dim ∈ {64, 128, 256, 512}`).
#[allow(clippy::too_many_arguments)]
pub fn try_causal_flash_attention_prefill(
    dev: &Device,
    q: &GpuBuffer,
    block_table: &GpuBuffer,
    k_cache: &GpuBuffer,
    v_cache: &GpuBuffer,
    sinks: &GpuBuffer,
    out: &GpuBuffer,
    pos_start: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    row_stride_u32: usize,
    window_size: usize,
    scale: f32,
    has_sinks: bool,
    kv_q8: bool,
) -> bool {
    if !can_use_hiprtc(dev) || batch < 16 || !n_heads.is_multiple_of(n_kv_heads) {
        return false;
    }
    let (pack_q_name, pack_kv_name, attn_name, paged_attn_name, grid_z, paged_block_x) =
        match head_dim {
            64 => (
                "pack_qk_wmma_f16_d64",
                "pack_paged_kv_wmma_f16_d64",
                "causal_flash_attn_wmma_d64",
                "causal_flash_attn_paged_wmma_d64",
                1u32,
                128u32,
            ),
            128 => (
                "pack_qk_wmma_f16_d128",
                "pack_paged_kv_wmma_f16_d128",
                "causal_flash_attn_wmma_d128",
                "causal_flash_attn_paged_wmma_d128",
                1u32,
                128u32,
            ),
            256 => (
                "pack_q_wmma_f16_d256",
                "pack_paged_kv_wmma_f16_d256",
                "causal_flash_attn_wmma_d256",
                "causal_flash_attn_paged_wmma_d256",
                1u32,
                128u32,
            ),
            512 => (
                "pack_q_wmma_f16_d512",
                "pack_paged_kv_wmma_f16_d512",
                "causal_flash_attn_wmma_d512",
                "causal_flash_attn_paged_wmma_d512",
                2u32,
                256u32,
            ),
            _ => return false,
        };
    let t_min = if window_size > 0 && (pos_start + 1) > window_size {
        (pos_start + 1) - window_size
    } else {
        0
    };
    let max_kv = pos_start + batch;
    if max_kv <= t_min {
        return false;
    }
    let nq_pad = batch.next_multiple_of(16);
    let nk_pad = (max_kv - t_min).next_multiple_of(16);
    let Some(q_bytes) = n_heads
        .checked_mul(nq_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
    else {
        return false;
    };
    let kv_bytes_opt = n_kv_heads
        .checked_mul(nk_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2));
    let total_bytes_opt = kv_bytes_opt.and_then(|kv_bytes| {
        q_bytes
            .checked_add(kv_bytes)
            .and_then(|v| v.checked_add(kv_bytes))
    });
    let Some(rt) = runtime() else { return false };
    let use_paged_lds = (std::env::var_os("DUBU_DEV_PAGED_LDS_FA").is_some()
        || total_bytes_opt.is_none_or(|b| b > 256 * 1024 * 1024))
        && std::env::var_os("DUBU_DEV_NO_PAGED_LDS_FA").is_none()
        && rt.has_fn(paged_attn_name)
        && (kv_q8 || row_stride_u32.is_multiple_of(4));
    if use_paged_lds && q_bytes > 0 && q_bytes <= 256 * 1024 * 1024 {
        let inputs = [
            q.handle.clone(),
            block_table.handle.clone(),
            k_cache.handle.clone(),
            v_cache.handle.clone(),
            sinks.handle.clone(),
        ];
        let ok = unsafe {
            enqueue(
                dev,
                &inputs,
                out,
                q_bytes,
                move |stream, [q_ptr, bt_ptr, k_ptr, v_ptr, s_ptr], o_ptr, qp_ptr| {
                    let mut p_sq = q_ptr;
                    let mut p_dq = qp_ptr;
                    let mut p_mq = batch as c_int;
                    let mut p_nqp = nq_pad as c_int;
                    let mut p_nh = n_heads as c_int;
                    let mut pq_params: [*mut c_void; 5] = [
                        (&mut p_sq as *mut HipDevicePtr).cast(),
                        (&mut p_dq as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                    ];

                    let mut p_aqp = qp_ptr;
                    let mut p_bt = bt_ptr;
                    let mut p_kc = k_ptr;
                    let mut p_vc = v_ptr;
                    let mut p_as = s_ptr;
                    let mut p_ao = o_ptr;
                    let mut p_tmin = t_min as c_int;
                    let mut p_mkv = max_kv as c_int;
                    let mut p_nkv = n_kv_heads as c_int;
                    let mut p_bs = block_size as c_int;
                    let mut p_rs = row_stride_u32 as c_int;
                    let mut p_ps = pos_start as c_int;
                    let mut p_win = window_size as c_int;
                    let mut p_hs = has_sinks as c_int;
                    let mut p_q8 = kv_q8 as c_int;
                    let mut p_sc = scale;
                    let mut a_params: [*mut c_void; 19] = [
                        (&mut p_aqp as *mut HipDevicePtr).cast(),
                        (&mut p_bt as *mut HipDevicePtr).cast(),
                        (&mut p_kc as *mut HipDevicePtr).cast(),
                        (&mut p_vc as *mut HipDevicePtr).cast(),
                        (&mut p_as as *mut HipDevicePtr).cast(),
                        (&mut p_ao as *mut HipDevicePtr).cast(),
                        (&mut p_mq as *mut c_int).cast(),
                        (&mut p_tmin as *mut c_int).cast(),
                        (&mut p_mkv as *mut c_int).cast(),
                        (&mut p_nqp as *mut c_int).cast(),
                        (&mut p_nh as *mut c_int).cast(),
                        (&mut p_nkv as *mut c_int).cast(),
                        (&mut p_bs as *mut c_int).cast(),
                        (&mut p_rs as *mut c_int).cast(),
                        (&mut p_ps as *mut c_int).cast(),
                        (&mut p_win as *mut c_int).cast(),
                        (&mut p_hs as *mut c_int).cast(),
                        (&mut p_q8 as *mut c_int).cast(),
                        (&mut p_sc as *mut f32).cast(),
                    ];

                    rt.launch_on_stream(
                        stream,
                        pack_q_name,
                        ((nq_pad / 16) as u32, n_heads as u32, 1),
                        (256, 1, 1),
                        &mut pq_params,
                    )
                    .and_then(|()| {
                        rt.launch_on_stream(
                            stream,
                            paged_attn_name,
                            (nq_pad.div_ceil(64) as u32, n_heads as u32, 1),
                            (paged_block_x, 1, 1),
                            &mut a_params,
                        )
                    })
                    .map_err(|()| hiprtc_err("hiprtc paged LDS causal flash attention failed"))
                },
            )
        };
        if ok {
            dev.record_launch();
            dev.record_launch();
            return true;
        }
    }
    let Some(kv_bytes) = n_kv_heads
        .checked_mul(nk_pad)
        .and_then(|v| v.checked_mul(head_dim))
        .and_then(|v| v.checked_mul(2))
    else {
        return false;
    };
    let Some(total_bytes) = q_bytes
        .checked_add(kv_bytes)
        .and_then(|v| v.checked_add(kv_bytes))
    else {
        return false;
    };
    if total_bytes == 0 || total_bytes > 256 * 1024 * 1024 {
        return false;
    }
    let inputs = [
        q.handle.clone(),
        block_table.handle.clone(),
        k_cache.handle.clone(),
        v_cache.handle.clone(),
        sinks.handle.clone(),
    ];
    let ok = unsafe {
        enqueue(
            dev,
            &inputs,
            out,
            total_bytes,
            move |stream, [q_ptr, bt_ptr, k_ptr, v_ptr, s_ptr], o_ptr, base_ptr| {
                let qp_ptr = base_ptr;
                let kp_ptr = base_ptr.cast::<u8>().add(q_bytes).cast::<c_void>();
                let vp_ptr = base_ptr
                    .cast::<u8>()
                    .add(q_bytes + kv_bytes)
                    .cast::<c_void>();

                let mut p_sq = q_ptr;
                let mut p_dq = qp_ptr;
                let mut p_mq = batch as c_int;
                let mut p_nqp = nq_pad as c_int;
                let mut p_nh = n_heads as c_int;
                let mut pq_params: [*mut c_void; 5] = [
                    (&mut p_sq as *mut HipDevicePtr).cast(),
                    (&mut p_dq as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                ];

                let mut p_bt = bt_ptr;
                let mut p_kc = k_ptr;
                let mut p_vc = v_ptr;
                let mut p_kp = kp_ptr;
                let mut p_vp = vp_ptr;
                let mut p_tmin = t_min as c_int;
                let mut p_mkv = max_kv as c_int;
                let mut p_nkp = nk_pad as c_int;
                let mut p_nkv = n_kv_heads as c_int;
                let mut p_bs = block_size as c_int;
                let mut p_rs = row_stride_u32 as c_int;
                let mut p_q8 = kv_q8 as c_int;
                let mut pkv_params: [*mut c_void; 12] = [
                    (&mut p_bt as *mut HipDevicePtr).cast(),
                    (&mut p_kc as *mut HipDevicePtr).cast(),
                    (&mut p_vc as *mut HipDevicePtr).cast(),
                    (&mut p_kp as *mut HipDevicePtr).cast(),
                    (&mut p_vp as *mut HipDevicePtr).cast(),
                    (&mut p_tmin as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_bs as *mut c_int).cast(),
                    (&mut p_rs as *mut c_int).cast(),
                    (&mut p_q8 as *mut c_int).cast(),
                ];

                let mut p_aqp = qp_ptr;
                let mut p_akp = kp_ptr;
                let mut p_avp = vp_ptr;
                let mut p_as = s_ptr;
                let mut p_ao = o_ptr;
                let mut p_ps = pos_start as c_int;
                let mut p_win = window_size as c_int;
                let mut p_hs = has_sinks as c_int;
                let mut p_sc = scale;
                let mut a_params: [*mut c_void; 16] = [
                    (&mut p_aqp as *mut HipDevicePtr).cast(),
                    (&mut p_akp as *mut HipDevicePtr).cast(),
                    (&mut p_avp as *mut HipDevicePtr).cast(),
                    (&mut p_as as *mut HipDevicePtr).cast(),
                    (&mut p_ao as *mut HipDevicePtr).cast(),
                    (&mut p_mq as *mut c_int).cast(),
                    (&mut p_tmin as *mut c_int).cast(),
                    (&mut p_mkv as *mut c_int).cast(),
                    (&mut p_nqp as *mut c_int).cast(),
                    (&mut p_nkp as *mut c_int).cast(),
                    (&mut p_nh as *mut c_int).cast(),
                    (&mut p_nkv as *mut c_int).cast(),
                    (&mut p_ps as *mut c_int).cast(),
                    (&mut p_win as *mut c_int).cast(),
                    (&mut p_hs as *mut c_int).cast(),
                    (&mut p_sc as *mut f32).cast(),
                ];

                rt.launch_on_stream(
                    stream,
                    pack_q_name,
                    ((nq_pad / 16) as u32, n_heads as u32, 1),
                    (256, 1, 1),
                    &mut pq_params,
                )
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        pack_kv_name,
                        ((nk_pad / 16) as u32, n_kv_heads as u32, 1),
                        (256, 1, 1),
                        &mut pkv_params,
                    )
                })
                .and_then(|()| {
                    rt.launch_on_stream(
                        stream,
                        attn_name,
                        (nq_pad.div_ceil(64) as u32, n_heads as u32, grid_z),
                        (128, 1, 1),
                        &mut a_params,
                    )
                })
                .map_err(|()| hiprtc_err("hiprtc causal flash attention failed"))
            },
        )
    };
    if ok {
        dev.record_launch();
        dev.record_launch();
        dev.record_launch();
    }
    ok
}

/// Zero-allocation synchronous device-to-host memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_read_bytes_into_slice(dev: &Device, buf: &GpuBuffer, dst: &mut [u8]) -> bool {
    if !can_use_hiprtc(dev) || dst.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    if !sync_cubecl(dev) {
        return false;
    }
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if dst.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            dst.as_mut_ptr().cast::<c_void>(),
            ptr,
            dst.len(),
            HIP_MEMCPY_DEVICE_TO_HOST,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` without re-syncing CubeCL.
/// Caller must ensure no pending GPU kernels read or write `buf`.
pub fn try_write_bytes_from_slice_nosync(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    let Some(api) = ffi::get_api() else {
        return false;
    };
    let Some((_res, ptr, size)) = get_ptr(dev, buf.handle.clone()) else {
        return false;
    };
    if src.len() as u64 > size {
        return false;
    }
    let rc = unsafe {
        (api.hip_memcpy)(
            ptr,
            src.as_ptr().cast::<c_void>(),
            src.len(),
            HIP_MEMCPY_HOST_TO_DEVICE,
        )
    };
    rc == HIP_SUCCESS
}

/// Zero-allocation synchronous host-to-device memcpy via `libamdhip64` (bypasses CubeCL `Vec` alloc).
pub fn try_write_bytes_from_slice(dev: &Device, buf: &GpuBuffer, src: &[u8]) -> bool {
    if !can_use_hiprtc(dev) || src.is_empty() {
        return false;
    }
    if !sync_cubecl(dev) {
        return false;
    }
    try_write_bytes_from_slice_nosync(dev, buf, src)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::backend::BackendPreference;

    #[test]
    fn hiprtc_submission_failure_allows_full_output_rewrite() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        let x = dev.create_f32(&[1.0; 512]);
        let weight = dev.create_f32(&[2.0; 512]);
        let out = dev.empty_f32(512);
        // Reject the submission before launching a kernel, then exercise the
        // same full-output fallback used when HIPRTC declines a dispatch.
        let ok = unsafe {
            enqueue(
                &dev,
                std::array::from_ref(&x.handle),
                &out,
                1024,
                |_, _, _, _| Err(hiprtc_err("injected HIPRTC launch failure")),
            )
        };
        assert!(!ok);
        assert!(dev.client.check([&out.handle]).is_err());
        crate::kernels::norm::rms_norm(&dev, &x, &weight, &out, 1, 512, 1e-5);
        assert!(
            dev.read_f32(&out)
                .unwrap()
                .iter()
                .all(|v| (v - 2.0).abs() < 1e-4)
        );
    }

    #[test]
    fn hiprtc_packed_gemm_orders_cubecl_work() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        if !can_use_hiprtc(&dev) {
            return;
        }
        // Submit both conversions before reading either output. Each stream
        // owns its inputs and consumes a different scratch representation.
        let pending =
            [(false, 0x3c003c00, 1.0), (true, 0x3f803f80, 3.0)].map(|(bf16, one, value)| {
                let stream = cubecl::stream::StreamId::allocate();
                let out = stream.executes(|| {
                    let x = dev.create_f32(&[value; 128 * 64]);
                    let w = dev.create_u32(&[one; 128 * 64 / 2]);
                    let out = dev.empty_f32(128 * 128);
                    crate::kernels::activation::scale_inplace(&dev, &x, x.len, 2.0);
                    let gemm = if bf16 {
                        try_gemm_bf16_packed
                    } else {
                        try_gemm_f16_packed
                    };
                    assert!(gemm(&dev, &w, &x, &out, 128, 128, 64));
                    crate::kernels::activation::scale_inplace(&dev, &out, out.len, 0.5);
                    out
                });
                (stream, out, value * 64.0)
            });
        for (stream, out, expected) in pending {
            let values = stream.executes(|| dev.read_f32(&out).unwrap());
            assert!(values.iter().all(|&v| v == expected));
        }
    }

    fn test_ue5m3(b: u8) -> f32 {
        if b == 0 {
            0.0
        } else {
            f32::from_bits((((b as u32 >> 3) + 110) << 23) | ((b as u32 & 7) << 20))
        }
    }

    fn test_lcg(state: &mut u64) -> u32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*state >> 32) as u32
    }

    fn test_fwht32(v: &mut [f32; 32]) {
        let mut h = 1;
        while h < 32 {
            let mut i = 0;
            while i < 32 {
                for j in 0..h {
                    let a = v[i + j];
                    let b = v[i + j + h];
                    v[i + j] = a + b;
                    v[i + j + h] = a - b;
                }
                i += h * 2;
            }
            h *= 2;
        }
        let s = 1.0f32 / (32.0f32).sqrt();
        for x in v.iter_mut() {
            *x *= s;
        }
    }

    fn test_quant_q8_1_blk32(v: &[f32; 32]) -> ([u32; 8], f32, i32) {
        let amax = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let d = amax / 127.0;
        let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        let mut qs = [0u32; 8];
        let mut qsum = 0i32;
        for (i, &x) in v.iter().enumerate() {
            let q = (x * inv_d).round_ties_even().clamp(-127.0, 127.0) as i32;
            qsum += q;
            qs[i / 4] |= ((q as u8) as u32) << ((i % 4) * 8);
        }
        (qs, d, qsum)
    }

    fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
        let mut max_err = 0.0f32;
        let mut max_idx = 0usize;
        for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(g.is_finite(), "{label}[{i}] is non-finite ({g})");
            let err = (g - e).abs();
            if err > max_err {
                max_err = err;
                max_idx = i;
            }
        }
        assert!(
            max_err <= tol,
            "{label}: max_err={max_err} > {tol} at idx={max_idx} (got={}, exp={})",
            got[max_idx],
            exp[max_idx]
        );
    }

    fn rq_dequant_elem(
        fmt_id: u32,
        pa: &[u32],
        pb: &[u32],
        sa: &[u32],
        sb: &[u32],
        row: usize,
        col: usize,
        bpr: usize,
    ) -> f32 {
        let rq = row / 4;
        let r = row & 3;
        let blk = col / 32;
        let k = col & 31;
        let base = rq * bpr + blk;
        let sc_bpr = if fmt_id == 6 { bpr / 2 } else { bpr };
        let sc_idx = if fmt_id == 6 { blk / 2 } else { blk };
        let s = test_ue5m3((sa[rq * sc_bpr + sc_idx] >> (r * 8)) as u8);
        match fmt_id {
            0 | 6 => {
                let w = pa[(base * 2 + k / 16) * 4 + r];
                let q = (w >> ((k % 16) * 2)) & 3;
                (q as f32 - 1.5) * s
            }
            1 => {
                let w2 = pa[(base * 2 + k / 16) * 4 + r];
                let m1 = pb[base * 4 + r];
                let q = (((w2 >> ((k % 16) * 2)) & 3) << 1) | ((m1 >> k) & 1);
                (q as f32 - 3.5) * s
            }
            2 => {
                let sr = test_ue5m3((sb[base] >> (r * 8)) as u8);
                let wb = pa[(base * 2 + k / 16) * 4 + r];
                let wr = pb[(base * 2 + k / 16) * 4 + r];
                let qb = (wb >> ((k % 16) * 2)) & 3;
                let qr = (wr >> ((k % 16) * 2)) & 3;
                (qb as f32 - 1.5) * s + (qr as f32 - 1.5) * sr
            }
            3 => {
                let w4 = pa[(base * 4 + k / 8) * 4 + r];
                let m1 = pb[base * 4 + r];
                let q = (((w4 >> ((k % 8) * 4)) & 15) << 1) | ((m1 >> k) & 1);
                (q as f32 - 15.5) * s
            }
            4 => {
                let w4 = pa[(base * 4 + k / 8) * 4 + r];
                let b2 = pb[(base * 2 + k / 16) * 4 + r];
                let q = (((w4 >> ((k % 8) * 4)) & 15) << 2) | ((b2 >> ((k % 16) * 2)) & 3);
                (q as f32 - 31.5) * s
            }
            5 => {
                let w = pa[(base * 8 + k / 4) * 4 + r];
                let q = ((w >> ((k % 4) * 8)) as i8) as f32;
                q * s
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn hiprtc_sdot4_gemv_and_moe_parity() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        if !can_use_hiprtc(&dev) {
            return;
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        let rows = 130usize;
        let r_pad = rows.div_ceil(4) * 4;
        let rq_cnt = r_pad / 4;
        let cols = 256usize;
        let bpr = cols / 32;

        // Deterministic Q8_1 activations
        let mut x_qs = vec![0u32; bpr * 8];
        let mut x_scales = vec![0.0f32; bpr];
        let mut x_sums = vec![0i32; bpr];
        let mut x_i8 = vec![0i32; cols];
        for b in 0..bpr {
            let mut s = 0i32;
            for k in 0..32 {
                let q = ((test_lcg(&mut rng) % 127) as i32) - 63;
                x_i8[b * 32 + k] = q;
                s += q;
                x_qs[b * 8 + k / 4] |= ((q as u8) as u32) << ((k % 4) * 8);
            }
            x_sums[b] = s;
            x_scales[b] = 0.01 + ((test_lcg(&mut rng) % 100) as f32) * 0.0005;
        }
        let g_xqs = dev.create_u32(&x_qs);
        let g_xsc = dev.create_f32(&x_scales);
        let g_xsum = dev.create_u32(bytemuck::cast_slice(&x_sums));
        let g_out = dev.empty_f32(rows);

        // Random Row-Quad planes + scales
        let n_sc = rq_cnt * bpr;
        let scales: Vec<u32> = (0..n_sc)
            .map(|_| {
                let b0 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b1 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b2 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                let b3 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                u32::from_le_bytes([b0, b1, b2, b3])
            })
            .collect();
        let pa8: Vec<u32> = (0..rq_cnt * bpr * 8 * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let pb2: Vec<u32> = (0..rq_cnt * bpr * 2 * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let g_sc = dev.create_u32(&scales);
        let g_pa8 = dev.create_u32(&pa8);
        let g_pb2 = dev.create_u32(&pb2);

        // 1. U2I8 (group64=false/true) & U3Sliced (prefix_2bit=false/true)
        for (has_b1, group64, prefix_2bit, label) in [
            (false, false, false, "u2_i8"),
            (false, true, false, "u2_i8_64"),
            (true, false, false, "u3_sliced"),
            (true, false, true, "u3_sliced_p2"),
        ] {
            assert!(try_gemv_u3_u2_sdot4(
                &dev,
                &g_pa8,
                &g_pb2,
                &g_sc,
                &g_xqs,
                &g_xsc,
                &g_xsum,
                &g_out,
                rows,
                cols,
                has_b1,
                group64,
                prefix_2bit
            ));
            let got = dev.read_f32(&g_out).unwrap();
            let mut exp = vec![0.0f32; rows];
            for r in 0..rows {
                let rq = r / 4;
                let ri = r & 3;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let base = rq * bpr + b;
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let w2 = pa8[(base * 2 + k / 16) * 4 + ri];
                        let q2 = (w2 >> ((k % 16) * 2)) & 3;
                        let q = if has_b1 && !prefix_2bit {
                            let m = pb2[base * 4 + ri];
                            ((q2 << 1) | ((m >> k) & 1)) as i32
                        } else {
                            q2 as i32
                        };
                        dot += q * x_i8[b * 32 + k];
                    }
                    let sc_bpr = if group64 { bpr / 2 } else { bpr };
                    let sc_idx = if group64 { b / 2 } else { b };
                    let s = test_ue5m3((scales[rq * sc_bpr + sc_idx] >> (ri * 8)) as u8);
                    let xd = x_scales[b];
                    let bias = if prefix_2bit {
                        3.0
                    } else if has_b1 {
                        3.5
                    } else {
                        1.5
                    };
                    let mul = if prefix_2bit { 2.0 } else { 1.0 };
                    acc += s * xd * (mul * dot as f32 - bias * x_sums[b] as f32);
                }
                exp[r] = acc;
            }
            assert_close(label, &got, &exp, 1e-3);
        }

        // 2. UProg24
        let hi_w: Vec<u32> = (0..r_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
        let lo_w: Vec<u32> = (0..r_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
        let g_hi = dev.create_u32(&hi_w);
        let g_lo = dev.create_u32(&lo_w);
        assert!(try_gemv_uprog24_sdot4(
            &dev, &g_hi, &g_lo, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, 0, 0
        ));
        let got_u24 = dev.read_f32(&g_out).unwrap();
        let mut exp_u24 = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let mut dot = 0i32;
                for k in 0..32 {
                    let h = hi_w[(r * bpr + b) * 2 + k / 16];
                    let l = lo_w[(r * bpr + b) * 2 + k / 16];
                    let q = (((h >> ((k % 16) * 2)) & 3) << 2) | ((l >> ((k % 16) * 2)) & 3);
                    dot += (q as i32) * x_i8[b * 32 + k];
                }
                let s = test_ue5m3((scales[rq * bpr + b] >> (ri * 8)) as u8);
                acc += s * x_scales[b] * (dot as f32 - 7.5 * x_sums[b] as f32);
            }
            exp_u24[r] = acc;
        }
        assert_close("uprog24", &got_u24, &exp_u24, 1e-3);

        // 3. UProg45 (prefix_4bit = false/true)
        for p4 in [false, true] {
            assert!(try_gemv_uprog45_sdot4(
                &dev, &g_pa8, &g_pb2, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, p4
            ));
            let got = dev.read_f32(&g_out).unwrap();
            let mut exp = vec![0.0f32; rows];
            for r in 0..rows {
                let rq = r / 4;
                let ri = r & 3;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let base = rq * bpr + b;
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let w4 = pa8[(base * 4 + k / 8) * 4 + ri];
                        let b4 = (w4 >> ((k % 8) * 4)) & 15;
                        let q = if p4 {
                            b4 as i32
                        } else {
                            let m = pb2[base * 4 + ri];
                            ((b4 << 1) | ((m >> k) & 1)) as i32
                        };
                        dot += q * x_i8[b * 32 + k];
                    }
                    let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
                    let xd = x_scales[b];
                    acc += if p4 {
                        s * xd * (2.0 * dot as f32 - 15.0 * x_sums[b] as f32)
                    } else {
                        s * xd * (dot as f32 - 15.5 * x_sums[b] as f32)
                    };
                }
                exp[r] = acc;
            }
            assert_close(if p4 { "uprog45_p4" } else { "uprog45" }, &got, &exp, 1e-3);
        }

        // 4. UProg46 (prefix_bits = 4, 5, 6)
        for pb in [4u8, 5u8, 6u8] {
            assert!(try_gemv_uprog46_sdot4(
                &dev, &g_pa8, &g_pb2, &g_sc, &g_xqs, &g_xsc, &g_xsum, &g_out, rows, cols, pb
            ));
            let got = dev.read_f32(&g_out).unwrap();
            let mut exp = vec![0.0f32; rows];
            for r in 0..rows {
                let rq = r / 4;
                let ri = r & 3;
                let mut acc = 0.0f32;
                for b in 0..bpr {
                    let base = rq * bpr + b;
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let w4 = pa8[(base * 4 + k / 8) * 4 + ri];
                        let b4 = (w4 >> ((k % 8) * 4)) & 15;
                        let b2w = pb2[(base * 2 + k / 16) * 4 + ri];
                        let b2 = (b2w >> ((k % 16) * 2)) & 3;
                        let q = match pb {
                            4 => b4 as i32,
                            5 => ((b4 << 1) | ((b2 >> 1) & 1)) as i32,
                            _ => ((b4 << 2) | b2) as i32,
                        };
                        dot += q * x_i8[b * 32 + k];
                    }
                    let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
                    let xd = x_scales[b];
                    acc += match pb {
                        4 => s * xd * (4.0 * dot as f32 - 30.0 * x_sums[b] as f32),
                        5 => s * xd * (2.0 * dot as f32 - 31.0 * x_sums[b] as f32),
                        _ => s * xd * (dot as f32 - 31.5 * x_sums[b] as f32),
                    };
                }
                exp[r] = acc;
            }
            assert_close(&format!("uprog46_p{pb}"), &got, &exp, 1e-3);
        }

        // 5. U8_H
        assert!(try_gemv_u8_h_sdot4(
            &dev, &g_pa8, &g_sc, &g_xqs, &g_xsc, &g_out, rows, cols
        ));
        let got_u8 = dev.read_f32(&g_out).unwrap();
        let mut exp_u8 = vec![0.0f32; rows];
        for r in 0..rows {
            let rq = r / 4;
            let ri = r & 3;
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let base = rq * bpr + b;
                let mut dot = 0i32;
                for k in 0..32 {
                    let w = pa8[(base * 8 + k / 4) * 4 + ri];
                    let q = ((w >> ((k % 4) * 8)) as i8) as i32;
                    dot += q * x_i8[b * 32 + k];
                }
                let s = test_ue5m3((scales[base] >> (ri * 8)) as u8);
                acc += s * x_scales[b] * (dot as f32);
            }
            exp_u8[r] = acc;
        }
        assert_close("u8_h", &got_u8, &exp_u8, 1e-3);

        // 5b. Multi-wave U3Sliced (rows <= 64, bpr >= 64 -> gemv_u3_u2_sdot4_mw_w32)
        {
            let mw_rows = 24usize;
            let mw_cols = 2048usize;
            let mw_bpr = mw_cols / 32;
            let mw_rqc = mw_rows / 4;
            let mut mw_xi = vec![0i32; mw_cols];
            let mut mw_xqs = vec![0u32; mw_bpr * 8];
            let mut mw_xsc = vec![0.0f32; mw_bpr];
            let mut mw_xsum = vec![0i32; mw_bpr];
            for b in 0..mw_bpr {
                let mut s = 0i32;
                for k in 0..32 {
                    let v = ((test_lcg(&mut rng) % 255) as i32) - 127;
                    mw_xi[b * 32 + k] = v;
                    s += v;
                }
                for w in 0..8 {
                    let mut pk = 0u32;
                    for i in 0..4 {
                        pk |= ((mw_xi[b * 32 + w * 4 + i] as i8) as u8 as u32) << (i * 8);
                    }
                    mw_xqs[b * 8 + w] = pk;
                }
                mw_xsum[b] = s;
                mw_xsc[b] = 0.01 + ((test_lcg(&mut rng) % 100) as f32) * 0.0005;
            }
            let mw_sc: Vec<u32> = (0..mw_rqc * mw_bpr)
                .map(|_| {
                    let b0 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                    let b1 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                    let b2 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                    let b3 = 0x60 + (test_lcg(&mut rng) % 24) as u8;
                    u32::from_le_bytes([b0, b1, b2, b3])
                })
                .collect();
            let mw_b2: Vec<u32> = (0..mw_rqc * mw_bpr * 8)
                .map(|_| test_lcg(&mut rng))
                .collect();
            let mw_b1: Vec<u32> = (0..mw_rqc * mw_bpr * 4)
                .map(|_| test_lcg(&mut rng))
                .collect();
            let g_mw_b2 = dev.create_u32(&mw_b2);
            let g_mw_b1 = dev.create_u32(&mw_b1);
            let g_mw_sc = dev.create_u32(&mw_sc);
            let g_mw_xqs = dev.create_u32(&mw_xqs);
            let g_mw_xsc = dev.create_f32(&mw_xsc);
            let g_mw_xsum = dev.create_u32(bytemuck::cast_slice(&mw_xsum));
            let g_mw_out = dev.empty_f32(mw_rows);
            assert!(try_gemv_u3_u2_sdot4(
                &dev, &g_mw_b2, &g_mw_b1, &g_mw_sc, &g_mw_xqs, &g_mw_xsc, &g_mw_xsum, &g_mw_out,
                mw_rows, mw_cols, true, false, false
            ));
            let got_mw = dev.read_f32(&g_mw_out).unwrap();
            let mut exp_mw = vec![0.0f32; mw_rows];
            for r in 0..mw_rows {
                let rq = r / 4;
                let ri = r & 3;
                let mut acc = 0.0f32;
                for b in 0..mw_bpr {
                    let base = rq * mw_bpr + b;
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let w2 = mw_b2[(base * 2 + k / 16) * 4 + ri];
                        let q2 = (w2 >> ((k % 16) * 2)) & 3;
                        let m = mw_b1[base * 4 + ri];
                        let q = ((q2 << 1) | ((m >> k) & 1)) as i32;
                        dot += q * mw_xi[b * 32 + k];
                    }
                    let s = test_ue5m3((mw_sc[base] >> (ri * 8)) as u8);
                    acc += s * mw_xsc[b] * (dot as f32 - 3.5 * mw_xsum[b] as f32);
                }
                exp_mw[r] = acc;
            }
            assert_close("u3_sliced_mw", &got_mw, &exp_mw, 1e-3);
        }

        // 6. MoE Stage-1 + Stage-2 parity (U3Sliced & U2I8 & UProg24)
        let h = 128usize;
        let d_ff = 64usize;
        let k_used = 2usize;
        let n_exp = 4usize;
        let hbpr = h / 32;
        let dbpr = d_ff / 32;
        let top_idx = vec![1u32, 3u32];
        let top_w = vec![0.6f32, 0.4f32];
        let g_tidx = dev.create_u32(&top_idx);
        let g_tw = dev.create_f32(&top_w);
        let gu_sc_stride = (d_ff / 4) * hbpr;
        let dn_sc_stride = (h / 4) * dbpr;

        let mk_sc = |n: usize, r: &mut u64| -> Vec<u32> {
            (0..n)
                .map(|_| {
                    u32::from_le_bytes([
                        0x58 + (test_lcg(r) % 20) as u8,
                        0x58 + (test_lcg(r) % 20) as u8,
                        0x58 + (test_lcg(r) % 20) as u8,
                        0x58 + (test_lcg(r) % 20) as u8,
                    ])
                })
                .collect()
        };
        let gu_b2: Vec<u32> = (0..n_exp * gu_sc_stride * 8)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let gu_u_b2: Vec<u32> = (0..n_exp * gu_sc_stride * 8)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let gu_b1: Vec<u32> = (0..n_exp * gu_sc_stride * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let gu_u_b1: Vec<u32> = (0..n_exp * gu_sc_stride * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let gu_gsc = mk_sc(n_exp * gu_sc_stride, &mut rng);
        let gu_usc = mk_sc(n_exp * gu_sc_stride, &mut rng);
        let dn_b2: Vec<u32> = (0..n_exp * dn_sc_stride * 8)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let dn_b1: Vec<u32> = (0..n_exp * dn_sc_stride * 4)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let dn_sc = mk_sc(n_exp * dn_sc_stride, &mut rng);

        let g_gu_b2 = dev.create_u32(&gu_b2);
        let g_gu_ub2 = dev.create_u32(&gu_u_b2);
        let g_gu_b1 = dev.create_u32(&gu_b1);
        let g_gu_ub1 = dev.create_u32(&gu_u_b1);
        let g_gu_gsc = dev.create_u32(&gu_gsc);
        let g_gu_usc = dev.create_u32(&gu_usc);
        let g_dn_b2 = dev.create_u32(&dn_b2);
        let g_dn_b1 = dev.create_u32(&dn_b1);
        let g_dn_sc = dev.create_u32(&dn_sc);
        let g_act_qs = dev.empty_u32(k_used * dbpr * 8);
        let g_act_sc = dev.empty_f32(k_used * dbpr);
        let g_act_sum = dev.empty_u32(k_used * dbpr);
        let g_moe_out = dev.empty_f32(h);

        for has_b1 in [false, true] {
            assert!(try_moe_stage1_u3_u2_sdot4(
                &dev,
                &g_gu_b2,
                &g_gu_b1,
                &g_gu_gsc,
                &g_gu_ub2,
                &g_gu_ub1,
                &g_gu_usc,
                &g_xqs,
                &g_xsc,
                &g_xsum,
                &g_tidx,
                &g_act_qs,
                &g_act_sc,
                &g_act_sum,
                1,
                h,
                d_ff,
                k_used,
                gu_sc_stride * 2,
                gu_sc_stride,
                gu_sc_stride,
                1.0,
                0.0,
                has_b1,
                0
            ));
            assert!(try_moe_stage2_u3_u2_sdot4(
                &dev,
                &g_dn_b2,
                &g_dn_b1,
                &g_dn_sc,
                &g_act_qs,
                &g_act_sc,
                &g_act_sum,
                &g_tidx,
                &g_tw,
                &g_moe_out,
                &g_tw,
                &g_moe_out,
                1,
                h,
                d_ff,
                k_used,
                dn_sc_stride * 2,
                if has_b1 { dn_sc_stride } else { 0 },
                dn_sc_stride,
                has_b1,
                false,
                false
            ));
            let got = dev.read_f32(&g_moe_out).unwrap();
            let mut exp = vec![0.0f32; h];
            let bias = if has_b1 { 3.5f32 } else { 1.5f32 };
            let fmt = if has_b1 { 1u32 } else { 0u32 };
            for slot in 0..k_used {
                let e = top_idx[slot] as usize;
                let mut act_f = vec![0.0f32; d_ff];
                for r in 0..d_ff {
                    let rq = r / 4;
                    let ri = r & 3;
                    let (mut gv, mut uv) = (0.0f32, 0.0f32);
                    for b in 0..hbpr {
                        let base = rq * hbpr + b;
                        let (mut gd, mut ud) = (0i32, 0i32);
                        for k in 0..32 {
                            let go = e * gu_sc_stride * 8 + (base * 2 + k / 16) * 4 + ri;
                            let gb2 = (gu_b2[go] >> ((k % 16) * 2)) & 3;
                            let ub2 = (gu_u_b2[go] >> ((k % 16) * 2)) & 3;
                            let (gq, uq) = if has_b1 {
                                let bo = e * gu_sc_stride * 4 + base * 4 + ri;
                                (
                                    ((gb2 << 1) | ((gu_b1[bo] >> k) & 1)) as i32,
                                    ((ub2 << 1) | ((gu_u_b1[bo] >> k) & 1)) as i32,
                                )
                            } else {
                                (gb2 as i32, ub2 as i32)
                            };
                            gd += gq * x_i8[b * 32 + k];
                            ud += uq * x_i8[b * 32 + k];
                        }
                        let gs = test_ue5m3((gu_gsc[e * gu_sc_stride + base] >> (ri * 8)) as u8);
                        let us = test_ue5m3((gu_usc[e * gu_sc_stride + base] >> (ri * 8)) as u8);
                        gv += gs * x_scales[b] * (gd as f32 - bias * x_sums[b] as f32);
                        uv += us * x_scales[b] * (ud as f32 - bias * x_sums[b] as f32);
                    }
                    act_f[r] = (gv / (1.0 + (-gv).exp())) * uv;
                }
                let mut act_q8 = vec![0i32; d_ff];
                let mut act_s = vec![0.0f32; dbpr];
                let mut act_sm = vec![0i32; dbpr];
                for b in 0..dbpr {
                    let mut blk = [0.0f32; 32];
                    blk.copy_from_slice(&act_f[b * 32..b * 32 + 32]);
                    test_fwht32(&mut blk);
                    let (qs, d, sm) = test_quant_q8_1_blk32(&blk);
                    act_s[b] = d;
                    act_sm[b] = sm;
                    for k in 0..32 {
                        act_q8[b * 32 + k] = ((qs[k / 4] >> ((k % 4) * 8)) as i8) as i32;
                    }
                }
                for r in 0..h {
                    let rq = r / 4;
                    let ri = r & 3;
                    let mut tot = 0.0f32;
                    for b in 0..dbpr {
                        let base = rq * dbpr + b;
                        let mut dot = 0i32;
                        for k in 0..32 {
                            let bo = e * dn_sc_stride * 8 + (base * 2 + k / 16) * 4 + ri;
                            let b2 = (dn_b2[bo] >> ((k % 16) * 2)) & 3;
                            let q = if fmt == 1 {
                                let mo = e * dn_sc_stride * 4 + base * 4 + ri;
                                ((b2 << 1) | ((dn_b1[mo] >> k) & 1)) as i32
                            } else {
                                b2 as i32
                            };
                            dot += q * act_q8[b * 32 + k];
                        }
                        let s = test_ue5m3((dn_sc[e * dn_sc_stride + base] >> (ri * 8)) as u8);
                        tot += top_w[slot] * act_s[b] * s * (dot as f32 - bias * act_sm[b] as f32);
                    }
                    exp[r] += tot;
                }
            }
            assert_close(
                if has_b1 { "moe_u3_sliced" } else { "moe_u2_i8" },
                &got,
                &exp,
                1e-2,
            );
        }

        // UProg24 MoE Stage-1 + Stage-2
        let gu_u24_stride = d_ff * hbpr;
        let dn_u24_stride = h * dbpr;
        let u24_gh: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let u24_gl: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let u24_uh: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let u24_ul: Vec<u32> = (0..n_exp * gu_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let u24_dh: Vec<u32> = (0..n_exp * dn_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let u24_dl: Vec<u32> = (0..n_exp * dn_u24_stride * 2)
            .map(|_| test_lcg(&mut rng))
            .collect();
        let g_u24_gh = dev.create_u32(&u24_gh);
        let g_u24_gl = dev.create_u32(&u24_gl);
        let g_u24_uh = dev.create_u32(&u24_uh);
        let g_u24_ul = dev.create_u32(&u24_ul);
        let g_u24_dh = dev.create_u32(&u24_dh);
        let g_u24_dl = dev.create_u32(&u24_dl);
        assert!(try_moe_stage1_uprog24_sdot4(
            &dev,
            &g_u24_gh,
            &g_u24_gl,
            &g_gu_gsc,
            &g_u24_uh,
            &g_u24_ul,
            &g_gu_usc,
            &g_xqs,
            &g_xsc,
            &g_xsum,
            &g_tidx,
            &g_act_qs,
            &g_act_sc,
            &g_act_sum,
            1,
            h,
            d_ff,
            k_used,
            gu_u24_stride,
            gu_sc_stride,
            1.0,
            0.0,
            0
        ));
        assert!(try_moe_stage2_uprog24_sdot4(
            &dev,
            &g_u24_dh,
            &g_u24_dl,
            &g_dn_sc,
            &g_act_qs,
            &g_act_sc,
            &g_act_sum,
            &g_tidx,
            &g_tw,
            &g_moe_out,
            &g_tw,
            &g_moe_out,
            1,
            h,
            d_ff,
            k_used,
            dn_u24_stride,
            dn_sc_stride,
            false,
            false
        ));
        let got_m24 = dev.read_f32(&g_moe_out).unwrap();
        let mut exp_m24 = vec![0.0f32; h];
        for slot in 0..k_used {
            let e = top_idx[slot] as usize;
            let mut act_f = vec![0.0f32; d_ff];
            for r in 0..d_ff {
                let rq = r / 4;
                let ri = r & 3;
                let (mut gv, mut uv) = (0.0f32, 0.0f32);
                for b in 0..hbpr {
                    let (mut gd, mut ud) = (0i32, 0i32);
                    for k in 0..32 {
                        let o = (e * gu_u24_stride + r * hbpr + b) * 2 + k / 16;
                        let sh = (k % 16) * 2;
                        let gq = (((u24_gh[o] >> sh) & 3) << 2) | ((u24_gl[o] >> sh) & 3);
                        let uq = (((u24_uh[o] >> sh) & 3) << 2) | ((u24_ul[o] >> sh) & 3);
                        gd += (gq as i32) * x_i8[b * 32 + k];
                        ud += (uq as i32) * x_i8[b * 32 + k];
                    }
                    let gs =
                        test_ue5m3((gu_gsc[e * gu_sc_stride + rq * hbpr + b] >> (ri * 8)) as u8);
                    let us =
                        test_ue5m3((gu_usc[e * gu_sc_stride + rq * hbpr + b] >> (ri * 8)) as u8);
                    gv += gs * x_scales[b] * (gd as f32 - 7.5 * x_sums[b] as f32);
                    uv += us * x_scales[b] * (ud as f32 - 7.5 * x_sums[b] as f32);
                }
                act_f[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            let mut act_q8 = vec![0i32; d_ff];
            let mut act_s = vec![0.0f32; dbpr];
            let mut act_sm = vec![0i32; dbpr];
            for b in 0..dbpr {
                let mut blk = [0.0f32; 32];
                blk.copy_from_slice(&act_f[b * 32..b * 32 + 32]);
                test_fwht32(&mut blk);
                let (qs, d, sm) = test_quant_q8_1_blk32(&blk);
                act_s[b] = d;
                act_sm[b] = sm;
                for k in 0..32 {
                    act_q8[b * 32 + k] = ((qs[k / 4] >> ((k % 4) * 8)) as i8) as i32;
                }
            }
            for r in 0..h {
                let rq = r / 4;
                let ri = r & 3;
                let mut tot = 0.0f32;
                for b in 0..dbpr {
                    let mut dot = 0i32;
                    for k in 0..32 {
                        let o = (e * dn_u24_stride + r * dbpr + b) * 2 + k / 16;
                        let sh = (k % 16) * 2;
                        let q = (((u24_dh[o] >> sh) & 3) << 2) | ((u24_dl[o] >> sh) & 3);
                        dot += (q as i32) * act_q8[b * 32 + k];
                    }
                    let s = test_ue5m3((dn_sc[e * dn_sc_stride + rq * dbpr + b] >> (ri * 8)) as u8);
                    tot += top_w[slot] * act_s[b] * s * (dot as f32 - 7.5 * act_sm[b] as f32);
                }
                exp_m24[r] += tot;
            }
        }
        assert_close("moe_uprog24", &got_m24, &exp_m24, 1e-2);
    }

    #[test]
    fn hiprtc_64x128_wmma_gemm_parity() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        if !can_use_hiprtc(&dev) {
            return;
        }
        let mut rng = 0xfeed_face_cafe_beefu64;
        for &(m, n, k) in &[
            (16usize, 64usize, 64usize),
            (33, 130, 64),
            (64, 130, 256),
            (128, 64, 256),
        ] {
            let bpr = k / 32;
            let n_pad = n.div_ceil(4) * 4;
            let rq_cnt = n_pad / 4;
            let x: Vec<f32> = (0..m * k)
                .map(|_| ((test_lcg(&mut rng) % 2001) as f32 - 1000.0) * 0.0005)
                .collect();
            let g_x = dev.create_f32(&x);
            let g_y = dev.empty_f32(m * n);

            // Q8_0 SoA 64x128 & fused gate+up+act 64x64 (when M >= 32)
            if m >= 32 {
                let qst = k / 4;
                let spr_u32 = bpr / 2;
                let make_q8 = |r: &mut u64| -> (Vec<u32>, Vec<u32>, Vec<f32>) {
                    let mut qs = vec![0u32; n * qst];
                    let mut sc_u32 = vec![0u32; n * spr_u32];
                    let mut w_f32 = vec![0.0f32; n * k];
                    for row in 0..n {
                        for b in 0..bpr {
                            let d_f = 0.005 + (test_lcg(r) % 20) as f32 * 0.001;
                            let d_h = half::f16::from_f32(d_f);
                            let d = d_h.to_f32();
                            let w_idx = row * spr_u32 + b / 2;
                            sc_u32[w_idx] |= (d_h.to_bits() as u32) << ((b & 1) * 16);
                            for c in 0..32 {
                                let q = ((test_lcg(r) % 63) as i8) - 31;
                                qs[row * qst + b * 8 + c / 4] |=
                                    ((q as u8) as u32) << ((c % 4) * 8);
                                w_f32[row * k + b * 32 + c] = (q as f32) * d;
                            }
                        }
                    }
                    (qs, sc_u32, w_f32)
                };
                let (gqs, gsc, gw) = make_q8(&mut rng);
                let (uqs, usc, uw) = make_q8(&mut rng);
                let g_gqs = dev.create_u32(&gqs);
                let g_gsc = dev.create_u32(&gsc);
                let g_uqs = dev.create_u32(&uqs);
                let g_usc = dev.create_u32(&usc);

                assert!(try_gemm_q8_0_soa(
                    &dev, &g_gqs, &g_gsc, &g_x, &g_y, m, n, k, qst, spr_u32
                ));
                let got = dev.read_f32(&g_y).unwrap();
                let mut exp = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut s = 0.0f32;
                        for ki in 0..k {
                            s += x[mi * k + ki] * gw[ni * k + ki];
                        }
                        exp[mi * n + ni] = s;
                    }
                }
                let i8_active = runtime()
                    .is_some_and(|rt| rt.is_gfx11 && rt.has_fn("gemm_q8_0_soa_64x128_bk64_i8"))
                    && hiprtc_gemm_enabled()
                    && std::env::var_os("DUBU_HIPRTC_NO_I8_WMMA").is_none()
                    && g_x.len.is_multiple_of(4);
                if i8_active {
                    let mut x_q = vec![0.0f32; m * k];
                    for mi in 0..m {
                        for b in 0..bpr {
                            let base = mi * k + b * 32;
                            let amax = x[base..base + 32]
                                .iter()
                                .fold(0.0f32, |acc, &v| acc.max(v.abs()));
                            let da = amax * (1.0f32 / 127.0f32);
                            let inv_d = if amax > 0.0 { 127.0 / amax } else { 0.0 };
                            for c in 0..32 {
                                let q =
                                    (x[base + c] * inv_d).round_ties_even().clamp(-127.0, 127.0);
                                x_q[base + c] = q * da;
                            }
                        }
                    }
                    let mut exp_q8 = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let mut s = 0.0f32;
                            for ki in 0..k {
                                s += x_q[mi * k + ki] * gw[ni * k + ki];
                            }
                            exp_q8[mi * n + ni] = s;
                        }
                    }
                    assert_close(
                        &format!("q8_64x128_{m}x{n}x{k}_i8_ref"),
                        &got,
                        &exp_q8,
                        5e-3,
                    );
                    assert_close(&format!("q8_64x128_{m}x{n}x{k}"), &got, &exp, 5e-2);
                } else {
                    assert_close(&format!("q8_64x128_{m}x{n}x{k}"), &got, &exp, 2e-2);
                }

                for act_type in [0, 1] {
                    assert!(try_gemm_q8_0_soa_gate_up_act(
                        &dev, &g_gqs, &g_gsc, &g_uqs, &g_usc, &g_x, &g_y, m, n, k, qst, spr_u32,
                        act_type
                    ));
                    let got_f = dev.read_f32(&g_y).unwrap();
                    let mut exp_f = vec![0.0f32; m * n];
                    for mi in 0..m {
                        for ni in 0..n {
                            let (mut gv, mut uv) = (0.0f32, 0.0f32);
                            for ki in 0..k {
                                let xv = x[mi * k + ki];
                                gv += xv * gw[ni * k + ki];
                                uv += xv * uw[ni * k + ki];
                            }
                            exp_f[mi * n + ni] = if act_type == 1 {
                                let inner = 0.7978845608f32 * gv * (1.0 + 0.044715 * gv * gv);
                                0.5 * gv * (1.0 + inner.tanh()) * uv
                            } else {
                                (gv / (1.0 + (-gv).exp())) * uv
                            };
                        }
                    }
                    assert_close(
                        &format!("q8_gate_up_a{act_type}_{m}x{n}x{k}"),
                        &got_f,
                        &exp_f,
                        2e-2,
                    );
                }
            }

            // UProg24 64x128
            let sa: Vec<u32> = (0..rq_cnt * bpr)
                .map(|_| {
                    u32::from_le_bytes([
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                    ])
                })
                .collect();
            let sb: Vec<u32> = (0..rq_cnt * bpr)
                .map(|_| {
                    u32::from_le_bytes([
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                        0x50 + (test_lcg(&mut rng) % 16) as u8,
                    ])
                })
                .collect();
            let hi_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
            let lo_w: Vec<u32> = (0..n_pad * bpr * 2).map(|_| test_lcg(&mut rng)).collect();
            let g_sa = dev.create_u32(&sa);
            let g_sb = dev.create_u32(&sb);
            let g_hi = dev.create_u32(&hi_w);
            let g_lo = dev.create_u32(&lo_w);
            assert!(try_gemm_uprog24_64x128(
                &dev, &g_hi, &g_lo, &g_sa, &g_x, &g_y, m, n, k
            ));
            let got_u24 = dev.read_f32(&g_y).unwrap();
            let mut exp_u24 = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let rq = ni / 4;
                    let ri = ni & 3;
                    let mut sum = 0.0f32;
                    for ki in 0..k {
                        let blk = ki / 32;
                        let kk = ki & 31;
                        let o = (ni * bpr + blk) * 2 + kk / 16;
                        let sh = (kk % 16) * 2;
                        let q = (((hi_w[o] >> sh) & 3) << 2) | ((lo_w[o] >> sh) & 3);
                        let s = test_ue5m3((sa[rq * bpr + blk] >> (ri * 8)) as u8);
                        sum += x[mi * k + ki] * (q as f32 - 7.5) * s;
                    }
                    exp_u24[mi * n + ni] = sum;
                }
            }
            assert_close(
                &format!("uprog24_64x128_{m}x{n}x{k}"),
                &got_u24,
                &exp_u24,
                2e-2,
            );

            // All 7 Row-Quad formats (fmt_id = 0..=6)
            let pa: Vec<u32> = (0..rq_cnt * bpr * 8 * 4)
                .map(|_| test_lcg(&mut rng))
                .collect();
            let pb: Vec<u32> = (0..rq_cnt * bpr * 2 * 4)
                .map(|_| test_lcg(&mut rng))
                .collect();
            let g_pa = dev.create_u32(&pa);
            let g_pb = dev.create_u32(&pb);
            for fmt_id in 0u32..=6 {
                assert!(try_gemm_rq_64x128(
                    &dev, &g_pa, &g_pb, &g_sa, &g_sb, &g_x, &g_y, m, n, k, fmt_id
                ));
                let got_rq = dev.read_f32(&g_y).unwrap();
                let mut exp_rq = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut sum = 0.0f32;
                        for ki in 0..k {
                            sum += x[mi * k + ki]
                                * rq_dequant_elem(fmt_id, &pa, &pb, &sa, &sb, ni, ki, bpr);
                        }
                        exp_rq[mi * n + ni] = sum;
                    }
                }
                let tol = if fmt_id == 5 { 1e-1 } else { 3e-2 };
                assert_close(
                    &format!("rq_fmt{fmt_id}_{m}x{n}x{k}"),
                    &got_rq,
                    &exp_rq,
                    tol,
                );
            }
        }
    }

    #[test]
    fn hiprtc_deltanet_wy_parity() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        if !can_use_hiprtc(&dev) {
            return;
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        let next_f = |r: &mut u64| -> f32 { ((test_lcg(r) % 2001) as f32 - 1000.0) * 0.001 };
        let n_k_heads = 4usize;
        let n_v_heads = 8usize;
        let d_k = 128usize;
        let d_v = 128usize;
        let q_scale = 1.0f32 / (d_k as f32).sqrt();

        for &fused in &[false, true] {
            for &batch in &[32usize, 47usize, 128usize] {
                let mut q = vec![0.0f32; batch * n_k_heads * d_k];
                let mut k = vec![0.0f32; batch * n_k_heads * d_k];
                let mut v = vec![0.0f32; batch * n_v_heads * d_v];
                for x in q.iter_mut() {
                    *x = next_f(&mut rng) * 0.5;
                }
                for t in 0..batch {
                    for h in 0..n_k_heads {
                        let base = (t * n_k_heads + h) * d_k;
                        let mut ss = 0.0f32;
                        for d in 0..d_k {
                            let val = next_f(&mut rng);
                            k[base + d] = val;
                            ss += val * val;
                        }
                        let inv = 1.0 / ss.sqrt().max(1e-6);
                        for d in 0..d_k {
                            k[base + d] *= inv;
                        }
                    }
                }
                for x in v.iter_mut() {
                    *x = next_f(&mut rng) * 0.5;
                }
                let s0: Vec<f32> = (0..n_v_heads * d_v * d_k)
                    .map(|_| next_f(&mut rng) * 0.1)
                    .collect();

                let ba_str = 2 * n_v_heads + 4;
                let ba_off = 2;
                let mut beta_in = vec![0.0f32; batch * if fused { ba_str } else { n_v_heads }];
                let mut g_or_dt = vec![0.0f32; if fused { n_v_heads } else { batch * n_v_heads }];
                let mut ssm_a = vec![0.0f32; n_v_heads];
                let mut beta_ref = vec![0.0f32; batch * n_v_heads];
                let mut g_ref = vec![0.0f32; batch * n_v_heads];

                if fused {
                    for h in 0..n_v_heads {
                        g_or_dt[h] = next_f(&mut rng) * 0.5;
                        ssm_a[h] = -(0.02 + (test_lcg(&mut rng) % 100) as f32 * 0.001);
                    }
                    for t in 0..batch {
                        for h in 0..n_v_heads {
                            let br = next_f(&mut rng);
                            let ar = next_f(&mut rng);
                            beta_in[t * ba_str + ba_off + h] = br;
                            beta_in[t * ba_str + ba_off + n_v_heads + h] = ar;
                            beta_ref[t * n_v_heads + h] = 1.0 / (1.0 + (-br).exp());
                            let a_in = ar + g_or_dt[h];
                            let sp = a_in.max(0.0) + (1.0 + (-a_in.abs()).exp()).ln();
                            g_ref[t * n_v_heads + h] = sp * ssm_a[h];
                        }
                    }
                } else {
                    for i in 0..batch * n_v_heads {
                        let b = 0.05 + (test_lcg(&mut rng) % 90) as f32 * 0.01;
                        let g = -(0.001 + (test_lcg(&mut rng) % 50) as f32 * 0.001);
                        beta_in[i] = b;
                        g_or_dt[i] = g;
                        beta_ref[i] = b;
                        g_ref[i] = g;
                    }
                }

                // CPU FP32 reference recurrence.
                let mut state_ref = s0.clone();
                let mut out_ref = vec![0.0f32; batch * n_v_heads * d_v];
                for t in 0..batch {
                    for vh in 0..n_v_heads {
                        let kh = vh % n_k_heads;
                        let b = beta_ref[t * n_v_heads + vh];
                        let ge = g_ref[t * n_v_heads + vh].exp();
                        let q_base = (t * n_k_heads + kh) * d_k;
                        let k_base = (t * n_k_heads + kh) * d_k;
                        let v_base = (t * n_v_heads + vh) * d_v;
                        let o_base = (t * n_v_heads + vh) * d_v;
                        for j in 0..d_v {
                            let s_base = (vh * d_v + j) * d_k;
                            let mut kv_mem = 0.0f32;
                            for d in 0..d_k {
                                state_ref[s_base + d] *= ge;
                                kv_mem += state_ref[s_base + d] * k[k_base + d];
                            }
                            let delta = (v[v_base + j] - kv_mem) * b;
                            let mut y = 0.0f32;
                            for d in 0..d_k {
                                let ns = state_ref[s_base + d] + k[k_base + d] * delta;
                                state_ref[s_base + d] = ns;
                                y += ns * q[q_base + d];
                            }
                            out_ref[o_base + j] = y * q_scale;
                        }
                    }
                }

                let g_q = dev.create_f32(&q);
                let g_k = dev.create_f32(&k);
                let g_v = dev.create_f32(&v);
                let g_bi = dev.create_f32(&beta_in);
                let g_gd = dev.create_f32(&g_or_dt);
                let g_sa = dev.create_f32(&ssm_a);
                let g_w = dev.empty_f32(batch * n_v_heads * d_k);
                let g_u = dev.empty_f32(batch * n_v_heads * d_v);
                let g_gc = dev.empty_f32(batch * n_v_heads);
                let g_m = dev.empty_f32(batch.div_ceil(32) * n_v_heads * 1024);
                let g_state = dev.create_f32(&s0);
                let g_out = dev.empty_f32(batch * n_v_heads * d_v);
                assert!(try_deltanet_prefill_chunked_wy(
                    &dev,
                    &g_q,
                    &g_k,
                    &g_v,
                    &g_bi,
                    &g_gd,
                    &g_sa,
                    &g_w,
                    &g_u,
                    &g_gc,
                    Some(&g_m),
                    &g_state,
                    &g_out,
                    batch,
                    n_k_heads,
                    n_v_heads,
                    d_k,
                    d_v,
                    q_scale,
                    ba_off,
                    ba_str,
                    fused,
                ));
                let got_out = dev.read_f32(&g_out).unwrap();
                let got_state = dev.read_f32(&g_state).unwrap();
                assert_close(
                    &format!("dn_wy_out_f{fused}_b{batch}"),
                    &got_out,
                    &out_ref,
                    2e-2,
                );
                assert_close(
                    &format!("dn_wy_state_f{fused}_b{batch}"),
                    &got_state,
                    &state_ref,
                    2e-2,
                );
            }
        }
    }

    #[test]
    fn hiprtc_paged_lds_flash_attn_parity() {
        let dev = Device::init(BackendPreference::Hip).unwrap();
        if !can_use_hiprtc(&dev) {
            return;
        }
        let mut rng = 0xcafe_babe_1357_2468u64;
        let next_f = |r: &mut u64| -> f32 { ((test_lcg(r) % 2001) as f32 - 1000.0) * 0.001 };
        let block_size = 16usize;
        let n_heads = 8usize;
        let n_kv_heads = 4usize;

        for &head_dim in &[64usize, 128usize, 256usize, 512usize] {
            for &kv_q8 in &[false, true] {
                for &(pos_start, batch, window_size, has_sinks) in &[
                    (0usize, 16usize, 0usize, false),
                    (73usize, 67usize, 64usize, true),
                    (0usize, 128usize, 0usize, true),
                ] {
                    let max_kv = pos_start + batch;
                    let n_blocks = max_kv.div_ceil(block_size);
                    // Permuted block table to test real indirection.
                    let mut bt: Vec<u32> = (0..n_blocks as u32).collect();
                    bt.reverse();
                    let row_stride_u32 = if kv_q8 {
                        (head_dim / 32) * 9
                    } else {
                        head_dim / 2
                    };
                    let total_cache_u32 = n_blocks * block_size * n_kv_heads * row_stride_u32;
                    let mut k_cache = vec![0u32; total_cache_u32];
                    let mut v_cache = vec![0u32; total_cache_u32];
                    for blk in 0..n_blocks {
                        for slot in 0..block_size {
                            for kv_h in 0..n_kv_heads {
                                let base = ((blk * block_size + slot) * n_kv_heads + kv_h)
                                    * row_stride_u32;
                                if kv_q8 {
                                    for sb in 0..head_dim / 32 {
                                        let sc_h = half::f16::from_f32(
                                            0.01 + (test_lcg(&mut rng) % 20) as f32 * 0.001,
                                        );
                                        k_cache[base + sb * 9] = sc_h.to_bits() as u32;
                                        v_cache[base + sb * 9] = sc_h.to_bits() as u32;
                                        for w in 0..8 {
                                            k_cache[base + sb * 9 + 1 + w] = test_lcg(&mut rng);
                                            v_cache[base + sb * 9 + 1 + w] = test_lcg(&mut rng);
                                        }
                                    }
                                } else {
                                    for d2 in 0..head_dim / 2 {
                                        let h0 =
                                            half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                        let h1 =
                                            half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                        k_cache[base + d2] = h0 | (h1 << 16);
                                        let v0 =
                                            half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                        let v1 =
                                            half::f16::from_f32(next_f(&mut rng)).to_bits() as u32;
                                        v_cache[base + d2] = v0 | (v1 << 16);
                                    }
                                }
                            }
                        }
                    }
                    let q: Vec<f32> = (0..batch * n_heads * head_dim)
                        .map(|_| next_f(&mut rng))
                        .collect();
                    let sinks: Vec<f32> = (0..n_heads).map(|_| next_f(&mut rng) * 0.5).collect();
                    let scale = 1.0f32 / (head_dim as f32).sqrt();

                    let g_q = dev.create_f32(&q);
                    let g_bt = dev.create_u32(&bt);
                    let g_kc = dev.create_u32(&k_cache);
                    let g_vc = dev.create_u32(&v_cache);
                    let g_s = dev.create_f32(&sinks);
                    let g_new = dev.empty_f32(batch * n_heads * head_dim);
                    let g_ref = dev.empty_f32(batch * n_heads * head_dim);

                    unsafe {
                        std::env::remove_var("DUBU_DEV_NO_PAGED_LDS_FA");
                    }
                    assert!(try_causal_flash_attention_prefill(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_s,
                        &g_new,
                        pos_start,
                        batch,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        row_stride_u32,
                        window_size,
                        scale,
                        has_sinks,
                        kv_q8,
                    ));
                    unsafe {
                        std::env::set_var("DUBU_DEV_NO_PAGED_LDS_FA", "1");
                    }
                    assert!(try_causal_flash_attention_prefill(
                        &dev,
                        &g_q,
                        &g_bt,
                        &g_kc,
                        &g_vc,
                        &g_s,
                        &g_ref,
                        pos_start,
                        batch,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        block_size,
                        row_stride_u32,
                        window_size,
                        scale,
                        has_sinks,
                        kv_q8,
                    ));
                    unsafe {
                        std::env::remove_var("DUBU_DEV_NO_PAGED_LDS_FA");
                    }
                    let got = dev.read_f32(&g_new).unwrap();
                    let exp = dev.read_f32(&g_ref).unwrap();
                    assert_close(
                        &format!(
                            "paged_fa_d{head_dim}_q8{kv_q8}_ps{pos_start}_b{batch}_w{window_size}_s{has_sinks}"
                        ),
                        &got,
                        &exp,
                        2e-2,
                    );
                }
            }
        }
    }
}
