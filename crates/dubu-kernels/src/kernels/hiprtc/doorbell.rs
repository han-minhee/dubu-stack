//! Host-mapped UMA doorbell ring for low-latency HIPRTC packet dispatch.

use super::ffi::{
    HIP_EVENT_DISABLE_TIMING, HIP_SUCCESS, HipApi, HipDevicePtr, HipEvent, HipStream,
};
use super::runtime::{HiprtcRuntime, hiprtc_err};
use cubecl::server::ServerError;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[repr(C, align(4096))]
pub(super) struct DoorbellHost {
    pub(super) done: u32,
    pub(super) _pad: u32,
    pub(super) seq: AtomicU64,
    pub(super) out_fmt: AtomicU32,
    pub(super) out_bytes: AtomicU32,
    pub(super) _pad2: u64,
    pub(super) wg_err: [f32; 64],
    pub(super) wg_x: [f32; 64],
    pub(super) _rest: [u64; 444],
}

const _: () = assert!(std::mem::size_of::<DoorbellHost>() == 4096);

pub struct UmaDoorbell {
    pub(super) host_ptr: *mut DoorbellHost,
    pub(super) dev_ptr: HipDevicePtr,
    pub(super) state: Mutex<(u64, u32)>,
}

// SAFETY: `UmaDoorbell` lives inside the process-lifetime `HiprtcRuntime` singleton,
// `host_ptr` is heap-allocated and pinned via `hipHostRegister`, and `state` is mutex-guarded.
unsafe impl Send for UmaDoorbell {}
unsafe impl Sync for UmaDoorbell {}

impl HiprtcRuntime {
    pub unsafe fn pack_bf16_and_sync(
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
            let use_1wg = n_pairs <= 8192
                && self
                    .funcs
                    .contains_key("pack_f32_to_bf16_u32_fast_doorbell_1wg");
            let use_gs = !use_1wg
                && self
                    .funcs
                    .contains_key("pack_f32_to_bf16_u32_fast_doorbell_gs");
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_seq = st.0.wrapping_add(1);
            st.0 = next_seq;
            let done_dptr = db.dev_ptr;
            let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
            if use_1wg {
                let mut p_src = src_ptr;
                let mut p_dst = send_dptr;
                let mut p_np = n_pairs as c_int;
                let mut p_db = seq_dptr;
                let mut p_seq = next_seq;
                let mut params: [*mut c_void; 5] = [
                    (&mut p_src as *mut HipDevicePtr).cast(),
                    (&mut p_dst as *mut HipDevicePtr).cast(),
                    (&mut p_np as *mut c_int).cast(),
                    (&mut p_db as *mut HipDevicePtr).cast(),
                    (&mut p_seq as *mut u64).cast(),
                ];
                unsafe {
                    self.launch_on_stream(
                        stream,
                        "pack_f32_to_bf16_u32_fast_doorbell_1wg",
                        (1, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                }
                .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell_1wg failed"))?;
            } else {
                let launch_grid = if use_gs { grid_x.clamp(1, 64) } else { grid_x };
                let target_done = st.1.wrapping_add(launch_grid);
                st.1 = target_done;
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
                let kname = if use_gs {
                    "pack_f32_to_bf16_u32_fast_doorbell_gs"
                } else {
                    "pack_f32_to_bf16_u32_fast_doorbell"
                };
                unsafe {
                    self.launch_on_stream(
                        stream,
                        kname,
                        (launch_grid, 1, 1),
                        (256, 1, 1),
                        &mut params,
                    )
                }
                .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell failed"))?;
            }
            let host = unsafe { &*db.host_ptr };
            let deadline = Instant::now() + Duration::from_secs(5);
            let mut spins = 0u32;
            loop {
                if host.seq.load(Ordering::Acquire) >= next_seq {
                    return Ok(());
                }
                spins = spins.wrapping_add(1);
                if (spins & 255) == 0 && Instant::now() >= deadline {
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

    /// Launch `pack_f32_to_bf16_u32_fast_doorbell_gs` (or `1wg`) into `send_dptr` without
    /// waiting on the doorbell yet, returning the sequence number for Async Tile-TP overlap.
    pub unsafe fn pack_bf16_async_doorbell(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_pairs: usize,
        grid_x: u32,
    ) -> Result<Option<u64>, ServerError> {
        let Some(ref db) = self.doorbell else {
            return Ok(None);
        };
        if std::env::var_os("DUBU_DEV_NO_UMA_DOORBELL").is_some() {
            return Ok(None);
        }
        let use_1wg = n_pairs <= 8192
            && self
                .funcs
                .contains_key("pack_f32_to_bf16_u32_fast_doorbell_1wg");
        let use_gs = !use_1wg
            && self
                .funcs
                .contains_key("pack_f32_to_bf16_u32_fast_doorbell_gs");
        let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
        let next_seq = st.0.wrapping_add(1);
        st.0 = next_seq;
        let done_dptr = db.dev_ptr;
        let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
        if use_1wg {
            let mut p_src = src_ptr;
            let mut p_dst = send_dptr;
            let mut p_np = n_pairs as c_int;
            let mut p_db = seq_dptr;
            let mut p_seq = next_seq;
            let mut params: [*mut c_void; 5] = [
                (&mut p_src as *mut HipDevicePtr).cast(),
                (&mut p_dst as *mut HipDevicePtr).cast(),
                (&mut p_np as *mut c_int).cast(),
                (&mut p_db as *mut HipDevicePtr).cast(),
                (&mut p_seq as *mut u64).cast(),
            ];
            unsafe {
                self.launch_on_stream(
                    stream,
                    "pack_f32_to_bf16_u32_fast_doorbell_1wg",
                    (1, 1, 1),
                    (256, 1, 1),
                    &mut params,
                )
            }
            .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell_1wg failed"))?;
        } else {
            let launch_grid = if use_gs { grid_x.clamp(1, 64) } else { grid_x };
            let target_done = st.1.wrapping_add(launch_grid);
            st.1 = target_done;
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
            let kname = if use_gs {
                "pack_f32_to_bf16_u32_fast_doorbell_gs"
            } else {
                "pack_f32_to_bf16_u32_fast_doorbell"
            };
            unsafe {
                self.launch_on_stream(stream, kname, (launch_grid, 1, 1), (256, 1, 1), &mut params)
            }
            .map_err(|()| hiprtc_err("pack_f32_to_bf16_u32_fast_doorbell failed"))?;
        }
        Ok(Some(next_seq))
    }

    pub unsafe fn wait_doorbell_seq(
        &self,
        stream: HipStream,
        target_seq: u64,
    ) -> Result<(), ServerError> {
        let Some(ref db) = self.doorbell else {
            return unsafe { self.sync_stream_fast(stream) }
                .map_err(|()| hiprtc_err("HIP stream sync fallback failed"));
        };
        let host = unsafe { &*db.host_ptr };
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut spins = 0u32;
        loop {
            if host.seq.load(Ordering::Acquire) >= target_seq {
                return Ok(());
            }
            spins = spins.wrapping_add(1);
            if (spins & 255) == 0 && Instant::now() >= deadline {
                tracing::warn!(
                    "UMA doorbell timed out at seq={target_seq}; falling back to sync_stream_fast"
                );
                return unsafe { self.sync_stream_fast(stream) }.map_err(|()| {
                    hiprtc_err("HIP stream sync fallback after doorbell timeout failed")
                });
            }
            std::hint::spin_loop();
        }
    }

    /// Pack prefill activation tensor (`n_elems % 32 == 0`) with FWHT-32 INT8 (`req_fmt=1`) or
    /// INT4 (`req_fmt=2`) and a self-describing 16 B `DQW1` header. Automatically falls back to
    /// `pack_bf16_hdr_doorbell_gs` (`fmt=0`) when exact relative residual L2 error exceeds 2%.
    /// Returns the total wire bytes written to `send_dptr` (including the 16 B header).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pack_quant_prefill_and_sync(
        &self,
        stream: HipStream,
        src_ptr: HipDevicePtr,
        send_dptr: HipDevicePtr,
        n_elems: usize,
        req_fmt: c_int,
        max_rel_err_sq: f32,
        bf16_grid_x: u32,
    ) -> Result<usize, ServerError> {
        let Some(ref db) = self.doorbell else {
            return Err(hiprtc_err("quant prefill pack requires UMA doorbell"));
        };
        if !self
            .funcs
            .contains_key("pack_fwht32_quant_prefill_doorbell_gs")
            || !self.funcs.contains_key("pack_bf16_hdr_doorbell_gs")
        {
            return Err(hiprtc_err("quant prefill HIPRTC kernels unavailable"));
        }
        let n_blk = n_elems / 32;
        let launch_grid = n_blk.div_ceil(8).clamp(1, 64) as u32;
        let (next_seq, target_done) = {
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let next_seq = st.0.wrapping_add(1);
            let target_done = st.1.wrapping_add(launch_grid);
            st.0 = next_seq;
            st.1 = target_done;
            (next_seq, target_done)
        };
        let done_dptr = db.dev_ptr;
        let seq_dptr = unsafe { db.dev_ptr.cast::<u8>().add(8).cast::<c_void>() };
        let out_fmt_dptr = unsafe { db.dev_ptr.cast::<u8>().add(16).cast::<c_void>() };
        let out_bytes_dptr = unsafe { db.dev_ptr.cast::<u8>().add(20).cast::<c_void>() };
        let wg_err_dptr = unsafe { db.dev_ptr.cast::<u8>().add(32).cast::<c_void>() };
        let wg_x_dptr = unsafe { db.dev_ptr.cast::<u8>().add(288).cast::<c_void>() };

        let mut p_src = src_ptr;
        let mut p_dst = send_dptr;
        let mut p_ne = n_elems as c_int;
        let mut p_fmt = req_fmt;
        let mut p_err = max_rel_err_sq;
        let mut p_done = done_dptr;
        let mut p_db = seq_dptr;
        let mut p_seq = next_seq;
        let mut p_tgt = target_done;
        let mut p_ofmt = out_fmt_dptr;
        let mut p_obyt = out_bytes_dptr;
        let mut p_werr = wg_err_dptr;
        let mut p_wx = wg_x_dptr;
        let mut params: [*mut c_void; 13] = [
            (&mut p_src as *mut HipDevicePtr).cast(),
            (&mut p_dst as *mut HipDevicePtr).cast(),
            (&mut p_ne as *mut c_int).cast(),
            (&mut p_fmt as *mut c_int).cast(),
            (&mut p_err as *mut f32).cast(),
            (&mut p_done as *mut HipDevicePtr).cast(),
            (&mut p_db as *mut HipDevicePtr).cast(),
            (&mut p_seq as *mut u64).cast(),
            (&mut p_tgt as *mut u32).cast(),
            (&mut p_ofmt as *mut HipDevicePtr).cast(),
            (&mut p_obyt as *mut HipDevicePtr).cast(),
            (&mut p_werr as *mut HipDevicePtr).cast(),
            (&mut p_wx as *mut HipDevicePtr).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_fwht32_quant_prefill_doorbell_gs",
                (launch_grid, 1, 1),
                (256, 1, 1),
                &mut params,
            )
        }
        .map_err(|()| hiprtc_err("pack_fwht32_quant_prefill_doorbell_gs failed"))?;
        unsafe { self.wait_doorbell_seq(stream, next_seq)? };
        let host = unsafe { &*db.host_ptr };
        let got_fmt = host.out_fmt.load(Ordering::Acquire);
        if got_fmt != u32::MAX {
            return Ok(host.out_bytes.load(Ordering::Acquire) as usize);
        }
        // Relative residual L2 error exceeded threshold: fall back to BF16 with DQW1 header.
        let n_pairs = n_elems / 2;
        let fb_grid = bf16_grid_x.clamp(1, 64);
        let (fb_seq, fb_tgt) = {
            let mut st = db.state.lock().unwrap_or_else(|e| e.into_inner());
            let fb_seq = st.0.wrapping_add(1);
            let fb_tgt = st.1.wrapping_add(fb_grid);
            st.0 = fb_seq;
            st.1 = fb_tgt;
            (fb_seq, fb_tgt)
        };
        let mut p_src2 = src_ptr;
        let mut p_dst2 = send_dptr;
        let mut p_np2 = n_pairs as c_int;
        let mut p_done2 = done_dptr;
        let mut p_db2 = seq_dptr;
        let mut p_seq2 = fb_seq;
        let mut p_tgt2 = fb_tgt;
        let mut fb_params: [*mut c_void; 7] = [
            (&mut p_src2 as *mut HipDevicePtr).cast(),
            (&mut p_dst2 as *mut HipDevicePtr).cast(),
            (&mut p_np2 as *mut c_int).cast(),
            (&mut p_done2 as *mut HipDevicePtr).cast(),
            (&mut p_db2 as *mut HipDevicePtr).cast(),
            (&mut p_seq2 as *mut u64).cast(),
            (&mut p_tgt2 as *mut u32).cast(),
        ];
        unsafe {
            self.launch_on_stream(
                stream,
                "pack_bf16_hdr_doorbell_gs",
                (fb_grid, 1, 1),
                (256, 1, 1),
                &mut fb_params,
            )
        }
        .map_err(|()| hiprtc_err("pack_bf16_hdr_doorbell_gs failed"))?;
        unsafe { self.wait_doorbell_seq(stream, fb_seq)? };
        Ok(16 + n_pairs * 4)
    }
}
