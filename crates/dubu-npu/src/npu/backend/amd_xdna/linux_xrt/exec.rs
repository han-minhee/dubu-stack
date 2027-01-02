use std::ffi::CString;
#[cfg(feature = "hip")]
use std::ffi::c_void;
use std::path::Path;
#[cfg(feature = "hip")]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(feature = "hip")]
use dubu_core::core::DType;

use crate::npu::error::{NpuError, Result};

use super::super::{
    BFP16_ROUND_ROWS, bf16_to_f32, bfp16_w_bytes, bfp16_x_bytes, find_xdna_gemm_xclbin,
    find_xdna_xclbin_dir, find_xrt_bridge_lib, gen_bfp16_gemm_seq, pack_x_bfp16_from_f32,
};
use super::{BoSlot, XrtBridgeFns, XrtExecState};
#[cfg(feature = "hip")]
use super::{PersistentOutlierStats, npu_profile_enabled};

/// Real AMD XDNA 2 (`AIE2P`) `GemmExecutor` backed by XRT 2.21+ via dynamic `dlopen`
/// of `libdubu_xrt_bridge.so` (zero hard link in `dubu`).
pub struct AmdXrtGemmExecutor {
    pub(super) state: Mutex<XrtExecState>,
    pub(super) xclbin_path: std::path::PathBuf,
    #[cfg(feature = "hip")]
    pub(super) interop_logged: AtomicBool,
    pub(super) zero_copy_ops: AtomicU64,
    pub(super) pack_us: AtomicU64,
    pub(super) exec_us: AtomicU64,
    pub(super) unpack_us: AtomicU64,
}

impl AmdXrtGemmExecutor {
    pub fn try_new(xclbin_path: &Path, bridge_path: &Path) -> Result<Self> {
        Self::try_new_with_index(0, xclbin_path, bridge_path, "MLIR_AIE")
    }

    pub fn try_new_with_index(
        dev_index: u32,
        xclbin_path: &Path,
        bridge_path: &Path,
        kernel_name: &str,
    ) -> Result<Self> {
        let fns = Arc::new(XrtBridgeFns::load(bridge_path)?);
        let cxcl = CString::new(xclbin_path.to_string_lossy().as_bytes())
            .map_err(|e| NpuError::RuntimeLoad(format!("invalid xclbin path: {e}")))?;
        let ck = CString::new(kernel_name)
            .map_err(|e| NpuError::RuntimeLoad(format!("invalid kernel name: {e}")))?;
        let ctx = unsafe { (fns.open)(dev_index, cxcl.as_ptr(), ck.as_ptr()) };
        if ctx.is_null() {
            return Err(NpuError::RuntimeLoad(format!(
                "dubu_xrt_open(dev={dev_index}, {}) failed (check memlock limit / accel permissions)",
                xclbin_path.display()
            )));
        }
        let grp_y = unsafe { (fns.group_id)(ctx, 0) };
        let grp_x = unsafe { (fns.group_id)(ctx, 1) };
        let grp_w = unsafe { (fns.group_id)(ctx, 2) };
        Ok(Self {
            state: Mutex::new(XrtExecState {
                fns,
                ctx,
                grp_y,
                grp_x,
                grp_w,
                bo_y: BoSlot::empty(),
                bo_x: BoSlot::empty(),
                bo_w: BoSlot::empty(),
                #[cfg(feature = "hip")]
                outlier_stats: None,
                #[cfg(feature = "hip")]
                outlier_stats_init_attempted: false,
                w_cache: Vec::new(),
                w_cache_bytes: 0,
                art_cache: crate::npu::ArtifactCache::new(
                    crate::npu::ArtifactCache::default_cache_dir(),
                ),
                art_cache_misses: std::collections::HashSet::new(),
                instr_cache: std::collections::HashMap::new(),
            }),
            xclbin_path: xclbin_path.to_path_buf(),
            #[cfg(feature = "hip")]
            interop_logged: AtomicBool::new(false),
            zero_copy_ops: AtomicU64::new(0),
            pack_us: AtomicU64::new(0),
            exec_us: AtomicU64::new(0),
            unpack_us: AtomicU64::new(0),
        })
    }

    /// Return cumulative zero-copy `(ops, pack_us, exec_us, unpack_us)` timings.
    pub fn zero_copy_profile(&self) -> (u64, u64, u64, u64) {
        (
            self.zero_copy_ops.load(Ordering::Relaxed),
            self.pack_us.load(Ordering::Relaxed),
            self.exec_us.load(Ordering::Relaxed),
            self.unpack_us.load(Ordering::Relaxed),
        )
    }

    pub fn try_new_default() -> Option<Self> {
        let dir = find_xdna_xclbin_dir()?;
        let xclbin = find_xdna_gemm_xclbin(&dir)?;
        let bridge = find_xrt_bridge_lib(Some(&dir))?;
        match Self::try_new(&xclbin, &bridge) {
            Ok(exec) => Some(exec),
            Err(e) => {
                tracing::warn!(error = %e, "failed to initialize AMD XDNA2 XRT executor");
                None
            }
        }
    }

    pub fn xclbin_path(&self) -> &Path {
        &self.xclbin_path
    }

    /// Probe whether a BO can be imported into ROCm HIP via `hipImportExternalMemory`
    /// (preferred zero-copy `dma-buf` path), mapped via `hipHostRegister(MAPPED)`, or staged
    /// through persistent coherent `hipHostMalloc(MAPPED | COHERENT)`.
    /// Returns `"dmabuf"`, `"host_mapped"`, `"hip_pinned_stage"`, or `"host_copy"`.
    #[cfg(not(feature = "hip"))]
    pub fn probe_hip_interop_mode(&self, _bytes: usize) -> &'static str {
        "host_copy"
    }

    /// Probe whether a BO can be imported into ROCm HIP via `hipImportExternalMemory`
    /// (preferred zero-copy `dma-buf` path), mapped via `hipHostRegister(MAPPED)`, or staged
    /// through persistent coherent `hipHostMalloc(MAPPED | COHERENT)`.
    /// Returns `"dmabuf"`, `"host_mapped"`, `"hip_pinned_stage"`, or `"host_copy"`.
    #[cfg(feature = "hip")]
    pub fn probe_hip_interop_mode(&self, bytes: usize) -> &'static str {
        let Some(api) = dubu_kernels::kernels::hiprtc::ffi::get_api() else {
            return "host_copy";
        };
        let Ok(mut st) = self.state.lock() else {
            return "host_copy";
        };
        let fns = Arc::clone(&st.fns);
        let ctx = st.ctx;
        let grp = st.grp_x;
        let sz = bytes.max(4096);
        if st.bo_x.ensure(&fns, ctx, grp, sz).is_err() {
            return "host_copy";
        }
        match st.bo_x.ensure_hip_mapped(api, &fns, sz) {
            Some((_, super::super::MappedBoKind::DmaBuf, _)) => "dmabuf",
            Some((_, super::super::MappedBoKind::HostRegister, _)) => "host_mapped",
            Some((_, super::super::MappedBoKind::PinnedHipStage, _)) => "hip_pinned_stage",
            None => "host_copy",
        }
    }

    pub(super) fn packed_w_cache_key(
        w_key: u64,
        k_pad: usize,
        n_pad: usize,
    ) -> crate::npu::ArtifactKey {
        crate::npu::ArtifactKey {
            model_sha256: format!("xdna2_w_{w_key:016x}"),
            hw_fingerprint: "amd-xdna2-aie2p".to_owned(),
            shape_bucket: format!("k{k_pad}_n{n_pad}"),
            quant_tag: "bfp16ebs8".to_owned(),
        }
    }

    /// Export the X BO as a Linux `dma-buf` fd (returns `fd >= 0` for ROCm HIP interop check).
    pub fn test_export_dmabuf(&self, bytes: usize) -> Result<i32> {
        let mut st = self
            .state
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
        let fns = Arc::clone(&st.fns);
        let ctx = st.ctx;
        let grp = st.grp_x;
        st.bo_x.ensure(&fns, ctx, grp, bytes.max(4096))?;
        let fd = unsafe { (fns.bo_export)(st.bo_x.handle) };
        if fd < 0 {
            return Err(NpuError::ExecutionFailed(
                "dubu_xrt_bo_export_dmabuf failed".into(),
            ));
        }
        Ok(fd)
    }

    fn shape_key(rounds: u32, kc: u32, nb: u32, ldy: u32) -> u64 {
        ((rounds as u64) << 48) | ((kc as u64) << 32) | ((nb as u64) << 16) | (ldy as u64)
    }

    fn outlier_guard_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("DUBU_XDNA_DISABLE_OUTLIER_GUARD").is_none())
    }

    fn weight_key(w: &[u16], cols: usize, rows: usize) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        };
        mix(&mut h, cols as u64);
        mix(&mut h, rows as u64);
        let n = w.len();
        if n > 0 {
            // Content-only deterministic sample hash (no ASLR pointer!) so disk cache hits across runs.
            let step = (n / 64).max(1);
            let mut i = 0;
            while i < n {
                mix(&mut h, w[i] as u64);
                i += step;
            }
            mix(&mut h, w[n - 1] as u64);
        }
        h
    }

    pub(super) fn exec_f32_kn_f16(
        &self,
        x_f32: &[f32],
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<Vec<f32>> {
        if batch == 0 || cols == 0 || rows == 0 {
            return Ok(Vec::new());
        }
        if x_f32.len() != batch * cols || w_kn_f16.len() != cols * rows {
            return Err(NpuError::ExecutionFailed(
                "XDNA2 GEMM buffer size mismatch".into(),
            ));
        }
        if Self::outlier_guard_enabled() {
            super::super::check_bfp16_activation_range(x_f32)?;
        }
        let k_pad = super::super::bfp16_k_pad(cols);
        let n_pad = rows.div_ceil(1024) * 1024;
        let kc = (k_pad / 128) as u32;
        let nb = (n_pad / 1024) as u32;
        let ldy = n_pad as u32;

        let max_chunk_rows = super::super::bfp16_max_chunk_rows(k_pad);

        let mut st = self
            .state
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
        let fns = Arc::clone(&st.fns);
        let ctx = st.ctx;
        let grp_x = st.grp_x;
        let grp_y = st.grp_y;

        let w_bytes = bfp16_w_bytes(n_pad, k_pad);
        let w_key = Self::weight_key(w_kn_f16, cols, rows);
        let w_handle =
            st.get_or_pack_weight_bo(w_kn_f16, cols, rows, k_pad, n_pad, w_bytes, w_key)?;

        let mut out = vec![0.0f32; batch * rows];
        let mut m_off = 0usize;
        while m_off < batch {
            let m_cur = (batch - m_off).min(max_chunk_rows);
            let m_pad = m_cur.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
            let rounds = (m_pad / BFP16_ROUND_ROWS) as u32;
            let x_bytes = bfp16_x_bytes(m_pad, k_pad);
            let y_bytes = m_pad * n_pad * 2;
            st.bo_x.ensure(&fns, ctx, grp_x, x_bytes)?;
            st.bo_y.ensure(&fns, ctx, grp_y, y_bytes)?;

            let x_slice = unsafe { core::slice::from_raw_parts_mut(st.bo_x.ptr, x_bytes) };
            pack_x_bfp16_from_f32(
                x_slice,
                &x_f32[m_off * cols..(m_off + m_cur) * cols],
                m_cur,
                cols,
                m_pad,
                k_pad,
            );
            let rc_x = unsafe { (fns.bo_sync)(st.bo_x.handle, 1) };
            if rc_x != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 X sync_to_device failed ({rc_x})"
                )));
            }

            let key = Self::shape_key(rounds, kc, nb, ldy);
            let (instr_ptr, instr_len) = {
                let instr = match st.instr_cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?)
                    }
                };
                (instr.as_ptr(), instr.len())
            };
            let rc = unsafe {
                (fns.run_gemm)(
                    ctx,
                    key,
                    instr_ptr,
                    instr_len,
                    st.bo_y.handle,
                    st.bo_x.handle,
                    w_handle,
                    10_000,
                )
            };
            if rc != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 dubu_xrt_run_gemm([{m_cur}x{cols}x{rows}]) failed ({rc})"
                )));
            }
            let rc_y1 = unsafe { (fns.bo_sync)(st.bo_y.handle, 0) };
            if rc_y1 != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 Y sync_from_device failed ({rc_y1})"
                )));
            }
            let y_bf16 =
                unsafe { core::slice::from_raw_parts(st.bo_y.ptr as *const u16, m_pad * n_pad) };
            for r in 0..m_cur {
                let src_row = &y_bf16[r * n_pad..r * n_pad + rows];
                let dst_row = &mut out[(m_off + r) * rows..(m_off + r + 1) * rows];
                for (d, &b) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d = bf16_to_f32(b);
                }
            }
            m_off += m_cur;
        }
        Ok(out)
    }

    /// Zero-copy GPU-buffer XDNA 2 GEMM path using HIP `dma-buf` import (preferred),
    /// `hipHostRegister(MAPPED)` fallback, or persistent coherent `hipHostMalloc` staging so
    /// the GPU packs `x -> bfp16ebs8` and unpacks `bo_y -> out` across single or multi-chunk
    /// batches with zero host `read_f32`/`create_f32` round-trips.
    #[cfg(feature = "hip")]
    #[allow(clippy::too_many_arguments)]
    pub fn try_exec_hip_buffers(
        &self,
        dev: &dubu_kernels::kernels::Device,
        x: &dubu_kernels::kernels::GpuBuffer,
        out: &dubu_kernels::kernels::GpuBuffer,
        w_kn_f16: &[u16],
        batch: usize,
        cols: usize,
        rows: usize,
    ) -> Result<bool> {
        use dubu_kernels::kernels::hiprtc::{
            ffi, try_xdna_pack_x_f32_to_bfp16ebs8_offset, try_xdna_unpack_y_bf16_to_f32_offset,
        };
        if batch == 0 || cols == 0 || rows == 0 || dev.profile.backend_name != "rocm-hip" {
            return Ok(false);
        }
        let (Some(x_elems), Some(out_elems), Some(w_elems)) = (
            batch.checked_mul(cols),
            batch.checked_mul(rows),
            cols.checked_mul(rows),
        ) else {
            return Ok(false);
        };
        if x.dtype != DType::F32
            || out.dtype != DType::F32
            || x.len < x_elems
            || out.len < out_elems
            || w_kn_f16.len() != w_elems
        {
            return Ok(false);
        }
        let k_pad = super::super::bfp16_k_pad(cols);
        let n_pad = rows.div_ceil(1024) * 1024;
        let kc = (k_pad / 128) as u32;
        let nb = (n_pad / 1024) as u32;
        let ldy = n_pad as u32;
        let max_chunk_rows = super::super::bfp16_max_chunk_rows(k_pad);
        let Some(api) = ffi::get_api() else {
            return Ok(false);
        };
        let chunk_m_pad = super::super::bfp16_chunk_m_pad(batch, max_chunk_rows);
        let x_bytes = bfp16_x_bytes(chunk_m_pad, k_pad);
        let y_bytes = chunk_m_pad * n_pad * 2;
        let w_bytes = bfp16_w_bytes(n_pad, k_pad);
        let w_key = Self::weight_key(w_kn_f16, cols, rows);

        let mut st = self
            .state
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
        let fns = Arc::clone(&st.fns);
        let ctx = st.ctx;
        let (grp_x, grp_y) = (st.grp_x, st.grp_y);

        st.bo_x.ensure(&fns, ctx, grp_x, x_bytes)?;
        st.bo_y.ensure(&fns, ctx, grp_y, y_bytes)?;

        let Some((x_dptr, x_kind, x_stage_ptr)) = st.bo_x.ensure_hip_mapped(api, &fns, x_bytes)
        else {
            return Ok(false);
        };
        let Some((y_dptr, y_kind, y_stage_ptr)) = st.bo_y.ensure_hip_mapped(api, &fns, y_bytes)
        else {
            return Ok(false);
        };
        let interop_mode = match (x_kind, y_kind) {
            (super::super::MappedBoKind::DmaBuf, super::super::MappedBoKind::DmaBuf) => "dmabuf",
            (
                super::super::MappedBoKind::HostRegister,
                super::super::MappedBoKind::HostRegister,
            ) => "host_register",
            (
                super::super::MappedBoKind::PinnedHipStage,
                super::super::MappedBoKind::PinnedHipStage,
            ) => "hip_pinned_stage",
            _ => "mixed",
        };
        if !self.interop_logged.swap(true, Ordering::AcqRel) {
            tracing::info!(
                mode = interop_mode,
                x_bytes,
                y_bytes,
                "XDNA2 HIP zero-copy interop active"
            );
            if npu_profile_enabled() {
                eprintln!(
                    "[dubu-npu-profile] xdna2 interop_mode={interop_mode} x_bytes={x_bytes} y_bytes={y_bytes}"
                );
            }
        }

        let check_outliers = Self::outlier_guard_enabled();
        if check_outliers && !st.outlier_stats_init_attempted {
            st.outlier_stats_init_attempted = true;
            st.outlier_stats = PersistentOutlierStats::try_new(api);
        }

        // Default to GPU-side `16_xdna_bfp16.hip` packing (beats D2H+CPU pack by 2.07-2.50x
        // on gpu02 at M=256); keep CPU AVX-512F direct pack available via DUBU_XDNA_CPU_PACK=1.
        let cpu_pack_opt_in = std::env::var_os("DUBU_XDNA_CPU_PACK").is_some_and(|v| v == "1");
        let cpu_x_direct = cpu_pack_opt_in
            && x_kind == super::super::MappedBoKind::PinnedHipStage
            && x_stage_ptr.is_some();
        let mut host_x_storage: Vec<f32> = Vec::new();
        if cpu_x_direct {
            host_x_storage.resize(batch * cols, 0.0);
            let dst_bytes = unsafe {
                core::slice::from_raw_parts_mut(
                    host_x_storage.as_mut_ptr().cast::<u8>(),
                    host_x_storage.len() * core::mem::size_of::<f32>(),
                )
            };
            if dev.read_bytes_into_slice(x, dst_bytes).is_err() {
                return Ok(false);
            }
        }

        let mut w_handle: Option<*mut c_void> = None;
        let mut total_pack_us = 0u64;
        let mut total_copy_in_us = 0u64;
        let mut total_exec_us = 0u64;
        let mut total_copy_out_us = 0u64;
        let mut total_unpack_us = 0u64;
        let mut chunks = 0u64;

        let mut m0 = 0usize;
        while m0 < batch {
            let cm = (batch - m0).min(max_chunk_rows);
            let cm_pad = cm.div_ceil(BFP16_ROUND_ROWS) * BFP16_ROUND_ROWS;
            let rounds = (cm_pad / BFP16_ROUND_ROWS) as u32;
            let chunk_x_bytes = bfp16_x_bytes(cm_pad, k_pad);
            let chunk_y_bytes = cm_pad * n_pad * 2;

            let (packed, outlier_rejected) = if cpu_x_direct {
                if st.bo_x.ptr.is_null() || st.bo_x.cap < chunk_x_bytes {
                    return Ok(false);
                }
                let t_pack = std::time::Instant::now();
                let chunk_x = &host_x_storage[m0 * cols..(m0 + cm) * cols];
                // SAFETY: checked `!st.bo_x.ptr.is_null() && st.bo_x.cap >= chunk_x_bytes`
                // under exclusive `state` mutex.
                let dst = unsafe { core::slice::from_raw_parts_mut(st.bo_x.ptr, chunk_x_bytes) };
                let mut local_stats = [0u32; 4];
                super::super::pack_x_bfp16_from_f32_with_stats(
                    dst,
                    chunk_x,
                    cm,
                    cols,
                    cm_pad,
                    k_pad,
                    check_outliers.then_some(&mut local_stats),
                );
                std::sync::atomic::fence(Ordering::Release);
                total_pack_us += t_pack.elapsed().as_micros() as u64;
                let rejected = check_outliers && super::super::outlier_stats_rejected(local_stats);
                (true, rejected)
            } else {
                let stats_dptr = if check_outliers {
                    if let Some(stats) = st.outlier_stats.as_mut() {
                        stats.reset();
                        stats.dev_ptr as usize
                    } else {
                        0
                    }
                } else {
                    0
                };
                let t_pack = std::time::Instant::now();
                let packed = try_xdna_pack_x_f32_to_bfp16ebs8_offset(
                    dev,
                    x,
                    x_dptr as usize,
                    cm,
                    cols,
                    cm_pad,
                    k_pad,
                    stats_dptr,
                    m0,
                );
                total_pack_us += t_pack.elapsed().as_micros() as u64;
                let rejected = packed
                    && stats_dptr != 0
                    && st
                        .outlier_stats
                        .as_ref()
                        .is_some_and(|stats| super::super::outlier_stats_rejected(stats.read()));
                (packed, rejected)
            };
            if !packed || outlier_rejected {
                if outlier_rejected {
                    return Err(NpuError::ExecutionFailed(if cpu_x_direct {
                        "XDNA2 zero-copy bfp16ebs8 CPU outlier guard triggered".into()
                    } else {
                        "XDNA2 zero-copy bfp16ebs8 GPU outlier guard triggered".into()
                    }));
                }
                return Ok(false);
            }

            if !cpu_x_direct
                && x_kind == super::super::MappedBoKind::PinnedHipStage
                && let Some(stage_ptr) = x_stage_ptr
            {
                let t_copy_in = std::time::Instant::now();
                unsafe {
                    core::ptr::copy_nonoverlapping(stage_ptr, st.bo_x.ptr, chunk_x_bytes);
                }
                total_copy_in_us += t_copy_in.elapsed().as_micros() as u64;
            }

            // Lazily resolve packed W BO after chunk 0 passes outlier guard (cached across chunks).
            let cur_w_handle = if let Some(h) = w_handle {
                h
            } else {
                let Ok(h) =
                    st.get_or_pack_weight_bo(w_kn_f16, cols, rows, k_pad, n_pad, w_bytes, w_key)
                else {
                    return Ok(false);
                };
                w_handle = Some(h);
                h
            };

            let t_exec = std::time::Instant::now();
            let rc_x = unsafe { (fns.bo_sync)(st.bo_x.handle, 1) };
            if rc_x != 0 {
                return Ok(false);
            }
            let key = Self::shape_key(rounds, kc, nb, ldy);
            let (instr_ptr, instr_len) = {
                let instr = match st.instr_cache.entry(key) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?)
                    }
                };
                (instr.as_ptr(), instr.len())
            };
            let rc = unsafe {
                (fns.run_gemm)(
                    ctx,
                    key,
                    instr_ptr,
                    instr_len,
                    st.bo_y.handle,
                    st.bo_x.handle,
                    cur_w_handle,
                    10_000,
                )
            };
            let rc_y = if rc == 0 {
                unsafe { (fns.bo_sync)(st.bo_y.handle, 0) }
            } else {
                rc
            };
            total_exec_us += t_exec.elapsed().as_micros() as u64;
            if rc != 0 || rc_y != 0 {
                return Ok(false);
            }

            if y_kind == super::super::MappedBoKind::PinnedHipStage
                && let Some(stage_ptr) = y_stage_ptr
            {
                let t_copy_out = std::time::Instant::now();
                unsafe {
                    core::ptr::copy_nonoverlapping(st.bo_y.ptr, stage_ptr, chunk_y_bytes);
                }
                std::sync::atomic::fence(Ordering::Release);
                total_copy_out_us += t_copy_out.elapsed().as_micros() as u64;
            }

            let t_unpack = std::time::Instant::now();
            let unpacked = try_xdna_unpack_y_bf16_to_f32_offset(
                dev,
                y_dptr as usize,
                out,
                cm,
                rows,
                n_pad,
                m0,
            );
            total_unpack_us += t_unpack.elapsed().as_micros() as u64;
            if !unpacked {
                return Ok(false);
            }

            chunks += 1;
            m0 += cm;
        }

        let pack_total_us = total_pack_us + total_copy_in_us;
        let unpack_total_us = total_copy_out_us + total_unpack_us;
        self.zero_copy_ops.fetch_add(1, Ordering::Relaxed);
        self.pack_us.fetch_add(pack_total_us, Ordering::Relaxed);
        self.exec_us.fetch_add(total_exec_us, Ordering::Relaxed);
        self.unpack_us.fetch_add(unpack_total_us, Ordering::Relaxed);
        if npu_profile_enabled() {
            eprintln!(
                "[dubu-npu-profile] xdna2 mode={interop_mode} [{batch}x{cols}x{rows}] chunks={chunks} pack={total_pack_us}us copy_in={total_copy_in_us}us exec={total_exec_us}us copy_out={total_copy_out_us}us unpack={total_unpack_us}us total={}us",
                pack_total_us + total_exec_us + unpack_total_us
            );
        }
        Ok(true)
    }

    /// Time raw warm kernel launches with pre-packed BOs (used by live calibration / bench).
    pub fn bench_prepacked_bfp16(
        &self,
        m_pad: usize,
        k_pad: usize,
        n_pad: usize,
        iters: usize,
    ) -> Result<(f64, f64)> {
        let rounds = (m_pad / BFP16_ROUND_ROWS) as u32;
        let kc = (k_pad / 128) as u32;
        let nb = (n_pad / 1024) as u32;
        let ldy = n_pad as u32;
        let instr = gen_bfp16_gemm_seq(rounds, kc, nb, ldy)?;
        let key = Self::shape_key(rounds, kc, nb, ldy);
        let mut st = self
            .state
            .lock()
            .map_err(|_| NpuError::ExecutionFailed("XRT executor mutex poisoned".into()))?;
        let fns = Arc::clone(&st.fns);
        let ctx = st.ctx;
        let (gw, gx, gy) = (st.grp_w, st.grp_x, st.grp_y);
        st.bo_x.ensure(&fns, ctx, gx, bfp16_x_bytes(m_pad, k_pad))?;
        st.bo_w.ensure(&fns, ctx, gw, bfp16_w_bytes(n_pad, k_pad))?;
        st.bo_y.ensure(&fns, ctx, gy, m_pad * n_pad * 2)?;
        unsafe {
            (fns.bo_sync)(st.bo_x.handle, 1);
            (fns.bo_sync)(st.bo_w.handle, 1);
            (fns.bo_sync)(st.bo_y.handle, 1);
        }
        // Warmup (compiles/caches ELF inside bridge)
        let rc0 = unsafe {
            (fns.run_gemm)(
                ctx,
                key,
                instr.as_ptr(),
                instr.len(),
                st.bo_y.handle,
                st.bo_x.handle,
                st.bo_w.handle,
                10_000,
            )
        };
        if rc0 != 0 {
            return Err(NpuError::ExecutionFailed(format!(
                "XDNA2 warmup run failed ({rc0})"
            )));
        }
        let mut samples_us = Vec::with_capacity(iters.max(1));
        for _ in 0..iters.max(1) {
            let t0 = std::time::Instant::now();
            let rc = unsafe {
                (fns.run_gemm)(
                    ctx,
                    key,
                    instr.as_ptr(),
                    instr.len(),
                    st.bo_y.handle,
                    st.bo_x.handle,
                    st.bo_w.handle,
                    10_000,
                )
            };
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            if rc != 0 {
                return Err(NpuError::ExecutionFailed(format!(
                    "XDNA2 bench run failed ({rc})"
                )));
            }
            samples_us.push(dt);
        }
        samples_us.sort_by(f64::total_cmp);
        let med_us = samples_us[samples_us.len() / 2];
        let tflops = 2.0 * (m_pad as f64) * (n_pad as f64) * (k_pad as f64) / (med_us * 1e6);
        Ok((med_us, tflops))
    }
}
