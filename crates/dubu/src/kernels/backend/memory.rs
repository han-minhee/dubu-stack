use super::*;
impl Device {
    pub fn create_f32(&self, data: &[f32]) -> GpuBuffer {
        let handle = self.client.create_from_slice(f32::as_bytes(data));
        GpuBuffer {
            handle,
            len: data.len(),
            dtype: DType::F32,
        }
    }

    pub(crate) fn iq_tables(&self) -> &GpuBuffer {
        self.iq_tables.get_or_init(|| {
            // Four magnitudes per IQ3 index and one signed byte per IQ4 index.
            let mut words = crate::core::quant::IQ3_GRID.to_vec();
            words.extend(crate::core::quant::IQ4_VALUES.map(|v| v as u8 as u32));
            self.create_u32(&words)
        })
    }

    pub fn create_u32(&self, data: &[u32]) -> GpuBuffer {
        let handle = self.client.create_from_slice(u32::as_bytes(data));
        GpuBuffer {
            handle,
            len: data.len(),
            dtype: DType::F32, // word buffer
        }
    }

    pub fn create_u32_from_vec_u8(&self, mut data: Vec<u8>) -> GpuBuffer {
        let pad = (4 - (data.len() % 4)) % 4;
        if pad > 0 {
            data.resize(data.len() + pad, 0);
        }
        let len = data.len() / 4;
        let handle = self
            .client
            .create(cubecl::bytes::Bytes::from_bytes_vec(data));
        GpuBuffer {
            handle,
            len,
            dtype: DType::F32,
        }
    }

    pub fn with_persistent_allocations<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        self.client.memory_persistent_allocation((), |_| f())
    }

    pub fn create_u32_from_bytes(&self, bytes: &[u8]) -> GpuBuffer {
        let pad = (4 - (bytes.len() % 4)) % 4;
        if pad == 0 {
            #[cfg(all(feature = "hip", target_os = "linux"))]
            if bytes.len() >= (16 << 20) {
                let buf = self.empty_u32(bytes.len() / 4);
                if crate::kernels::hiprtc::try_write_bytes_from_slice(self, &buf, bytes) {
                    return buf;
                }
            }
            let handle = self.client.create_from_slice(bytes);
            GpuBuffer {
                handle,
                len: bytes.len() / 4,
                dtype: DType::F32,
            }
        } else {
            let mut buf = Vec::with_capacity(bytes.len() + pad);
            buf.extend_from_slice(bytes);
            buf.resize(bytes.len() + pad, 0);
            let handle = self.client.create_from_slice(&buf);
            GpuBuffer {
                handle,
                len: buf.len() / 4,
                dtype: DType::F32,
            }
        }
    }

    pub fn empty_f32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let handle = self.client.empty(alloc_len * size_of::<f32>());
        GpuBuffer {
            handle,
            len: alloc_len,
            dtype: DType::F32,
        }
    }

    pub fn zeros_f32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let zeros = vec![0.0f32; alloc_len];
        self.create_f32(&zeros)
    }

    pub fn empty_u32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let handle = self.client.empty(alloc_len * size_of::<u32>());
        GpuBuffer {
            handle,
            len: alloc_len,
            dtype: DType::F32,
        }
    }

    pub fn zeros_u32(&self, len: usize) -> GpuBuffer {
        let alloc_len = len.max(1);
        let zeros = vec![0u32; alloc_len];
        self.create_u32(&zeros)
    }

    /// Write bytes in place when the caller has already synchronized the GPU queue.
    pub fn write_bytes_after_sync(&self, buf: &GpuBuffer, bytes: &[u8]) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_write_bytes_from_slice_nosync(self, buf, bytes) {
            return;
        }
        self.write_bytes(buf, bytes);
    }

    /// Write bytes in place into an existing GPU allocation (zero GPU memory allocation).
    pub fn write_bytes(&self, buf: &GpuBuffer, bytes: &[u8]) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_write_bytes_from_slice(self, buf, bytes) {
            return;
        }
        let pad = (4 - (bytes.len() % 4)) % 4;
        if pad == 0 {
            self.client.write(
                &buf.handle,
                cubecl::bytes::Bytes::from_bytes_vec(bytes.to_vec()),
            );
        } else {
            let mut padded = Vec::with_capacity(bytes.len() + pad);
            padded.extend_from_slice(bytes);
            padded.resize(bytes.len() + pad, 0);
            self.client
                .write(&buf.handle, cubecl::bytes::Bytes::from_bytes_vec(padded));
        }
    }

    /// Write `u32` words in place into an existing GPU allocation (zero GPU memory allocation).
    pub fn write_u32(&self, buf: &GpuBuffer, data: &[u32]) {
        self.client.write(
            &buf.handle,
            cubecl::bytes::Bytes::from_bytes_vec(u32::as_bytes(data).to_vec()),
        );
    }

    pub fn read_f32(&self, buf: &GpuBuffer) -> Result<Vec<f32>> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(f32::from_bytes(&bytes)[..buf.len].to_vec())
    }

    pub fn read_u32(&self, buf: &GpuBuffer) -> Result<Vec<u32>> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(u32::from_bytes(&bytes)[..buf.len].to_vec())
    }

    pub fn read_bytes(&self, buf: &GpuBuffer) -> Result<cubecl::bytes::Bytes> {
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(bytes)
    }

    pub fn read_bytes_into(
        &self,
        buf: &GpuBuffer,
        n_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if n_bytes > 0 {
            if out.len() < n_bytes {
                out.resize(n_bytes, 0);
            }
            if crate::kernels::hiprtc::try_read_bytes_into_slice(self, buf, &mut out[..n_bytes]) {
                out.truncate(n_bytes);
                self.hal_progress.mark_all_completed_up_to_submitted();
                return Ok(());
            }
        }
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        let copy_len = n_bytes.min(bytes.len());
        out.clear();
        out.extend_from_slice(&bytes[..copy_len]);
        Ok(())
    }

    /// Zero-allocation read into caller-provided slice (uses direct HIP memcpy on Linux HIP).
    pub fn read_bytes_into_slice(&self, buf: &GpuBuffer, dst: &mut [u8]) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if crate::kernels::hiprtc::try_read_bytes_into_slice(self, buf, dst) {
            self.hal_progress.mark_all_completed_up_to_submitted();
            return Ok(());
        }
        let bytes = self
            .client
            .read_one(buf.handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        let copy_len = dst.len().min(bytes.len());
        dst[..copy_len].copy_from_slice(&bytes[..copy_len]);
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        let _ = self
            .client
            .read_one(self.sync_handle.clone())
            .map_err(|e| KernelError::Server(format!("{e:?}")))?;
        self.hal_progress.mark_all_completed_up_to_submitted();
        Ok(())
    }

    /// Grow-only reusable scratch buffer for sequential HIPRTC kernels on the FIFO stream.
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn hiprtc_scratch_handle(&self, bytes: usize) -> Handle {
        let aligned = bytes.max(4096).next_multiple_of(4096);
        if !self.recipe_reusable_hiprtc_scratch() {
            return self.client.empty(aligned);
        }
        let mut guard = self
            .hiprtc_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if let Some((ref handle, cap)) = *guard
            && cap >= aligned
        {
            return handle.clone();
        }
        let handle = self.client.empty(aligned);
        *guard = Some((handle.clone(), aligned));
        handle
    }

    /// Release unused pooled device and host-staging memory, and trim dirty macOS malloc pages.
    pub fn memory_cleanup(&self) {
        *self
            .hiprtc_scratch
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = None;
        let _ = self.client.memory_cleanup();
        #[cfg(target_os = "macos")]
        unsafe {
            unsafe extern "C" {
                fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
            }
            let _ = malloc_zone_pressure_relief(core::ptr::null_mut(), 0);
        }
    }

    /// Shared monotonic timeline progress tracker for this device's queues.
    pub fn hal_progress(&self) -> &Arc<CubeclHalProgress> {
        &self.hal_progress
    }

    /// Construct a `dubu-hal` [`CubeclHalDevice`] bound to `node_id`.
    pub fn hal_device(&self, node_id: ComputeNodeId) -> CubeclHalDevice {
        CubeclHalDevice::new(node_id, Arc::clone(&self.hal_progress))
    }

    /// Open a command submission queue facade for `kind`.
    pub fn queue(&self, kind: QueueKind) -> CubeclQueue {
        CubeclQueue::new(self.clone(), kind, Arc::clone(&self.hal_progress))
    }

    /// Discover the host [`ResourceGraph`] and enrich it with this device's alias/VRAM topology.
    pub fn resource_graph(&self) -> ResourceGraph {
        let mut graph = crate::topo::discover_host_graph();
        let _ = self
            .profile
            .enrich_resource_graph(&mut graph, self.max_alloc_bytes);
        graph
    }

    /// Stage `bytes` into a reusable, monotonically-grown GPU staging slot (0..15).
    /// Replaced handles stay pinned in a two-phase retire queue until their last-use fence passes.
    pub fn stage_u32_bytes(&self, slot: usize, bytes: &[u8]) -> GpuBuffer {
        let padded_len = bytes.len().next_multiple_of(4).max(4);
        let write_fence = self.hal_progress.advance_submitted(TRANSFER_H2D_QUEUE);
        let mut pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        let _ = pool.retired.reclaim(self.hal_progress.as_ref());
        if slot >= pool.slots.len() {
            pool.slots.resize_with(slot + 1, || None);
        }
        let need_alloc = match &pool.slots[slot] {
            Some(entry) => entry.cap < padded_len,
            None => true,
        };
        if need_alloc {
            let mut new_cap = padded_len.next_multiple_of(1024 * 1024).max(padded_len);
            if self.max_alloc_bytes > 0 && (padded_len as u64) <= self.max_alloc_bytes {
                new_cap = new_cap.min(self.max_alloc_bytes as usize);
            }
            let handle = self.client.empty(new_cap);
            let next_gen = pool.slots[slot]
                .as_ref()
                .map_or(1, |prev| prev.generation.wrapping_add(1));
            if let Some(prev) = pool.slots[slot].replace(FencedStagingSlot {
                handle,
                cap: new_cap,
                last_use_fence: write_fence,
                generation: next_gen,
            }) {
                pool.retired.push_retired(prev.handle, prev.last_use_fence);
            }
        } else if let Some(entry) = pool.slots[slot].as_mut() {
            entry.last_use_fence = write_fence;
            entry.generation = entry.generation.wrapping_add(1);
        }
        let entry = pool.slots[slot]
            .as_ref()
            .expect("staging slot just populated");
        let handle = if entry.cap > padded_len {
            entry
                .handle
                .clone()
                .offset_end((entry.cap - padded_len) as u64)
        } else {
            entry.handle.clone()
        };
        drop(pool);

        let mut buf = Vec::with_capacity(padded_len);
        buf.extend_from_slice(bytes);
        if buf.len() < padded_len {
            buf.resize(padded_len, 0);
        }
        self.client
            .write(&handle, cubecl::bytes::Bytes::from_bytes_vec(buf));
        self.staging_bytes_written
            .fetch_add(padded_len as u64, Ordering::Relaxed);
        GpuBuffer {
            handle,
            len: padded_len / 4,
            dtype: DType::F32,
        }
    }

    /// Reclaim retired staging handles whose last-use fence has completed.
    pub fn reclaim_retired_staging(&self) -> usize {
        let mut pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.retired.reclaim(self.hal_progress.as_ref())
    }

    /// Number of replaced staging handles currently awaiting fence completion.
    pub fn retired_staging_count(&self) -> usize {
        let pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.retired.len()
    }

    /// Total bytes written through reusable staging slots.
    pub fn staging_bytes_written(&self) -> u64 {
        self.staging_bytes_written.load(Ordering::Relaxed)
    }

    /// Total GPU capacity currently held in the reusable staging pool.
    pub fn staging_pool_bytes(&self) -> u64 {
        let pool = self
            .staging_pool
            .lock()
            .expect("staging pool mutex poisoned");
        pool.slots
            .iter()
            .filter_map(|s| s.as_ref().map(|entry| entry.cap as u64))
            .sum()
    }

    /// Begin a scoped GPU weight reservation budget (`None` = unlimited).
    pub fn begin_weight_budget(&self, cap_bytes: Option<u64>) -> GpuWeightBudgetGuard {
        self.reset_weight_budget_counters();
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock()
            && let Some(prev) = guard.take()
            && let Ok(mut ledger) = prev.ledger.lock()
        {
            for receipt in prev.receipts {
                ledger.release(receipt);
            }
        }
        self.weight_budget
            .cap_bytes
            .store(cap_bytes.unwrap_or(u64::MAX), Ordering::SeqCst);
        GpuWeightBudgetGuard {
            state: Arc::clone(&self.weight_budget),
        }
    }

    /// Begin a scoped GPU weight reservation budget backed atomically by a [`BudgetLedger`].
    pub fn begin_ledger_weight_budget(
        &self,
        ledger: Arc<Mutex<BudgetLedger>>,
        gpu_domain: AllocDomainId,
    ) -> GpuWeightBudgetGuard {
        self.reset_weight_budget_counters();
        self.weight_budget
            .cap_bytes
            .store(u64::MAX, Ordering::SeqCst);
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock() {
            if let Some(prev) = guard.take()
                && let Ok(mut prev_ledger) = prev.ledger.lock()
            {
                for receipt in prev.receipts {
                    prev_ledger.release(receipt);
                }
            }
            *guard = Some(LedgerWeightHook {
                ledger,
                domain: gpu_domain,
                receipts: Vec::new(),
            });
        }
        GpuWeightBudgetGuard {
            state: Arc::clone(&self.weight_budget),
        }
    }

    fn reset_weight_budget_counters(&self) {
        self.weight_budget
            .allocated_gpu_bytes
            .store(0, Ordering::SeqCst);
        self.weight_budget
            .host_spilled_bytes
            .store(0, Ordering::SeqCst);
        self.weight_budget
            .spilled_tensor_count
            .store(0, Ordering::SeqCst);
    }

    /// Atomically reserve `bytes` against the active GPU weight budget; returns `false` if over cap.
    pub fn try_reserve_gpu_weight_bytes(&self, bytes: u64) -> bool {
        if let Ok(mut guard) = self.weight_budget.ledger_hook.lock()
            && let Some(hook) = guard.as_mut()
        {
            let Ok(mut ledger) = hook.ledger.lock() else {
                return false;
            };
            let phys_id = PhysicalAllocId(
                self.weight_budget
                    .next_phys_id
                    .fetch_add(1, Ordering::Relaxed),
            );
            let txn = ReservationTxn::new().push(ReservationOp::AllocatePhysical {
                phys_id,
                domain: hook.domain,
                bytes,
                kind: AllocationKind::Weight,
            });
            return match ledger.try_reserve(&txn) {
                Ok(receipt) => {
                    hook.receipts.push(receipt);
                    self.weight_budget
                        .allocated_gpu_bytes
                        .fetch_add(bytes, Ordering::Relaxed);
                    true
                }
                Err(_) => false,
            };
        }
        let cap = self.weight_budget.cap_bytes.load(Ordering::Relaxed);
        if cap == u64::MAX {
            self.weight_budget
                .allocated_gpu_bytes
                .fetch_add(bytes, Ordering::Relaxed);
            return true;
        }
        let mut cur = self
            .weight_budget
            .allocated_gpu_bytes
            .load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(bytes) {
                Some(n) if n <= cap => n,
                _ => return false,
            };
            match self
                .weight_budget
                .allocated_gpu_bytes
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Record bytes spilled to Host RAM outside the GPU weight budget.
    pub fn record_host_spilled_bytes(&self, bytes: u64) {
        self.weight_budget
            .host_spilled_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        self.weight_budget
            .spilled_tensor_count
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Optimal 1D cube size bounded by hardware `max_units_per_cube`.
    pub fn cube_dim_1d(&self, desired: u32) -> u32 {
        desired
            .min(self.max_units_per_cube)
            .max(self.profile.plane_dim)
    }
}
