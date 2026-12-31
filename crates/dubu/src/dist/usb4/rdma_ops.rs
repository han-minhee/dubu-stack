use super::*;

impl Usb4Inner {
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn exchange_peer_mr_no_refill(&self, nbytes: usize) -> Result<usize> {
        self.exchange_peer_mr_at_offset(0, nbytes)
    }

    /// Exchange `send_mr[send_off..send_off + nbytes]` into the peer's next ping-pong `recv_mr`
    /// slot without refilling standing recvs yet (enables overlapped GPU epilogue or Async Tile-TP).
    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn exchange_peer_mr_at_offset(
        &self,
        send_off: usize,
        nbytes: usize,
    ) -> Result<usize> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_mr_at_offset requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            return Ok(0);
        }
        let peer_rank = 1 - self.rank;
        let p = self.peer(peer_rank)?;
        let half_cap = self.tp2_half_cap;
        if send_off.saturating_add(nbytes) > self.send_mr.len() || nbytes > half_cap {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_mr_at_offset off={send_off} len={nbytes} exceeds MR send={} half_recv={half_cap}",
                self.send_mr.len()
            )));
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.next_pingpong_offset(half_cap);
        let t0 = Instant::now();
        let wr_send = self.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.send_mr,
            send_off..send_off + nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Self::poll_send_and_recv(p, Duration::from_secs(600))?;
        self.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        Ok(remote_off)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    #[inline]
    pub(crate) fn finish_imm_recv_refill(&self) -> Result<()> {
        if self.world_size != 2 {
            return Ok(());
        }
        let p = self.peer(1 - self.rank)?;
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let rem = decrement_posted_imm_recv(&p.posted_imm_recvs)?;
        if rem > self.standing_imm_refill_at {
            return Ok(());
        }
        self.refill_standing_imm_recvs(p, false)
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn send_mr_raw(&self, dst_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        if nbytes > self.send_mr.len() {
            return Err(DistError::Unsupported(format!(
                "send_mr_raw len {nbytes} exceeds send_mr {}",
                self.send_mr.len()
            )));
        }
        let t0 = Instant::now();
        let p = self.peer(dst_rank)?;
        let wr = self.alloc_wr();
        p.qp.post_send(wr, &self.send_mr, 0..nbytes, tag)
            .map_err(map_rdma_err)?;
        Self::poll_one_blocking(p, true, Some(Duration::from_secs(300)), "usb4 send_mr_raw")?;
        self.stats
            .record(false, nbytes as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    #[cfg_attr(not(all(feature = "hip", target_os = "linux")), allow(dead_code))]
    pub(crate) fn recv_mr_raw(&self, src_rank: usize, tag: u64, nbytes: usize) -> Result<()> {
        if nbytes == 0 {
            return Ok(());
        }
        if tag == 0 {
            return Err(DistError::Unsupported(
                "recv_mr_raw requires non-zero tag".into(),
            ));
        }
        let _op = self
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        if nbytes > self.recv_mr.len() {
            return Err(DistError::Unsupported(format!(
                "recv_mr_raw len {nbytes} exceeds recv_mr {}",
                self.recv_mr.len()
            )));
        }
        let t0 = Instant::now();
        let p = self.peer(src_rank)?;
        let wr = self.alloc_wr();
        p.qp.post_standing_recv(wr, &self.recv_mr, 0..nbytes, tag)
            .map_err(map_rdma_err)?;
        Self::poll_one_blocking(
            p,
            false,
            Some(Duration::from_secs(3600)),
            "usb4 recv_mr_raw",
        )?;
        self.stats
            .record(false, 0, nbytes as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    #[inline]
    pub(super) fn consume_and_refill_imm_recv(&self, p: &PeerRdma) -> Result<()> {
        let rem = decrement_posted_imm_recv(&p.posted_imm_recvs)?;
        if rem <= self.standing_imm_refill_at {
            self.refill_standing_imm_recvs(p, false)?;
        }
        Ok(())
    }

    pub(super) fn refill_standing_imm_recvs(&self, p: &PeerRdma, initial: bool) -> Result<()> {
        let mut posted = p.posted_imm_recvs.load(Ordering::Relaxed);
        while posted < self.standing_imm_recvs {
            let wr = self.alloc_wr();
            match p.qp.post_standing_recv(wr, &self.recv_mr, 0..0, 0) {
                Ok(()) => posted += 1,
                Err(usb4_rdma_core::Error::Exhausted) if !initial || posted > 0 => break,
                Err(err) => return Err(map_rdma_err(err)),
            }
        }
        p.posted_imm_recvs.store(posted, Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    pub(super) fn alloc_wr(&self) -> u64 {
        self.next_wr_id.fetch_add(1, Ordering::Relaxed)
    }

    #[inline]
    pub(super) fn next_pingpong_offset(&self, half_cap: usize) -> usize {
        let slot = (self.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        slot * half_cap
    }

    #[inline]
    pub(super) fn peer(&self, r: usize) -> Result<&PeerRdma> {
        self.peers
            .get(r)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| DistError::InvalidArg(format!("no usb4 peer rank {r}")))
    }

    #[allow(clippy::mut_from_ref)]
    pub(super) fn send_mr_slice_mut(&self, len: usize) -> Result<&mut [u8]> {
        if len > self.send_mr.len() {
            return Err(DistError::InvalidArg(format!(
                "send len {len} exceeds send_mr {}",
                self.send_mr.len()
            )));
        }
        let ptr = self
            .send_mr
            .as_mut_ptr()
            .ok_or_else(|| DistError::Protocol("send_mr not writable".into()))?;
        // SAFETY: `send_mr` is exclusively owned for synchronous collective/send packing
        // before posting RDMA and `len <= self.send_mr.len()`.
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
    }

    pub(super) fn recv_mr_slice(&self, offset: usize, len: usize) -> Result<&[u8]> {
        if offset.saturating_add(len) > self.recv_mr.len() {
            return Err(DistError::InvalidArg("recv_mr slice out of bounds".into()));
        }
        let ptr = self.recv_mr.as_ptr();
        // SAFETY: `recv_mr` has completed inbound RDMA write / recv before reading.
        Ok(unsafe { std::slice::from_raw_parts(ptr.add(offset), len) })
    }

    pub(super) fn poll_send_and_recv(
        p: &PeerRdma,
        timeout: Duration,
    ) -> Result<(WorkCompletion, WorkCompletion)> {
        let spin_budget = resolve_spin_budget();
        let mut s_done: Option<WorkCompletion> = p.pop_overflow_send();
        let mut r_done: Option<WorkCompletion> = p.pop_overflow_recv();
        if let (Some(sw), Some(rw)) = (s_done, r_done) {
            return Ok((
                check_wc(sw, "rdma_write_imm send")?,
                check_wc(rw, "rdma_write_imm recv")?,
            ));
        }
        let start = Instant::now();
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];

        loop {
            let n = p.cq.poll(&mut batch).map_err(map_rdma_err)?;
            for wc in batch.iter().copied().take(n) {
                if is_send_opcode(wc.opcode) {
                    if s_done.is_none() {
                        s_done = Some(wc);
                    } else {
                        p.push_overflow(wc);
                    }
                } else if r_done.is_none() {
                    r_done = Some(wc);
                } else {
                    p.push_overflow(wc);
                }
            }
            if let (Some(sw), Some(rw)) = (s_done, r_done) {
                return Ok((
                    check_wc(sw, "rdma_write_imm send")?,
                    check_wc(rw, "rdma_write_imm recv")?,
                ));
            }
            spins = spins.wrapping_add(1);
            if (spins & 31) == 0 {
                let elapsed = start.elapsed();
                if elapsed >= timeout {
                    return Err(DistError::Timeout(
                        "usb4-rdma collective poll timed out".into(),
                    ));
                }
                match escalating_backoff(elapsed, spin_budget) {
                    BackoffAction::Spin => {}
                    BackoffAction::Yield => std::thread::yield_now(),
                    BackoffAction::Sleep(delay) => std::thread::sleep(delay),
                }
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn poll_one_blocking(
        p: &PeerRdma,
        expect_send: bool,
        timeout: Option<Duration>,
        what: &str,
    ) -> Result<WorkCompletion> {
        if let Some(wc) = if expect_send {
            p.pop_overflow_send()
        } else {
            p.pop_overflow_recv()
        } {
            return check_wc(wc, what);
        }
        let start = Instant::now();
        let spin_budget = resolve_spin_budget();
        let idle_sleep = resolve_idle_sleep();
        let mut spins = 0u32;
        let mut batch = [empty_wc(); 4];
        loop {
            let n = p.cq.poll(&mut batch).map_err(map_rdma_err)?;
            let mut matched: Option<WorkCompletion> = None;
            for wc in batch.iter().copied().take(n) {
                if matched.is_none() && is_send_opcode(wc.opcode) == expect_send {
                    matched = Some(wc);
                } else {
                    p.push_overflow(wc);
                }
            }
            if let Some(wc) = matched {
                return check_wc(wc, what);
            }
            spins = spins.wrapping_add(1);
            if (spins & 31) == 0 {
                let elapsed = start.elapsed();
                if let Some(limit) = timeout
                    && elapsed >= limit
                {
                    return Err(DistError::Timeout(format!("{what} timed out")));
                }
                let action = if elapsed >= spin_budget {
                    if timeout.is_none()
                        || timeout.is_some_and(|limit| limit >= Duration::from_secs(1))
                    {
                        BackoffAction::Sleep(idle_sleep)
                    } else {
                        escalating_backoff(elapsed, spin_budget)
                    }
                } else {
                    BackoffAction::Spin
                };
                match action {
                    BackoffAction::Spin => {}
                    BackoffAction::Yield => std::thread::yield_now(),
                    BackoffAction::Sleep(delay) => std::thread::sleep(delay),
                }
            }
            std::hint::spin_loop();
        }
    }

    pub(super) fn recv_bytes_with_timeout(
        &self,
        src_rank: usize,
        tag: u64,
        buf: &mut [u8],
        timeout: Option<Duration>,
    ) -> Result<()> {
        let t0 = Instant::now();
        let p = self.peer(src_rank)?;
        let cap = self.recv_mr.len();
        let mut off = 0usize;
        while off < buf.len() {
            let chunk = (buf.len() - off).min(cap);
            let wr = self.alloc_wr();
            p.qp.post_standing_recv(wr, &self.recv_mr, 0..chunk, tag)
                .map_err(map_rdma_err)?;
            Self::poll_one_blocking(p, false, timeout, "usb4 recv")?;
            buf[off..off + chunk].copy_from_slice(self.recv_mr_slice(0, chunk)?);
            off += chunk;
        }
        self.stats
            .record(false, 0, buf.len() as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }
}
