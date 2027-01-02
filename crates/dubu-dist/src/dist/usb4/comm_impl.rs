use super::rdma_ops::ArRingSendView;
use super::*;

impl CommBackend for Usb4Comm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "usb4-rdma"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let elem_sz = wire_elem_bytes(self.wire);
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        let max_chunk_bytes = self.inner.send_mr.len().min(eff_cap);
        if !data.is_empty() {
            validate_slot_capacity(max_chunk_bytes, elem_sz, "all_reduce_sum_f32")?;
        }
        let max_chunk_elems = (max_chunk_bytes / elem_sz).max(1);

        let mut tx = 0u64;
        let mut rx = 0u64;

        if self.world_size == 2 {
            let peer_rank = 1 - self.rank;
            let p = self.inner.peer(peer_rank)?;
            p.ensure_send_healthy()?;
            for chunk in data.chunks_mut(max_chunk_elems) {
                let nbytes = chunk.len() * elem_sz;
                let remote_off = self.inner.next_pingpong_offset(half_cap);
                let wr_send = self.inner.alloc_wr();
                if let Some(view) = self.inner.stage_tp2_ar_chunk_via_ring(chunk, self.wire)? {
                    #[allow(clippy::match_same_arms)]
                    match view {
                        ArRingSendView::Shared { mr, offset } => {
                            p.qp.post_rdma_write_imm(
                                wr_send,
                                mr,
                                offset..offset + nbytes,
                                p.remote_rkey,
                                remote_off as u64,
                                wr_send,
                            )
                            .map_err(map_rdma_err)?
                        }
                        ArRingSendView::Coherent { mr, offset } => {
                            p.qp.post_rdma_write_imm(
                                wr_send,
                                mr,
                                offset..offset + nbytes,
                                p.remote_rkey,
                                remote_off as u64,
                                wr_send,
                            )
                            .map_err(map_rdma_err)?
                        }
                    }
                    Usb4Inner::poll_send_and_recv_low_latency_with_sentinel(
                        p,
                        Duration::from_secs(600),
                        self.inner.ar_ring_mailbox(),
                    )?;
                } else {
                    {
                        let smr = self.inner.send_mr_slice_mut(nbytes)?;
                        pack_and_round_wire_floats_in_place(chunk, self.wire, smr);
                    }
                    p.qp.post_rdma_write_imm(
                        wr_send,
                        &self.inner.send_mr,
                        0..nbytes,
                        p.remote_rkey,
                        remote_off as u64,
                        wr_send,
                    )
                    .map_err(map_rdma_err)?;

                    // Small `<= 2 MiB` TP2 ARs use the validated direct-MR low-latency poll
                    // path; larger payloads keep the existing full-MR poll behavior.
                    self.inner
                        .poll_send_and_recv_tp2_ar(p, nbytes, Duration::from_secs(600))?;
                }
                let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
                add_wire_floats(rmr, self.wire, chunk);
                self.inner.consume_and_refill_imm_recv(p)?;
                tx += nbytes as u64;
                rx += nbytes as u64;
            }
        } else {
            // Full-mesh non-overlapping pairwise exchange for world_size >= 3 (2..8+ nodes).
            for chunk in data.chunks_mut(max_chunk_elems) {
                let nbytes = chunk.len() * elem_sz;
                let mut acc = vec![0.0f32; chunk.len()];
                {
                    let smr = self.inner.send_mr_slice_mut(nbytes)?;
                    pack_and_round_wire_floats_in_place(chunk, self.wire, smr);
                    acc.copy_from_slice(chunk);
                }
                let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
                let remote_off = peer_slot_offset(self.rank, slot, slot_cap);
                for peer_rank in 0..self.world_size {
                    if peer_rank == self.rank {
                        continue;
                    }
                    let p = self.inner.peer(peer_rank)?;
                    p.ensure_send_healthy()?;
                    let wr_send = self.inner.alloc_wr();
                    p.qp.post_rdma_write_imm(
                        wr_send,
                        &self.inner.send_mr,
                        0..nbytes,
                        p.remote_rkey,
                        remote_off as u64,
                        wr_send,
                    )
                    .map_err(map_rdma_err)?;
                }
                for peer_rank in 0..self.world_size {
                    if peer_rank == self.rank {
                        continue;
                    }
                    let p = self.inner.peer(peer_rank)?;
                    Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
                    let local_off = peer_slot_offset(peer_rank, slot, slot_cap);
                    let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
                    add_wire_floats(rmr, self.wire, &mut acc);
                    self.inner.consume_and_refill_imm_recv(p)?;
                    tx += nbytes as u64;
                    rx += nbytes as u64;
                }
                chunk.copy_from_slice(&acc);
            }
        }

        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        validate_slot_capacity(eff_cap, 8, "all_reduce_argmax")?;
        {
            let smr = self.inner.send_mr_slice_mut(8)?;
            smr.copy_from_slice(&encode_argmax_pair(val, idx));
        }
        let mut best_v = val;
        let mut best_i = idx;
        let mut tx = 0u64;
        let mut rx = 0u64;

        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..8,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, 8)?;
            reduce_argmax_pair(rmr, &mut best_v, &mut best_i);
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += 8;
            rx += 8;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok((best_v, best_i))
    }

    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        let n = validate_argmax_batch(vals, idxs, out)?;
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let nbytes = n * 8;
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            pack_argmax_batch(vals, idxs, out, smr);
        }
        let mut tx = 0u64;
        let mut rx = 0u64;
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        validate_slot_capacity(eff_cap, nbytes, "all_reduce_argmax_batch")?;
        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            p.ensure_send_healthy()?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
            reduce_argmax_batch(rmr, out);
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += nbytes as u64;
            rx += nbytes as u64;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let n = send.len();
        if recv.len() != n * self.world_size {
            return Err(DistError::InvalidArg(
                "all_gather recv length mismatch".into(),
            ));
        }
        let elem_sz = wire_elem_bytes(self.wire);
        let nbytes = n * elem_sz;
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            pack_wire_floats(send, self.wire, smr);
            unpack_wire_floats(
                smr,
                self.wire,
                &mut recv[self.rank * n..(self.rank + 1) * n],
            );
        }

        let mut tx = 0u64;
        let mut rx = 0u64;
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (half_cap, slot_cap) =
            peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        let eff_cap = if self.world_size <= 2 {
            half_cap
        } else {
            slot_cap
        };
        validate_slot_capacity(eff_cap, nbytes, "all_gather_f32")?;
        let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
        let (remote_off, use_per_rank_slots) = if self.world_size <= 2 {
            (slot * half_cap, false)
        } else {
            (peer_slot_offset(self.rank, slot, slot_cap), true)
        };
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            p.ensure_send_healthy()?;
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
        }
        for peer_rank in 0..self.world_size {
            if peer_rank == self.rank {
                continue;
            }
            let p = self.inner.peer(peer_rank)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let local_off = if use_per_rank_slots {
                peer_slot_offset(peer_rank, slot, slot_cap)
            } else {
                remote_off
            };
            let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
            unpack_wire_floats(
                rmr,
                self.wire,
                &mut recv[peer_rank * n..(peer_rank + 1) * n],
            );
            self.inner.consume_and_refill_imm_recv(p)?;
            tx += nbytes as u64;
            rx += nbytes as u64;
        }
        self.inner
            .stats
            .record(false, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if self.rank == root {
            for peer_rank in 0..self.world_size {
                if peer_rank != root {
                    self.send_bytes(peer_rank, CTRL_TAG_BASE + 1, buf)?;
                }
            }
        } else {
            self.recv_bytes(root, CTRL_TAG_BASE + 1, buf)?;
        }
        Ok(())
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let p = self.inner.peer(dst_rank)?;
        p.ensure_send_healthy()?;
        let cap = self.inner.send_mr.len();
        let mut off = 0usize;
        while off < data.len() {
            let chunk = (data.len() - off).min(cap);
            self.inner
                .send_mr_slice_mut(chunk)?
                .copy_from_slice(&data[off..off + chunk]);
            let wr = self.inner.alloc_wr();
            p.qp.post_send(wr, &self.inner.send_mr, 0..chunk, tag)
                .map_err(map_rdma_err)?;
            Usb4Inner::poll_one_blocking(p, true, Some(Duration::from_secs(300)), "usb4 send")?;
            off += chunk;
        }
        self.inner
            .stats
            .record(false, data.len() as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        self.inner
            .recv_bytes_with_timeout(src_rank, tag, buf, Some(Duration::from_secs(3600)))
    }

    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank == root {
            return self.broadcast_vec(root, data);
        }
        let mut len_buf = [0u8; 8];
        // Wait indefinitely for the next command header while idle; peer crashes
        // still surface immediately as ConnectionClosed / TransportReset in CQ.
        self.inner
            .recv_bytes_with_timeout(root, CTRL_TAG_BASE + 1, &mut len_buf, None)?;
        let len = decode_cmd_frame_len(len_buf)?;
        let mut out = vec![0u8; len];
        if len > 0 {
            self.inner.recv_bytes_with_timeout(
                root,
                CTRL_TAG_BASE + 1,
                &mut out,
                Some(Duration::from_secs(3600)),
            )?;
        }
        Ok(out)
    }

    fn barrier(&self) -> Result<()> {
        self.ctrl.barrier()
    }

    fn exchange_peer_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes requires world_size == 2".into(),
            ));
        }
        if send.len() != recv.len() {
            return Err(DistError::InvalidArg(format!(
                "exchange_peer_bytes len mismatch: {} vs {}",
                send.len(),
                recv.len()
            )));
        }
        if send.is_empty() {
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        p.ensure_send_healthy()?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        let mut off = 0usize;
        while off < send.len() {
            let nbytes = (send.len() - off).min(max_chunk);
            let remote_off = self.inner.next_pingpong_offset(half_cap);
            self.inner
                .send_mr_slice_mut(nbytes)?
                .copy_from_slice(&send[off..off + nbytes]);
            let wr_send = self.inner.alloc_wr();
            p.qp.post_rdma_write_imm(
                wr_send,
                &self.inner.send_mr,
                0..nbytes,
                p.remote_rkey,
                remote_off as u64,
                wr_send,
            )
            .map_err(map_rdma_err)?;
            Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
            let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
            recv[off..off + nbytes].copy_from_slice(rmr);
            self.inner.consume_and_refill_imm_recv(p)?;
            off += nbytes;
        }
        self.inner.stats.record(
            true,
            send.len() as u64,
            recv.len() as u64,
            t0.elapsed().as_micros() as u64,
        );
        Ok(())
    }

    fn exchange_peer_bytes_in_place_recv(
        &self,
        send: &[u8],
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes_in_place_recv requires world_size == 2".into(),
            ));
        }
        if send.is_empty() {
            on_recv(&[]);
            return Ok(());
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        p.ensure_send_healthy()?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if send.len() > max_chunk {
            let mut tmp = vec![0u8; send.len()];
            self.exchange_peer_bytes(send, &mut tmp)?;
            on_recv(&tmp);
            return Ok(());
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let nbytes = send.len();
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        self.inner.send_mr_slice_mut(nbytes)?.copy_from_slice(send);
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        // Direct-MR small TP2 fast path avoids host bounce copies and wake-up stalls.
        self.inner
            .poll_send_and_recv_tp2_ar(p, nbytes, Duration::from_secs(600))?;
        let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(rmr);
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(())
    }

    fn exchange_peer_bytes_direct(
        &self,
        nbytes: usize,
        fill_send: &mut dyn FnMut(&mut [u8]) -> Result<()>,
        on_recv: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes_direct requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            on_recv(&[]);
            return Ok(());
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        p.ensure_send_healthy()?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if nbytes > max_chunk {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_bytes_direct len {nbytes} exceeds MR chunk {max_chunk}"
            )));
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        {
            let smr = self.inner.send_mr_slice_mut(nbytes)?;
            fill_send(smr)?;
        }
        let t0 = Instant::now();
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        self.inner
            .poll_send_and_recv_tp2_ar(p, nbytes, Duration::from_secs(600))?;
        let rmr = self.inner.recv_mr_slice(remote_off, nbytes)?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(rmr);
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(())
    }

    fn rdma_mr_ptrs(&self) -> Option<(*mut u8, usize, *const u8, usize)> {
        if self.world_size != 2 {
            return None;
        }
        let send_ptr = self.inner.send_mr.as_mut_ptr()?;
        Some((
            send_ptr,
            self.inner.send_mr.len(),
            self.inner.recv_mr.as_ptr(),
            self.inner.recv_mr.len(),
        ))
    }

    fn exchange_peer_mr_raw(&self, nbytes: usize) -> Result<usize> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_mr_raw requires world_size == 2".into(),
            ));
        }
        if nbytes == 0 {
            return Ok(0);
        }
        let peer_rank = 1 - self.rank;
        let p = self.inner.peer(peer_rank)?;
        p.ensure_send_healthy()?;
        let half_cap = self.inner.recv_mr.len().min(p.remote_mr_len) / 2;
        let max_chunk = self.inner.send_mr.len().min(half_cap).max(1);
        if nbytes > max_chunk {
            return Err(DistError::Unsupported(format!(
                "exchange_peer_mr_raw len {nbytes} exceeds MR chunk {max_chunk}"
            )));
        }
        // Fast path: small `<= 2 MiB` TP2 AllReduce payloads post directly from the
        // registered send MR into the registered recv MR without any bounce copy. Larger
        // payloads and non-TP2 ranks fall through to the existing full-MR exchange path.
        if self.inner.tp2_zero_copy_ar_mr_eligible(0, nbytes) {
            return self.inner.exchange_peer_mr_fast_and_refill(0, nbytes);
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let remote_off = self.inner.next_pingpong_offset(half_cap);
        let t0 = Instant::now();
        let wr_send = self.inner.alloc_wr();
        p.qp.post_rdma_write_imm(
            wr_send,
            &self.inner.send_mr,
            0..nbytes,
            p.remote_rkey,
            remote_off as u64,
            wr_send,
        )
        .map_err(map_rdma_err)?;
        Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
        self.inner.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        self.inner.consume_and_refill_imm_recv(p)?;
        Ok(remote_off)
    }

    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if self.world_size == 2 {
            return self.exchange_peer_bytes_in_place_recv(send_bf16, on_peer_sum);
        }
        if send_bf16.is_empty() {
            on_peer_sum(&[]);
            return Ok(());
        }
        if !send_bf16.len().is_multiple_of(2) {
            return Err(DistError::InvalidArg(
                "exchange_all_peers_bf16_sum_in_place payload must be even length".into(),
            ));
        }
        let _op = self
            .inner
            .op_lock
            .lock()
            .map_err(|_| DistError::Protocol("usb4 op mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer_limit = (0..self.world_size)
            .filter(|&r| r != self.rank)
            .filter_map(|r| self.inner.peers[r].as_ref().map(|p| p.remote_mr_len))
            .min()
            .unwrap_or(self.inner.recv_mr.len());
        let (_, slot_cap) = peer_slot_layout(self.inner.recv_mr.len(), peer_limit, self.world_size);
        validate_slot_capacity(slot_cap, 2, "exchange_all_peers_bf16_sum_in_place")?;
        let chunk_cap = (self.inner.send_mr.len().min(slot_cap) & !1usize).max(2);
        let mut peer_sum_out = vec![0u8; send_bf16.len()];
        let mut tx = 0u64;
        let mut rx = 0u64;
        let mut off = 0usize;
        for chunk in send_bf16.chunks(chunk_cap) {
            let nbytes = chunk.len();
            self.inner.send_mr_slice_mut(nbytes)?.copy_from_slice(chunk);
            let slot = (self.inner.recv_slot.fetch_add(1, Ordering::Relaxed) & 1) as usize;
            let remote_off = peer_slot_offset(self.rank, slot, slot_cap);
            for peer_rank in 0..self.world_size {
                if peer_rank == self.rank {
                    continue;
                }
                let p = self.inner.peer(peer_rank)?;
                p.ensure_send_healthy()?;
                let wr_send = self.inner.alloc_wr();
                p.qp.post_rdma_write_imm(
                    wr_send,
                    &self.inner.send_mr,
                    0..nbytes,
                    p.remote_rkey,
                    remote_off as u64,
                    wr_send,
                )
                .map_err(map_rdma_err)?;
            }
            let mut peer_slices: Vec<&[u8]> = Vec::with_capacity(self.world_size.saturating_sub(1));
            for peer_rank in 0..self.world_size {
                if peer_rank == self.rank {
                    continue;
                }
                let p = self.inner.peer(peer_rank)?;
                Usb4Inner::poll_send_and_recv(p, Duration::from_secs(600))?;
                let local_off = peer_slot_offset(peer_rank, slot, slot_cap);
                let rmr = self.inner.recv_mr_slice(local_off, nbytes)?;
                peer_slices.push(rmr);
                tx += nbytes as u64;
                rx += nbytes as u64;
            }
            sum_bf16_slices_to_bf16(&peer_slices, &mut peer_sum_out[off..off + nbytes]);
            for peer_rank in 0..self.world_size {
                if peer_rank != self.rank {
                    self.inner
                        .consume_and_refill_imm_recv(self.inner.peer(peer_rank)?)?;
                }
            }
            off += nbytes;
        }
        self.inner
            .stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        on_peer_sum(&peer_sum_out);
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.inner.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.inner.stats.reset();
    }
}
