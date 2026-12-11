use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, NodeCapability, Result, WireDType,
    add_wire_floats, argmax_better, pack_wire_floats, unpack_wire_floats, wire_elem_bytes,
};

type MsgQueue = Mutex<VecDeque<(u64, Vec<u8>)>>;

struct InProcMailbox {
    queues: Vec<Vec<MsgQueue>>,
    cvar: Condvar,
    lock: Mutex<()>,
    barrier_gen: Mutex<(usize, usize)>,
    barrier_cvar: Condvar,
    closed: AtomicBool,
}

/// Multi-threaded in-process `CommBackend` for unit & end-to-end TP/PP parity tests.
pub struct InProcessComm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    shared: Arc<InProcMailbox>,
    capabilities: Vec<NodeCapability>,
    collective_lock: Mutex<()>,
    stats: AtomicCommStats,
}

impl Drop for InProcessComm {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Release);
        self.shared.cvar.notify_all();
        self.shared.barrier_cvar.notify_all();
    }
}

pub fn create_inproc_world(world_size: usize, wire: WireDType) -> Vec<Arc<InProcessComm>> {
    create_inproc_world_with_capabilities(world_size, wire, Vec::new())
}

pub fn create_inproc_world_with_capabilities(
    world_size: usize,
    wire: WireDType,
    capabilities: Vec<NodeCapability>,
) -> Vec<Arc<InProcessComm>> {
    let mut queues = Vec::with_capacity(world_size);
    for _ in 0..world_size {
        let mut row = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            row.push(Mutex::new(VecDeque::new()));
        }
        queues.push(row);
    }
    let shared = Arc::new(InProcMailbox {
        queues,
        cvar: Condvar::new(),
        lock: Mutex::new(()),
        barrier_gen: Mutex::new((0, 0)),
        barrier_cvar: Condvar::new(),
        closed: AtomicBool::new(false),
    });
    (0..world_size)
        .map(|rank| {
            Arc::new(InProcessComm {
                rank,
                world_size,
                wire,
                shared: shared.clone(),
                capabilities: capabilities.clone(),
                collective_lock: Mutex::new(()),
                stats: AtomicCommStats::default(),
            })
        })
        .collect()
}

impl InProcessComm {
    fn check_peer(&self, peer: usize) -> Result<()> {
        if peer >= self.world_size {
            return Err(DistError::InvalidArg(format!(
                "inproc peer {peer} out of bounds (world_size={})",
                self.world_size
            )));
        }
        Ok(())
    }

    fn push_msg(&self, dst: usize, tag: u64, bytes: Vec<u8>) -> Result<()> {
        self.check_peer(dst)?;
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(DistError::Protocol("inproc peer disconnected".into()));
        }
        let _guard = self
            .shared
            .lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc mailbox mutex poisoned".into()))?;
        {
            let mut q = self.shared.queues[dst][self.rank]
                .lock()
                .map_err(|_| DistError::Protocol("inproc queue mutex poisoned".into()))?;
            q.push_back((tag, bytes));
        }
        self.shared.cvar.notify_all();
        Ok(())
    }

    fn pop_msg(&self, src: usize, tag: u64) -> Result<Vec<u8>> {
        self.check_peer(src)?;
        let mut guard = self
            .shared
            .lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc mailbox mutex poisoned".into()))?;
        loop {
            {
                let mut q = self.shared.queues[self.rank][src]
                    .lock()
                    .map_err(|_| DistError::Protocol("inproc queue mutex poisoned".into()))?;
                if let Some(pos) = q.iter().position(|(t, _)| *t == tag) {
                    return Ok(q.remove(pos).expect("checked").1);
                }
            }
            if self.shared.closed.load(Ordering::Acquire) {
                return Err(DistError::Protocol("inproc peer disconnected".into()));
            }
            let (next_guard, _) = self
                .shared
                .cvar
                .wait_timeout(guard, Duration::from_millis(50))
                .map_err(|_| DistError::Protocol("inproc mailbox condvar poisoned".into()))?;
            guard = next_guard;
        }
    }
}

impl CommBackend for InProcessComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "in-process"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let t0 = std::time::Instant::now();
        let n = data.len();
        let elem_sz = wire_elem_bytes(self.wire);
        let mut local_wire = vec![0u8; n * elem_sz];
        pack_wire_floats(data, self.wire, &mut local_wire);
        let mut acc = vec![0.0f32; n];
        unpack_wire_floats(&local_wire, self.wire, &mut acc);

        let mut tx = 0u64;
        let mut rx = 0u64;
        let tag = 0xA110_0001u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, local_wire.clone())?;
                tx += local_wire.len() as u64;
            }
        }
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag)?;
                if msg.len() != local_wire.len() {
                    return Err(DistError::Protocol(
                        "inproc allreduce length mismatch".into(),
                    ));
                }
                add_wire_floats(&msg, self.wire, &mut acc);
                rx += msg.len() as u64;
            }
        }
        data.copy_from_slice(&acc);
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let t0 = std::time::Instant::now();
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&val.to_le_bytes());
        buf[4..8].copy_from_slice(&idx.to_le_bytes());
        let tag = 0xA110_0002u64;
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, buf.to_vec())?;
                tx += 8;
            }
        }
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag)?;
                if msg.len() != 8 {
                    return Err(DistError::Protocol(format!(
                        "inproc argmax length mismatch: expected 8, got {}",
                        msg.len()
                    )));
                }
                let pv = f32::from_le_bytes(msg[0..4].try_into().unwrap());
                let pi = u32::from_le_bytes(msg[4..8].try_into().unwrap());
                if argmax_better(pv, pi, best_v, best_i) {
                    best_v = pv;
                    best_i = pi;
                }
                rx += 8;
            }
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok((best_v, best_i))
    }

    fn all_reduce_argmax_batch(
        &self,
        vals: &[f32],
        idxs: &[u32],
        out: &mut [(f32, u32)],
    ) -> Result<()> {
        if vals.len() != idxs.len() || vals.len() != out.len() {
            return Err(DistError::InvalidArg(
                "all_reduce_argmax_batch slice length mismatch".into(),
            ));
        }
        let n = vals.len();
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let t0 = std::time::Instant::now();
        let bytes_len = n * 8;
        let mut msg = vec![0u8; bytes_len];
        for i in 0..n {
            msg[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
            msg[i * 8 + 4..i * 8 + 8].copy_from_slice(&idxs[i].to_le_bytes());
            out[i] = (vals[i], idxs[i]);
        }
        let tag = 0xA110_0012u64;
        let mut tx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, msg.clone())?;
                tx += bytes_len as u64;
            }
        }
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                let pmsg = self.pop_msg(peer, tag)?;
                if pmsg.len() != bytes_len {
                    return Err(DistError::Protocol(format!(
                        "inproc argmax_batch length mismatch: expected {bytes_len}, got {}",
                        pmsg.len()
                    )));
                }
                for i in 0..n {
                    let pv = f32::from_le_bytes(pmsg[i * 8..i * 8 + 4].try_into().unwrap());
                    let pi = u32::from_le_bytes(pmsg[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                    if argmax_better(pv, pi, out[i].0, out[i].1) {
                        out[i] = (pv, pi);
                    }
                }
                rx += bytes_len as u64;
            }
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_gather_f32(&self, send: &[f32], recv: &mut [f32]) -> Result<()> {
        let n = send.len();
        if recv.len() != n * self.world_size {
            return Err(DistError::InvalidArg(
                "all_gather recv length mismatch".into(),
            ));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let elem_sz = wire_elem_bytes(self.wire);
        let mut local_wire = vec![0u8; n * elem_sz];
        pack_wire_floats(send, self.wire, &mut local_wire);
        unpack_wire_floats(
            &local_wire,
            self.wire,
            &mut recv[self.rank * n..(self.rank + 1) * n],
        );
        let tag = 0xA110_0003u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, local_wire.clone())?;
            }
        }
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag)?;
                if msg.len() != local_wire.len() {
                    return Err(DistError::Protocol(format!(
                        "inproc all_gather length mismatch: expected {}, got {}",
                        local_wire.len(),
                        msg.len()
                    )));
                }
                unpack_wire_floats(&msg, self.wire, &mut recv[peer * n..(peer + 1) * n]);
            }
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        self.check_peer(root)?;
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let tag = 0xB000_0001u64;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.push_msg(peer, tag, buf.to_vec())?;
                }
            }
        } else {
            let msg = self.pop_msg(root, tag)?;
            if msg.len() != buf.len() {
                return Err(DistError::Protocol(
                    "inproc broadcast length mismatch".into(),
                ));
            }
            buf.copy_from_slice(&msg);
        }
        Ok(())
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        self.push_msg(dst_rank, tag, data.to_vec())?;
        self.stats.record(false, data.len() as u64, 0, 0);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        let msg = self.pop_msg(src_rank, tag)?;
        if msg.len() != buf.len() {
            return Err(DistError::Protocol(format!(
                "inproc recv length mismatch: expected {}, got {}",
                buf.len(),
                msg.len()
            )));
        }
        buf.copy_from_slice(&msg);
        self.stats.record(false, 0, buf.len() as u64, 0);
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        if self.shared.closed.load(Ordering::Acquire) {
            return Err(DistError::Protocol("inproc peer disconnected".into()));
        }
        let mut g = self
            .shared
            .barrier_gen
            .lock()
            .map_err(|_| DistError::Protocol("inproc barrier mutex poisoned".into()))?;
        let my_gen = g.0;
        g.1 += 1;
        if g.1 == self.world_size {
            g.0 += 1;
            g.1 = 0;
            self.shared.barrier_cvar.notify_all();
        } else {
            while g.0 == my_gen {
                if self.shared.closed.load(Ordering::Acquire) {
                    return Err(DistError::Protocol("inproc peer disconnected".into()));
                }
                let (next_g, _) = self
                    .shared
                    .barrier_cvar
                    .wait_timeout(g, Duration::from_millis(50))
                    .map_err(|_| DistError::Protocol("inproc barrier condvar poisoned".into()))?;
                g = next_g;
            }
        }
        Ok(())
    }

    fn exchange_all_peers_bf16_sum_in_place(
        &self,
        send_bf16: &[u8],
        on_peer_sum: &mut dyn FnMut(&[u8]),
    ) -> Result<()> {
        if send_bf16.is_empty() {
            on_peer_sum(&[]);
            return Ok(());
        }
        if !send_bf16.len().is_multiple_of(2) {
            return Err(DistError::InvalidArg(
                "exchange_all_peers_bf16_sum_in_place payload must be even length".into(),
            ));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("inproc collective mutex poisoned".into()))?;
        let t0 = std::time::Instant::now();
        let tag = 0xA110_0019u64;
        let nbytes = send_bf16.len();
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, send_bf16.to_vec())?;
                tx += nbytes as u64;
            }
        }
        let mut peer_msgs = Vec::with_capacity(self.world_size.saturating_sub(1));
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag)?;
                if msg.len() != nbytes {
                    return Err(DistError::Protocol(
                        "inproc bf16 peer exchange length mismatch".into(),
                    ));
                }
                rx += msg.len() as u64;
                peer_msgs.push(msg);
            }
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        if peer_msgs.len() == 1 {
            on_peer_sum(&peer_msgs[0]);
        } else {
            let mut sum_buf = vec![0u8; nbytes];
            let slices: Vec<&[u8]> = peer_msgs.iter().map(Vec::as_slice).collect();
            crate::sum_bf16_slices_to_bf16(&slices, &mut sum_buf);
            on_peer_sum(&sum_buf);
        }
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.stats.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inproc_allreduce_f32_and_bf16_exact() {
        for wire in [WireDType::F32, WireDType::Bf16] {
            let world = create_inproc_world(2, wire);
            let h0 = std::thread::spawn({
                let c = world[0].clone();
                move || {
                    let mut v = vec![1.5f32, -2.0, 3.25, 0.5];
                    c.all_reduce_sum_f32(&mut v).unwrap();
                    assert_eq!(c.all_reduce_argmax(1.25, 4).unwrap(), (3.5, 9));
                    v
                }
            });
            let h1 = std::thread::spawn({
                let c = world[1].clone();
                move || {
                    let mut v = vec![0.5f32, 4.0, -1.25, 1.5];
                    c.all_reduce_sum_f32(&mut v).unwrap();
                    assert_eq!(c.all_reduce_argmax(3.5, 9).unwrap(), (3.5, 9));
                    v
                }
            });
            let r0 = h0.join().unwrap();
            let r1 = h1.join().unwrap();
            assert_eq!(r0, r1);
            for (got, exp) in r0.iter().zip([2.0f32, 2.0, 2.0, 2.0]) {
                assert!((got - exp).abs() < 1e-2, "got {got} exp {exp}");
            }
        }
    }
}
