use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};

use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, Result, WireDType, add_wire_floats,
    pack_wire_floats, unpack_wire_floats, wire_elem_bytes,
};

type MsgQueue = Mutex<VecDeque<(u64, Vec<u8>)>>;

struct InProcMailbox {
    queues: Vec<Vec<MsgQueue>>,
    cvar: Condvar,
    lock: Mutex<()>,
    barrier_gen: Mutex<(usize, usize)>,
    barrier_cvar: Condvar,
}

/// Multi-threaded in-process `CommBackend` for unit & end-to-end TP/PP parity tests.
pub struct InProcessComm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    shared: Arc<InProcMailbox>,
    stats: AtomicCommStats,
}

pub fn create_inproc_world(world_size: usize, wire: WireDType) -> Vec<Arc<InProcessComm>> {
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
    });
    (0..world_size)
        .map(|rank| {
            Arc::new(InProcessComm {
                rank,
                world_size,
                wire,
                shared: shared.clone(),
                stats: AtomicCommStats::default(),
            })
        })
        .collect()
}

impl InProcessComm {
    fn push_msg(&self, dst: usize, tag: u64, bytes: Vec<u8>) {
        let _guard = self.shared.lock.lock().unwrap();
        {
            let mut q = self.shared.queues[dst][self.rank].lock().unwrap();
            q.push_back((tag, bytes));
        }
        self.shared.cvar.notify_all();
    }

    fn pop_msg(&self, src: usize, tag: u64) -> Vec<u8> {
        let mut guard = self.shared.lock.lock().unwrap();
        loop {
            {
                let mut q = self.shared.queues[self.rank][src].lock().unwrap();
                if let Some(pos) = q.iter().position(|(t, _)| *t == tag) {
                    return q.remove(pos).unwrap().1;
                }
            }
            guard = self.shared.cvar.wait(guard).unwrap();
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

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let t0 = std::time::Instant::now();
        let n = data.len();
        let elem_sz = wire_elem_bytes(self.wire);
        let mut local_wire = vec![0u8; n * elem_sz];
        pack_wire_floats(data, self.wire, &mut local_wire);
        unpack_wire_floats(&local_wire, self.wire, data);

        let mut tx = 0u64;
        let mut rx = 0u64;
        let tag = 0xA110_0001u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, local_wire.clone());
                tx += local_wire.len() as u64;
            }
        }
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag);
                if msg.len() != local_wire.len() {
                    return Err(DistError::Protocol(
                        "inproc allreduce length mismatch".into(),
                    ));
                }
                add_wire_floats(&msg, self.wire, data);
                rx += msg.len() as u64;
            }
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let t0 = std::time::Instant::now();
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&val.to_le_bytes());
        buf[4..8].copy_from_slice(&idx.to_le_bytes());
        let tag = 0xA110_0002u64;
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                self.push_msg(peer, tag, buf.to_vec());
                tx += 8;
            }
        }
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag);
                let pv = f32::from_le_bytes(msg[0..4].try_into().unwrap());
                let pi = u32::from_le_bytes(msg[4..8].try_into().unwrap());
                if pv > best_v || (pv == best_v && pi < best_i) {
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
                self.push_msg(peer, tag, msg.clone());
                tx += bytes_len as u64;
            }
        }
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer != self.rank {
                let pmsg = self.pop_msg(peer, tag);
                for i in 0..n {
                    let pv = f32::from_le_bytes(pmsg[i * 8..i * 8 + 4].try_into().unwrap());
                    let pi = u32::from_le_bytes(pmsg[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                    if pv > out[i].0 || (pv == out[i].0 && pi < out[i].1) {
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
                self.push_msg(peer, tag, local_wire.clone());
            }
        }
        for peer in 0..self.world_size {
            if peer != self.rank {
                let msg = self.pop_msg(peer, tag);
                unpack_wire_floats(&msg, self.wire, &mut recv[peer * n..(peer + 1) * n]);
            }
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        let tag = 0xB000_0001u64;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.push_msg(peer, tag, buf.to_vec());
                }
            }
        } else {
            let msg = self.pop_msg(root, tag);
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
        self.push_msg(dst_rank, tag, data.to_vec());
        self.stats.record(false, data.len() as u64, 0, 0);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        let msg = self.pop_msg(src_rank, tag);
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
        let mut g = self.shared.barrier_gen.lock().unwrap();
        let my_gen = g.0;
        g.1 += 1;
        if g.1 == self.world_size {
            g.0 += 1;
            g.1 = 0;
            self.shared.barrier_cvar.notify_all();
        } else {
            while g.0 == my_gen {
                g = self.shared.barrier_cvar.wait(g).unwrap();
            }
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
