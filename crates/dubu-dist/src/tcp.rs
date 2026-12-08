use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::bootstrap::{BootstrapPeer, exchange_peers};
use crate::{
    AtomicCommStats, CommBackend, CommStats, DistError, Result, WireDType, add_wire_floats,
    pack_wire_floats, unpack_wire_floats, wire_elem_bytes,
};

struct PeerChannel {
    stream: Mutex<TcpStream>,
}

/// Full-mesh `TCP_NODELAY` fallback & baseline comparison backend.
pub struct TcpComm {
    rank: usize,
    world_size: usize,
    wire: WireDType,
    peers: Vec<Option<PeerChannel>>,
    stats: AtomicCommStats,
}

impl TcpComm {
    pub fn connect(
        rank: usize,
        world_size: usize,
        bootstrap_addr: &str,
        wire: WireDType,
    ) -> Result<Self> {
        let host_ip = bootstrap_addr
            .rsplit_once(':')
            .map(|(h, _)| h)
            .unwrap_or("0.0.0.0");
        let bind_ip = if rank == 0 && host_ip == "0.0.0.0" {
            "0.0.0.0".to_owned()
        } else if let Ok(addr) = bootstrap_addr.parse::<SocketAddr>() {
            if addr.ip().is_unspecified() {
                "127.0.0.1".to_owned()
            } else {
                // Determine advertised IP from local socket bound towards bootstrap when possible
                if rank == 0 {
                    addr.ip().to_string()
                } else {
                    local_ip_toward(bootstrap_addr).unwrap_or_else(|| "127.0.0.1".to_owned())
                }
            }
        } else {
            local_ip_toward(bootstrap_addr).unwrap_or_else(|| host_ip.to_owned())
        };

        let listener = TcpListener::bind(format!("{bind_ip}:0"))?;
        let local_port = listener.local_addr()?.port();
        let advertised = format!("{bind_ip}:{local_port}");

        let all_peers = exchange_peers(
            rank,
            world_size,
            bootstrap_addr,
            BootstrapPeer {
                rank,
                endpoint_handle: [0u8; 20],
                mr_rkey: 0,
                mr_len: 0,
                tcp_addr: advertised,
            },
        )?;

        let mut channels: Vec<Option<PeerChannel>> = (0..world_size).map(|_| None).collect();

        // Lower rank connects to higher rank; higher rank accepts from lower rank.
        for peer in &all_peers {
            if peer.rank > rank {
                let mut s = connect_retry(&peer.tcp_addr)?;
                s.set_nodelay(true)?;
                s.write_all(&(rank as u32).to_le_bytes())?;
                s.flush()?;
                channels[peer.rank] = Some(PeerChannel {
                    stream: Mutex::new(s),
                });
            }
        }
        for _ in 0..rank {
            let (mut s, _) = listener.accept()?;
            s.set_nodelay(true)?;
            let mut rb = [0u8; 4];
            s.read_exact(&mut rb)?;
            let peer_rank = u32::from_le_bytes(rb) as usize;
            channels[peer_rank] = Some(PeerChannel {
                stream: Mutex::new(s),
            });
        }

        Ok(Self {
            rank,
            world_size,
            wire,
            peers: channels,
            stats: AtomicCommStats::default(),
        })
    }

    fn peer_send(&self, dst: usize, data: &[u8]) -> Result<()> {
        let ch = self.peers[dst]
            .as_ref()
            .ok_or_else(|| DistError::InvalidArg(format!("no tcp peer {dst}")))?;
        let mut s = ch.stream.lock().unwrap();
        s.write_all(data)?;
        s.flush()?;
        Ok(())
    }

    fn peer_recv(&self, src: usize, out: &mut [u8]) -> Result<()> {
        let ch = self.peers[src]
            .as_ref()
            .ok_or_else(|| DistError::InvalidArg(format!("no tcp peer {src}")))?;
        let mut s = ch.stream.lock().unwrap();
        s.read_exact(out)?;
        Ok(())
    }
}

fn local_ip_toward(remote: &str) -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect(remote).ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}

fn connect_retry(addr: &str) -> Result<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match TcpStream::connect(addr) {
            Ok(s) => return Ok(s),
            Err(err) => {
                if Instant::now() >= deadline {
                    return Err(DistError::Timeout(format!(
                        "tcp connect to {addr} timed out: {err}"
                    )));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

impl CommBackend for TcpComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        "tcp"
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let t0 = Instant::now();
        let n = data.len();
        let elem_sz = wire_elem_bytes(self.wire);
        let bytes_len = n * elem_sz;
        let mut send_buf = vec![0u8; bytes_len];
        pack_wire_floats(data, self.wire, &mut send_buf);
        unpack_wire_floats(&send_buf, self.wire, data);

        let mut recv_buf = vec![0u8; bytes_len];
        let mut tx = 0u64;
        let mut rx = 0u64;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            if self.rank < peer {
                self.peer_send(peer, &send_buf)?;
                self.peer_recv(peer, &mut recv_buf)?;
            } else {
                self.peer_recv(peer, &mut recv_buf)?;
                self.peer_send(peer, &send_buf)?;
            }
            add_wire_floats(&recv_buf, self.wire, data);
            tx += bytes_len as u64;
            rx += bytes_len as u64;
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let t0 = Instant::now();
        let mut send = [0u8; 8];
        send[0..4].copy_from_slice(&val.to_le_bytes());
        send[4..8].copy_from_slice(&idx.to_le_bytes());
        let mut recv = [0u8; 8];
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            if self.rank < peer {
                self.peer_send(peer, &send)?;
                self.peer_recv(peer, &mut recv)?;
            } else {
                self.peer_recv(peer, &mut recv)?;
                self.peer_send(peer, &send)?;
            }
            let pv = f32::from_le_bytes(recv[0..4].try_into().unwrap());
            let pi = u32::from_le_bytes(recv[4..8].try_into().unwrap());
            if pv > best_v || (pv == best_v && pi < best_i) {
                best_v = pv;
                best_i = pi;
            }
        }
        let n_peers = (self.world_size - 1) as u64;
        self.stats.record(
            true,
            n_peers * 8,
            n_peers * 8,
            t0.elapsed().as_micros() as u64,
        );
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
        let t0 = Instant::now();
        let bytes_len = n * 8;
        let mut send = vec![0u8; bytes_len];
        let mut recv = vec![0u8; bytes_len];
        for i in 0..n {
            send[i * 8..i * 8 + 4].copy_from_slice(&vals[i].to_le_bytes());
            send[i * 8 + 4..i * 8 + 8].copy_from_slice(&idxs[i].to_le_bytes());
            out[i] = (vals[i], idxs[i]);
        }
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            if self.rank < peer {
                self.peer_send(peer, &send)?;
                self.peer_recv(peer, &mut recv)?;
            } else {
                self.peer_recv(peer, &mut recv)?;
                self.peer_send(peer, &send)?;
            }
            for i in 0..n {
                let pv = f32::from_le_bytes(recv[i * 8..i * 8 + 4].try_into().unwrap());
                let pi = u32::from_le_bytes(recv[i * 8 + 4..i * 8 + 8].try_into().unwrap());
                if pv > out[i].0 || (pv == out[i].0 && pi < out[i].1) {
                    out[i] = (pv, pi);
                }
            }
        }
        let n_peers = (self.world_size - 1) as u64;
        self.stats.record(
            true,
            n_peers * (bytes_len as u64),
            n_peers * (bytes_len as u64),
            t0.elapsed().as_micros() as u64,
        );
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
        let bytes_len = n * elem_sz;
        let mut send_buf = vec![0u8; bytes_len];
        pack_wire_floats(send, self.wire, &mut send_buf);
        unpack_wire_floats(
            &send_buf,
            self.wire,
            &mut recv[self.rank * n..(self.rank + 1) * n],
        );
        let mut recv_buf = vec![0u8; bytes_len];
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            if self.rank < peer {
                self.peer_send(peer, &send_buf)?;
                self.peer_recv(peer, &mut recv_buf)?;
            } else {
                self.peer_recv(peer, &mut recv_buf)?;
                self.peer_send(peer, &send_buf)?;
            }
            unpack_wire_floats(&recv_buf, self.wire, &mut recv[peer * n..(peer + 1) * n]);
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.peer_send(peer, buf)?;
                }
            }
        } else {
            self.peer_recv(root, buf)?;
        }
        Ok(())
    }

    fn send_bytes(&self, dst_rank: usize, _tag: u64, data: &[u8]) -> Result<()> {
        self.peer_send(dst_rank, data)?;
        self.stats.record(false, data.len() as u64, 0, 0);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, _tag: u64, buf: &mut [u8]) -> Result<()> {
        self.peer_recv(src_rank, buf)?;
        self.stats.record(false, 0, buf.len() as u64, 0);
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        let mut b = [0x5Au8; 1];
        if self.rank == 0 {
            let mut ack = [0u8; 1];
            for peer in 1..self.world_size {
                self.peer_recv(peer, &mut ack)?;
            }
            for peer in 1..self.world_size {
                self.peer_send(peer, &b)?;
            }
        } else {
            self.peer_send(0, &b)?;
            self.peer_recv(0, &mut b)?;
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
    fn tcp_loopback_2node_allreduce_and_send_recv() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let addr = format!("127.0.0.1:{port}");

        let h0 = std::thread::spawn({
            let addr = addr.clone();
            move || {
                let c = TcpComm::connect(0, 2, &addr, WireDType::Bf16).unwrap();
                let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
                c.all_reduce_sum_f32(&mut v).unwrap();
                c.send_bytes(1, 77, &[10, 20, 30]).unwrap();
                let mut b = [0u8; 4];
                if c.rank() == 0 {
                    b = [1, 2, 3, 4];
                }
                c.broadcast_bytes(0, &mut b).unwrap();
                c.barrier().unwrap();
                (v, b)
            }
        });
        let h1 = std::thread::spawn({
            let addr = addr.clone();
            move || {
                let c = TcpComm::connect(1, 2, &addr, WireDType::Bf16).unwrap();
                let mut v = vec![4.0f32, 3.0, 2.0, 1.0];
                c.all_reduce_sum_f32(&mut v).unwrap();
                let mut rx = [0u8; 3];
                c.recv_bytes(0, 77, &mut rx).unwrap();
                assert_eq!(rx, [10, 20, 30]);
                let mut b = [0u8; 4];
                c.broadcast_bytes(0, &mut b).unwrap();
                c.barrier().unwrap();
                (v, b)
            }
        });
        let (v0, b0) = h0.join().unwrap();
        let (v1, b1) = h1.join().unwrap();
        assert_eq!(v0, vec![5.0, 5.0, 5.0, 5.0]);
        assert_eq!(v1, vec![5.0, 5.0, 5.0, 5.0]);
        assert_eq!(b0, [1, 2, 3, 4]);
        assert_eq!(b1, [1, 2, 3, 4]);
    }
}
