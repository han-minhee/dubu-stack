use super::comm::*;
use super::usb4_upgrade::*;
use crate::dist::bootstrap::BootstrapPeer;
use crate::dist::net::PeerLinkInfo;
use crate::dist::{
    CommBackend, CommStats, DistError, MAX_CMD_FRAME_BYTES, NodeCapability, Result, WireDType,
    add_wire_floats, encode_argmax_pair, pack_and_round_wire_floats, pack_argmax_batch,
    pack_wire_floats, reduce_argmax_batch, reduce_argmax_pair, sum_bf16_slices_to_bf16,
    unpack_wire_floats, validate_argmax_batch, wire_elem_bytes,
};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

fn resolve_relay_addr(relay_addr: &str, rank0_tcp_addr: &str) -> String {
    if let (Ok(mut rsa), Ok(r0sa)) = (
        relay_addr.parse::<SocketAddr>(),
        rank0_tcp_addr.parse::<SocketAddr>(),
    ) && rsa.ip().is_unspecified()
        && !r0sa.ip().is_unspecified()
    {
        rsa.set_ip(r0sa.ip());
        return rsa.to_string();
    }
    relay_addr.to_owned()
}

pub(super) fn spawn_pair_relay(
    listener: TcpListener,
    lo: usize,
    hi: usize,
    token: [u8; 16],
) -> Result<()> {
    std::thread::Builder::new()
        .name(format!("dubu-relay-{lo}-{hi}"))
        .spawn(move || {
            let _ = listener.set_nonblocking(true);
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut stream_lo: Option<TcpStream> = None;
            let mut stream_hi: Option<TcpStream> = None;
            while stream_lo.is_none() || stream_hi.is_none() {
                if Instant::now() >= deadline {
                    return;
                }
                match listener.accept() {
                    Ok((mut s, _)) => {
                        let _ = s.set_nonblocking(false);
                        let _ = s.set_nodelay(true);
                        let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                        let _ = s.set_write_timeout(Some(Duration::from_secs(5)));
                        let mut auth = [0u8; 20];
                        if s.read_exact(&mut auth).is_err() {
                            continue;
                        }
                        let peer_rank = u32::from_le_bytes(auth[0..4].try_into().unwrap()) as usize;
                        // Constant-time-style XOR fold for per-pair session token verification.
                        let diff = auth[4..20]
                            .iter()
                            .zip(token.iter())
                            .fold(0u8, |acc, (a, b)| acc | (a ^ b));
                        if diff != 0 {
                            continue;
                        }
                        if peer_rank == lo && stream_lo.is_none() {
                            stream_lo = Some(s);
                        } else if peer_rank == hi && stream_hi.is_none() {
                            stream_hi = Some(s);
                        }
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => return,
                }
            }
            let (Some(mut a), Some(mut b)) = (stream_lo, stream_hi) else {
                return;
            };
            // Signal both authenticated legs that the relay pair is established before splicing.
            if a.write_all(&[1u8]).is_err()
                || a.flush().is_err()
                || b.write_all(&[1u8]).is_err()
                || b.flush().is_err()
            {
                let _ = a.shutdown(Shutdown::Both);
                let _ = b.shutdown(Shutdown::Both);
                return;
            }
            let _ = a.set_read_timeout(None);
            let _ = a.set_write_timeout(None);
            let _ = b.set_read_timeout(None);
            let _ = b.set_write_timeout(None);
            let (Ok(mut a_rx), Ok(mut b_tx)) = (a.try_clone(), b.try_clone()) else {
                let _ = a.shutdown(Shutdown::Both);
                let _ = b.shutdown(Shutdown::Both);
                return;
            };
            let (Ok(a_err_shutdown), Ok(b_err_shutdown)) = (a.try_clone(), b.try_clone()) else {
                let _ = a.shutdown(Shutdown::Both);
                let _ = b.shutdown(Shutdown::Both);
                return;
            };
            let mut b_rx = b;
            let mut a_tx = a;
            let t_ab = std::thread::Builder::new()
                .name(format!("dubu-relay-{lo}to{hi}"))
                .spawn(move || {
                    if std::io::copy(&mut a_rx, &mut b_tx).is_err() {
                        let _ = a_rx.shutdown(Shutdown::Both);
                        let _ = b_tx.shutdown(Shutdown::Both);
                    } else {
                        let _ = b_tx.shutdown(Shutdown::Write);
                    }
                });
            let Ok(t_ab) = t_ab else {
                let _ = a_err_shutdown.shutdown(Shutdown::Both);
                let _ = b_err_shutdown.shutdown(Shutdown::Both);
                return;
            };
            if std::io::copy(&mut b_rx, &mut a_tx).is_err() {
                let _ = b_rx.shutdown(Shutdown::Both);
                let _ = a_tx.shutdown(Shutdown::Both);
            } else {
                let _ = a_tx.shutdown(Shutdown::Write);
            }
            let _ = t_ab.join();
        })
        .map(|_| ())
        .map_err(|e| DistError::Protocol(format!("failed to spawn relay thread {lo}<->{hi}: {e}")))
}

fn encode_relay_table(entries: &[(usize, usize, String, [u8; 16])]) -> Vec<u8> {
    let mut s = String::new();
    for (lo, hi, addr, tok) in entries {
        s.push_str(&format!("{lo},{hi},{},{addr}\n", hex::encode(tok)));
    }
    s.into_bytes()
}

fn decode_relay_table(bytes: &[u8]) -> Result<Vec<(usize, usize, String, [u8; 16])>> {
    let text = std::str::from_utf8(bytes)
        .map_err(|e| DistError::Protocol(format!("invalid relay table utf8: {e}")))?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let mut parts = line.splitn(4, ',');
        let lo = parts
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| DistError::Protocol(format!("bad relay entry: {line}")))?;
        let hi = parts
            .next()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| DistError::Protocol(format!("bad relay entry: {line}")))?;
        let tok_hex = parts
            .next()
            .filter(|v| v.len() == 32)
            .ok_or_else(|| DistError::Protocol(format!("bad relay token: {line}")))?;
        let tok_vec = hex::decode(tok_hex)
            .map_err(|e| DistError::Protocol(format!("invalid relay token hex: {e}")))?;
        let token: [u8; 16] = tok_vec
            .try_into()
            .map_err(|_| DistError::Protocol("relay token must be 16 bytes".into()))?;
        let addr = parts
            .next()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| DistError::Protocol(format!("bad relay entry: {line}")))?;
        out.push((lo, hi, addr.to_owned(), token));
    }
    Ok(out)
}

pub(super) fn local_ip_toward(remote: &str) -> Option<String> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect(remote).ok()?;
    Some(s.local_addr().ok()?.ip().to_string())
}
pub(super) fn connect_retry_timeout(addr: &str, timeout: Duration) -> Result<TcpStream> {
    let sa: SocketAddr = match addr.parse() {
        Ok(sa) => sa,
        Err(_) => addr
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| DistError::InvalidArg(format!("unresolvable tcp address {addr}")))?,
    };
    let deadline = Instant::now() + timeout;
    loop {
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            return Err(DistError::Timeout(format!(
                "tcp connect to {addr} timed out"
            )));
        }
        match TcpStream::connect_timeout(&sa, rem) {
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
pub(super) type BaseMeshPeers = (Vec<Option<(TcpStream, bool)>>, Vec<bool>);

pub(super) fn establish_base_mesh(
    rank: usize,
    world_size: usize,
    listener: &TcpListener,
    all_peers: &[BootstrapPeer],
    ctrl: &crate::dist::bootstrap::BootstrapCtrl,
    io_timeout: Duration,
    allow_forward_dial: bool,
) -> Result<BaseMeshPeers> {
    listener.set_nonblocking(true)?;
    let mut raw_peers: Vec<Option<(TcpStream, bool)>> = (0..world_size).map(|_| None).collect();
    let mut relayed = vec![false; world_size];
    let mut forward_ok = vec![0u8; world_size];

    // Phase 1: lower rank tries connecting to higher rank with a short timeout so
    // Windows Defender Firewall drops fail fast (~1.5s) and trigger reverse-dial fallback.
    if allow_forward_dial {
        for peer in all_peers {
            if peer.rank > rank
                && let Ok(mut s) =
                    connect_retry_timeout(&peer.tcp_addr, Duration::from_millis(1500))
            {
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(io_timeout))?;
                s.set_write_timeout(Some(io_timeout))?;
                s.write_all(&(rank as u32).to_le_bytes())?;
                s.flush()?;
                raw_peers[peer.rank] = Some((s, true));
                forward_ok[peer.rank] = 1;
            }
        }
    }

    let all_fwd = ctrl.all_gather_bytes(&forward_ok)?;

    // Phase 2: higher rank reverse-dials any lower rank whose forward connect failed.
    // Non-hub peer pairs (`lo >= 1`) use a short timeout so mutually firewalled workers
    // (e.g. win01 <-> win02 on Windows Public profile) fall back cleanly to rank-0 splice relay.
    let mut reverse_ok = vec![0u8; world_size];
    for lo in 0..rank {
        if all_fwd
            .get(lo)
            .and_then(|row| row.get(rank))
            .copied()
            .unwrap_or(0)
            == 0
        {
            let timeout = if lo == 0 {
                Duration::from_secs(10)
            } else {
                Duration::from_millis(1500)
            };
            match connect_retry_timeout(&all_peers[lo].tcp_addr, timeout) {
                Ok(mut s) => {
                    s.set_nodelay(true)?;
                    s.set_read_timeout(Some(io_timeout))?;
                    s.set_write_timeout(Some(io_timeout))?;
                    s.write_all(&(rank as u32).to_le_bytes())?;
                    s.flush()?;
                    raw_peers[lo] = Some((s, true));
                    reverse_ok[lo] = 1;
                }
                Err(err) if lo == 0 => return Err(err),
                Err(_) => {}
            }
        }
    }

    let all_rev = ctrl.all_gather_bytes(&reverse_ok)?;

    let expected_accepts = (0..rank)
        .filter(|&lo| {
            all_fwd
                .get(lo)
                .and_then(|row| row.get(rank))
                .copied()
                .unwrap_or(0)
                == 1
        })
        .count()
        + (rank + 1..world_size)
            .filter(|&hi| {
                forward_ok[hi] == 0
                    && all_rev
                        .get(hi)
                        .and_then(|row| row.get(rank))
                        .copied()
                        .unwrap_or(0)
                        == 1
            })
            .count();

    let accept_deadline = Instant::now() + io_timeout;
    let mut accepted = 0usize;
    while accepted < expected_accepts {
        let (mut s, peer_addr) = match listener.accept() {
            Ok(pair) => pair,
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= accept_deadline {
                    return Err(DistError::Timeout(format!(
                        "tcp rank {rank} timed out waiting for {expected_accepts} peers (got {accepted})"
                    )));
                }
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(err) => return Err(err.into()),
        };
        s.set_nonblocking(false)?;
        s.set_nodelay(true)?;
        s.set_read_timeout(Some(Duration::from_secs(10)))?;
        let mut rb = [0u8; 4];
        if let Err(err) = s.read_exact(&mut rb) {
            eprintln!("[dubu-dist] ignoring invalid tcp probe from {peer_addr}: {err}");
            continue;
        }
        let peer_rank = u32::from_le_bytes(rb) as usize;
        if peer_rank >= world_size || peer_rank == rank || raw_peers[peer_rank].is_some() {
            eprintln!(
                "[dubu-dist] ignoring unexpected/duplicate tcp peer rank {peer_rank} from {peer_addr}"
            );
            continue;
        }
        s.set_read_timeout(Some(io_timeout))?;
        s.set_write_timeout(Some(io_timeout))?;
        raw_peers[peer_rank] = Some((s, false));
        accepted += 1;
    }

    // Phase 3: for mutually unreachable worker pairs (`1 <= lo < hi`), relay transparently
    // through rank 0 (which is guaranteed reachable by every rank, e.g. macOS USB4 hub).
    let mut blocked_pairs = Vec::new();
    for lo in 1..world_size {
        for hi in (lo + 1)..world_size {
            let fwd = all_fwd
                .get(lo)
                .and_then(|row| row.get(hi))
                .copied()
                .unwrap_or(0);
            let rev = all_rev
                .get(hi)
                .and_then(|row| row.get(lo))
                .copied()
                .unwrap_or(0);
            if fwd == 0 && rev == 0 {
                blocked_pairs.push((lo, hi));
            }
        }
    }

    if !blocked_pairs.is_empty() {
        let local_relay_bytes = if rank == 0 {
            let bind_ip = listener.local_addr()?.ip();
            let mut entries = Vec::with_capacity(blocked_pairs.len());
            for &(lo, hi) in &blocked_pairs {
                let rl = TcpListener::bind(SocketAddr::new(bind_ip, 0))?;
                let r_addr = rl.local_addr()?.to_string();
                let token = *uuid::Uuid::new_v4().as_bytes();
                eprintln!("[dubu-dist] rank 0 relaying blocked edge {lo}<->{hi} via {r_addr}");
                spawn_pair_relay(rl, lo, hi, token)?;
                entries.push((lo, hi, r_addr, token));
            }
            encode_relay_table(&entries)
        } else {
            Vec::new()
        };
        let gathered_relays = ctrl.all_gather_bytes(&local_relay_bytes)?;
        let entries = decode_relay_table(&gathered_relays[0])?;
        let rank0_addr = all_peers.first().map(|p| p.tcp_addr.as_str()).unwrap_or("");
        for (lo, hi, raw_addr, token) in entries {
            if rank == lo || rank == hi {
                let peer = if rank == lo { hi } else { lo };
                let dial_addr = resolve_relay_addr(&raw_addr, rank0_addr);
                let mut s = connect_retry_timeout(&dial_addr, Duration::from_secs(10))?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(Duration::from_secs(35)))?;
                s.set_write_timeout(Some(io_timeout))?;
                let mut auth = [0u8; 20];
                auth[0..4].copy_from_slice(&(rank as u32).to_le_bytes());
                auth[4..20].copy_from_slice(&token);
                s.write_all(&auth)?;
                s.flush()?;
                let mut ready = [0u8; 1];
                s.read_exact(&mut ready)?;
                if ready[0] != 1 {
                    return Err(DistError::Protocol(format!(
                        "rank 0 relay rejected edge {lo}<->{hi} (ack={})",
                        ready[0]
                    )));
                }
                s.set_read_timeout(Some(io_timeout))?;
                raw_peers[peer] = Some((s, rank == lo));
                relayed[peer] = true;
            }
        }
    }

    Ok((raw_peers, relayed))
}
impl CommBackend for TcpComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn transport_name(&self) -> &'static str {
        self.transport_label
    }

    fn wire_dtype(&self) -> WireDType {
        self.wire
    }

    fn peer_capabilities(&self) -> &[NodeCapability] {
        &self.capabilities
    }

    fn peer_links(&self) -> &[PeerLinkInfo] {
        &self.peer_links
    }

    fn all_reduce_sum_f32(&self, data: &mut [f32]) -> Result<()> {
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let elem_sz = wire_elem_bytes(self.wire);
        let max_chunk = ALLREDUCE_CHUNK_ELEMS.min(data.len().max(1));
        if coll.send.len() < max_chunk * elem_sz {
            coll.send.resize(max_chunk * elem_sz, 0);
        }
        if coll.recv.len() < max_chunk * elem_sz {
            coll.recv.resize(max_chunk * elem_sz, 0);
        }
        if coll.acc.len() < max_chunk {
            coll.acc.resize(max_chunk, 0.0);
        }

        let mut tx = 0u64;
        let mut rx = 0u64;
        for chunk in data.chunks_mut(ALLREDUCE_CHUNK_ELEMS) {
            let cn = chunk.len();
            let bytes_len = cn * elem_sz;
            pack_and_round_wire_floats(
                chunk,
                self.wire,
                &mut coll.send[..bytes_len],
                &mut coll.acc[..cn],
            );
            for peer in 0..self.world_size {
                if peer == self.rank {
                    continue;
                }
                self.peer_exchange_tagged(
                    peer,
                    TCP_TAG_ALLREDUCE_SUM,
                    &coll.send[..bytes_len],
                    &mut coll.recv[..bytes_len],
                )?;
                add_wire_floats(&coll.recv[..bytes_len], self.wire, &mut coll.acc[..cn]);
                tx += bytes_len as u64;
                rx += bytes_len as u64;
            }
            chunk.copy_from_slice(&coll.acc[..cn]);
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn all_reduce_argmax(&self, val: f32, idx: u32) -> Result<(f32, u32)> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let send = encode_argmax_pair(val, idx);
        let mut recv = [0u8; 8];
        let mut best_v = val;
        let mut best_i = idx;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(peer, TCP_TAG_ALLREDUCE_ARGMAX, &send, &mut recv)?;
            reduce_argmax_pair(&recv, &mut best_v, &mut best_i);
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
        let n = validate_argmax_batch(vals, idxs, out)?;
        if n == 0 {
            return Ok(());
        }
        if n == 1 {
            out[0] = self.all_reduce_argmax(vals[0], idxs[0])?;
            return Ok(());
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let bytes_len = n * 8;
        if coll.send.len() < bytes_len {
            coll.send.resize(bytes_len, 0);
        }
        if coll.recv.len() < bytes_len {
            coll.recv.resize(bytes_len, 0);
        }
        pack_argmax_batch(vals, idxs, out, &mut coll.send[..bytes_len]);
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLREDUCE_ARGMAX_BATCH,
                &coll.send[..bytes_len],
                &mut coll.recv[..bytes_len],
            )?;
            reduce_argmax_batch(&coll.recv[..bytes_len], out);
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
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let elem_sz = wire_elem_bytes(self.wire);
        let bytes_len = n * elem_sz;
        if coll.send.len() < bytes_len {
            coll.send.resize(bytes_len, 0);
        }
        if coll.recv.len() < bytes_len {
            coll.recv.resize(bytes_len, 0);
        }
        pack_wire_floats(send, self.wire, &mut coll.send[..bytes_len]);
        unpack_wire_floats(
            &coll.send[..bytes_len],
            self.wire,
            &mut recv[self.rank * n..(self.rank + 1) * n],
        );
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLGATHER,
                &coll.send[..bytes_len],
                &mut coll.recv[..bytes_len],
            )?;
            unpack_wire_floats(
                &coll.recv[..bytes_len],
                self.wire,
                &mut recv[peer * n..(peer + 1) * n],
            );
        }
        Ok(())
    }

    fn broadcast_bytes(&self, root: usize, buf: &mut [u8]) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    self.peer_send_tagged(peer, TCP_TAG_BROADCAST, buf)?;
                }
            }
        } else {
            self.peer_recv_tagged(root, TCP_TAG_BROADCAST, buf)?;
        }
        Ok(())
    }

    fn broadcast_cmd_vec(&self, root: usize, data: Vec<u8>) -> Result<Vec<u8>> {
        if self.rank == root && data.len() > MAX_CMD_FRAME_BYTES {
            return Err(DistError::Protocol(format!(
                "command frame {} exceeds max {MAX_CMD_FRAME_BYTES}",
                data.len()
            )));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        if self.rank == root {
            for peer in 0..self.world_size {
                if peer != root {
                    let ch = self.peer_channel(peer)?;
                    let mut tx =
                        ch.primary.tx.lock().map_err(|_| {
                            DistError::Protocol("tcp peer tx mutex poisoned".into())
                        })?;
                    Self::write_framed(&mut tx, TCP_TAG_CMD_FRAME, &data)?;
                }
            }
            Ok(data)
        } else {
            let ch = self.peer_channel(root)?;
            let mut rx = ch
                .primary
                .rx
                .lock()
                .map_err(|_| DistError::Protocol("tcp peer rx mutex poisoned".into()))?;
            Self::read_framed_alloc(&mut rx, root, TCP_TAG_CMD_FRAME, MAX_CMD_FRAME_BYTES, true)
        }
    }

    fn send_bytes(&self, dst_rank: usize, tag: u64, data: &[u8]) -> Result<()> {
        let t0 = Instant::now();
        self.peer_send_tagged(dst_rank, tag, data)?;
        self.stats
            .record(false, data.len() as u64, 0, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn recv_bytes(&self, src_rank: usize, tag: u64, buf: &mut [u8]) -> Result<()> {
        let t0 = Instant::now();
        self.peer_recv_tagged(src_rank, tag, buf)?;
        self.stats
            .record(false, 0, buf.len() as u64, t0.elapsed().as_micros() as u64);
        Ok(())
    }

    fn barrier(&self) -> Result<()> {
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let b = [0x5Au8; 1];
        if self.rank == 0 {
            let mut ack = [0u8; 1];
            for peer in 1..self.world_size {
                self.peer_recv_tagged(peer, TCP_TAG_BARRIER, &mut ack)?;
                if ack[0] != 0x5A {
                    return Err(DistError::Protocol(format!(
                        "unexpected tcp barrier ack 0x{:02X} from peer {peer}",
                        ack[0]
                    )));
                }
            }
            for peer in 1..self.world_size {
                self.peer_send_tagged(peer, TCP_TAG_BARRIER, &b)?;
            }
        } else {
            let mut ack = [0u8; 1];
            self.peer_send_tagged(0, TCP_TAG_BARRIER, &b)?;
            self.peer_recv_tagged(0, TCP_TAG_BARRIER, &mut ack)?;
            if ack[0] != 0x5A {
                return Err(DistError::Protocol(format!(
                    "unexpected tcp barrier ack 0x{:02X} from rank 0",
                    ack[0]
                )));
            }
        }
        Ok(())
    }

    fn exchange_peer_bytes(&self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        if self.world_size != 2 {
            return Err(DistError::Unsupported(
                "exchange_peer_bytes requires world_size == 2".into(),
            ));
        }
        let _coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer = 1 - self.rank;
        self.peer_exchange_tagged(peer, TCP_TAG_ALLREDUCE_BF16_PEERS, send, recv)?;
        self.stats.record(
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
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let t0 = Instant::now();
        let peer = 1 - self.rank;
        let nbytes = send.len();
        if coll.recv.len() < nbytes {
            coll.recv.resize(nbytes, 0);
        }
        self.peer_exchange_tagged(
            peer,
            TCP_TAG_ALLREDUCE_BF16_PEERS,
            send,
            &mut coll.recv[..nbytes],
        )?;
        self.stats.record(
            true,
            nbytes as u64,
            nbytes as u64,
            t0.elapsed().as_micros() as u64,
        );
        on_recv(&coll.recv[..nbytes]);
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
        if self.world_size == 2 {
            return self.exchange_peer_bytes_in_place_recv(send_bf16, on_peer_sum);
        }
        let mut coll = self
            .collective_lock
            .lock()
            .map_err(|_| DistError::Protocol("tcp collective mutex poisoned".into()))?;
        let coll = &mut *coll;
        let t0 = Instant::now();
        let nbytes = send_bf16.len();
        let n_peers = self.world_size.saturating_sub(1);
        if coll.peer_bufs.len() < n_peers {
            coll.peer_bufs.resize_with(n_peers, Vec::new);
        }
        let mut tx = 0u64;
        let mut rx = 0u64;
        let mut slot = 0usize;
        for peer in 0..self.world_size {
            if peer == self.rank {
                continue;
            }
            let rbuf = &mut coll.peer_bufs[slot];
            if rbuf.len() < nbytes {
                rbuf.resize(nbytes, 0);
            }
            self.peer_exchange_tagged(
                peer,
                TCP_TAG_ALLREDUCE_BF16_PEERS,
                send_bf16,
                &mut rbuf[..nbytes],
            )?;
            tx += nbytes as u64;
            rx += nbytes as u64;
            slot += 1;
        }
        self.stats
            .record(true, tx, rx, t0.elapsed().as_micros() as u64);
        if coll.sum_buf.len() < nbytes {
            coll.sum_buf.resize(nbytes, 0);
        }
        let slices: Vec<&[u8]> = coll.peer_bufs[..slot]
            .iter()
            .map(|v| &v[..nbytes])
            .collect();
        sum_bf16_slices_to_bf16(&slices, &mut coll.sum_buf[..nbytes]);
        on_peer_sum(&coll.sum_buf[..nbytes]);
        Ok(())
    }

    fn stats(&self) -> CommStats {
        self.stats.snapshot()
    }

    fn reset_stats(&self) {
        self.stats.reset();
    }
}
