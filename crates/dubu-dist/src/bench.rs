use std::time::Instant;

#[allow(unused_imports)]
use super::command::*;
#[allow(unused_imports)]
use super::types::*;
#[allow(unused_imports)]
use super::wire::*;
#[allow(unused_imports)]
use crate::*;

#[derive(Debug, Clone)]
pub struct RdmaBenchRow {
    pub elems: usize,
    pub wire_bytes: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub bw_gbs: f64,
}

/// Measure collective `all_reduce_sum_f32` latency and bandwidth across payloads.
pub fn bench_allreduce(
    comm: &dyn CommBackend,
    elem_counts: &[usize],
    iters: usize,
) -> Result<Vec<RdmaBenchRow>> {
    let iters = iters.max(1);
    let mut rows = Vec::with_capacity(elem_counts.len());
    let elem_sz = wire_elem_bytes(comm.wire_dtype());
    for &n in elem_counts {
        let mut buf: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
        // Warmup
        for _ in 0..5 {
            comm.all_reduce_sum_f32(&mut buf)?;
        }
        comm.barrier()?;
        let mut lats = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            comm.all_reduce_sum_f32(&mut buf)?;
            lats.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        lats.sort_by(f64::total_cmp);
        let p50 = lats[lats.len() / 2];
        let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
        let wire_bytes = n * elem_sz;
        let bw_gbs = (wire_bytes as f64) / (p50 * 1e-6) / 1e9;
        rows.push(RdmaBenchRow {
            elems: n,
            wire_bytes,
            p50_us: p50,
            p95_us: p95,
            bw_gbs,
        });
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct P2pBenchRow {
    pub bytes: usize,
    pub half_rtt_us: f64,
    pub p95_half_rtt_us: f64,
    pub fwd_bw_gbs: f64,
    pub rev_bw_gbs: f64,
}

/// Measure point-to-point activation ping-pong latency (half-RTT) and directional streaming bandwidth
/// between rank 0 and rank 1 (other ranks participate in barriers).
pub fn bench_p2p_activations(
    comm: &dyn CommBackend,
    byte_sizes: &[usize],
    iters: usize,
) -> Result<Vec<P2pBenchRow>> {
    if comm.world_size() < 2 {
        return Err(DistError::InvalidArg(
            "bench_p2p_activations requires world_size >= 2".into(),
        ));
    }
    const P2P_BENCH_TAG: u64 = 0x5032_5042;
    const P2P_ACK_TAG: u64 = 0x5032_5043;
    let iters = iters.max(1);
    let bw_iters = (iters / 4).clamp(4, 16);
    let rank = comm.rank();
    let mut rows = Vec::with_capacity(byte_sizes.len());

    for &nbytes in byte_sizes {
        let mut lats = Vec::with_capacity(iters);
        let mut fwd_bw_gbs = 0.0f64;
        let mut rev_bw_gbs = 0.0f64;

        if rank == 0 || rank == 1 {
            let send = vec![0x5Au8; nbytes];
            let mut recv = vec![0u8; nbytes];
            let mut ack = [0u8; 1];

            for _ in 0..3 {
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
            }
            for _ in 0..iters {
                let t0 = Instant::now();
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
                lats.push((t0.elapsed().as_secs_f64() * 1e6) * 0.5);
            }

            // Rank 0 -> Rank 1 sustained unidirectional streaming
            for _ in 0..2 {
                if rank == 0 {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(1, P2P_ACK_TAG, &mut ack)?;
                } else {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(0, P2P_ACK_TAG, &[1])?;
                }
            }
            let t_fwd = Instant::now();
            if rank == 0 {
                for _ in 0..bw_iters {
                    comm.send_bytes(1, P2P_BENCH_TAG, &send)?;
                }
                comm.recv_bytes(1, P2P_ACK_TAG, &mut ack)?;
            } else {
                for _ in 0..bw_iters {
                    comm.recv_bytes(0, P2P_BENCH_TAG, &mut recv)?;
                }
                comm.send_bytes(0, P2P_ACK_TAG, &[1])?;
            }
            let fwd_secs = t_fwd.elapsed().as_secs_f64();
            if fwd_secs > 0.0 {
                fwd_bw_gbs = ((nbytes * bw_iters) as f64) / fwd_secs / 1e9;
            }

            // Rank 1 -> Rank 0 sustained unidirectional streaming
            for _ in 0..2 {
                if rank == 1 {
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                    comm.recv_bytes(0, P2P_ACK_TAG, &mut ack)?;
                } else {
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                    comm.send_bytes(1, P2P_ACK_TAG, &[1])?;
                }
            }
            let t_rev = Instant::now();
            if rank == 1 {
                for _ in 0..bw_iters {
                    comm.send_bytes(0, P2P_BENCH_TAG, &send)?;
                }
                comm.recv_bytes(0, P2P_ACK_TAG, &mut ack)?;
            } else {
                for _ in 0..bw_iters {
                    comm.recv_bytes(1, P2P_BENCH_TAG, &mut recv)?;
                }
                comm.send_bytes(1, P2P_ACK_TAG, &[1])?;
            }
            let rev_secs = t_rev.elapsed().as_secs_f64();
            if rev_secs > 0.0 {
                rev_bw_gbs = ((nbytes * bw_iters) as f64) / rev_secs / 1e9;
            }
        }

        comm.barrier()?;
        if rank == 0 {
            lats.sort_by(f64::total_cmp);
            let p50 = lats[lats.len() / 2];
            let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
            rows.push(P2pBenchRow {
                bytes: nbytes,
                half_rtt_us: p50,
                p95_half_rtt_us: p95,
                fwd_bw_gbs,
                rev_bw_gbs,
            });
        }
    }
    Ok(rows)
}

#[derive(Debug, Clone)]
pub struct RawExchangeBenchRow {
    pub bytes: usize,
    pub p50_us: f64,
    pub p95_us: f64,
    pub bidir_bw_gbs: f64,
}

/// Measure full-duplex raw-byte `exchange_all_peers_bf16_sum_in_place` latency and bidirectional
/// wire bandwidth (the exact transport primitive used by GPU Tensor Parallel AllReduce).
pub fn bench_raw_exchange(
    comm: &dyn CommBackend,
    byte_sizes: &[usize],
    iters: usize,
) -> Result<Vec<RawExchangeBenchRow>> {
    let iters = iters.max(1);
    let mut rows = Vec::with_capacity(byte_sizes.len());
    for &nbytes in byte_sizes {
        let send = vec![0x3Cu8; nbytes];
        let mut sink = 0u8;
        for _ in 0..5 {
            comm.exchange_all_peers_bf16_sum_in_place(&send, &mut |rx| {
                if let Some(&b) = rx.first() {
                    sink ^= b;
                }
            })?;
        }
        comm.barrier()?;
        let mut lats = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            comm.exchange_all_peers_bf16_sum_in_place(&send, &mut |rx| {
                if let Some(&b) = rx.first() {
                    sink ^= b;
                }
            })?;
            lats.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        std::hint::black_box(sink);
        lats.sort_by(f64::total_cmp);
        let p50 = lats[lats.len() / 2];
        let p95 = lats[((lats.len() * 95) / 100).min(lats.len() - 1)];
        // Full-duplex bidirectional aggregate bytes moved per exchange (TX + RX).
        let bidir_bw_gbs = ((nbytes * 2) as f64) / (p50 * 1e-6) / 1e9;
        rows.push(RawExchangeBenchRow {
            bytes: nbytes,
            p50_us: p50,
            p95_us: p95,
            bidir_bw_gbs,
        });
    }
    Ok(rows)
}
