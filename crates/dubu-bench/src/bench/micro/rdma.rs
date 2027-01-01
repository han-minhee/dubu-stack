use anyhow::{Context, Result};
use dubu_dist::dist::{DistConfig, ParallelMode};

pub fn run_rdma_bench(iters: usize, mut dist_cfg: DistConfig) -> Result<()> {
    if dist_cfg.world_size >= 2 && dist_cfg.mode == ParallelMode::None {
        dist_cfg.mode = ParallelMode::Auto;
    }
    let usb4_ifaces =
        dubu_dist::dist::net::discover_usb4_interfaces_with_override(dist_cfg.usb4_addr.as_deref());
    let node_name = dubu_dist::dist::net::local_hostname(&format!("rank-{}", dist_cfg.rank));
    let local_cap = dubu_dist::dist::NodeCapability {
        node_name,
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        has_usb4_ip: !usb4_ifaces.is_empty(),
        usb4_link_gbps: usb4_ifaces
            .iter()
            .map(|i| i.link_speed_gbps)
            .fold(0.0f64, f64::max),
        ..dubu_dist::dist::NodeCapability::default()
    };
    let comm = dubu_dist::dist::init_comm_with_capability(&dist_cfg, Some(local_cap))?
        .context("bench rdma requires --world-size >= 2")?;
    if comm.rank() == 0 {
        println!(
            "=== Cluster Links (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for (r, cap) in comm.peer_capabilities().iter().enumerate() {
            println!(
                "  rank {r}: {} [{}/{}] usb4_rdma={} usb4_ip={} ({:.1} Gbps)",
                cap.node_name,
                if cap.os.is_empty() {
                    "?"
                } else {
                    cap.os.as_str()
                },
                if cap.arch.is_empty() {
                    "?"
                } else {
                    cap.arch.as_str()
                },
                cap.has_usb4_rdma,
                cap.has_usb4_ip,
                cap.usb4_link_gbps
            );
        }
        for link in comm.peer_links() {
            println!(
                "  link -> peer {}: kind={} {} -> {} (stripes={}, speed={:.1} Gbps)",
                link.peer_rank,
                link.kind.as_str(),
                link.local_addr,
                link.remote_addr,
                link.stripes,
                link.link_speed_gbps
            );
        }
    }
    let rows = dubu_dist::dist::bench_allreduce(
        &*comm,
        &[3072, 6144, 32768, 262144, 1_572_864, 4_194_304],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== AllReduce Benchmark (transport={}, wire={:?}, world={}) ===",
            comm.transport_name(),
            comm.wire_dtype(),
            comm.world_size()
        );
        for r in rows {
            println!(
                "  elems={:<8} wire={:>9} B | p50={:8.1} us | p95={:8.1} us | bw={:6.2} GB/s",
                r.elems, r.wire_bytes, r.p50_us, r.p95_us, r.bw_gbs
            );
        }
    }
    let raw_rows = dubu_dist::dist::bench_raw_exchange(
        &*comm,
        &[6144, 20480, 65536, 262144, 1_048_576, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== Raw BF16 Full-Duplex Exchange Benchmark (TP wire primitive, transport={}) ===",
            comm.transport_name()
        );
        for r in raw_rows {
            println!(
                "  bytes={:>9} B | p50={:8.1} us | p95={:8.1} us | bidir_bw={:6.2} GB/s",
                r.bytes, r.p50_us, r.p95_us, r.bidir_bw_gbs
            );
        }
    }
    let p2p_rows = dubu_dist::dist::bench_p2p_activations(
        &*comm,
        &[64, 8192, 16384, 262144, 4_194_304, 16_777_216],
        iters,
    )?;
    if comm.rank() == 0 {
        println!(
            "\n=== P2P Activation Benchmark (rank 0 <-> rank 1, transport={}) ===",
            comm.transport_name()
        );
        for r in p2p_rows {
            println!(
                "  bytes={:>9} B | half_rtt p50={:8.1} us p95={:8.1} us | 0->1={:5.2} GB/s | 1->0={:5.2} GB/s",
                r.bytes, r.half_rtt_us, r.p95_half_rtt_us, r.fwd_bw_gbs, r.rev_bw_gbs
            );
        }
    }
    comm.barrier()?;
    Ok(())
}
