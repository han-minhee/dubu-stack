use crate::dist::hetero::NodeCapability;
use crate::dist::types::{
    CommBackend, DistConfig, DistError, ParallelMode, Result, TransportKind, WireDType,
};
#[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
use crate::dist::usb4;
use crate::dist::{hybrid, nd2, tcp};
use std::sync::Arc;

/// Compute `(half_cap, slot_cap)` non-overlapping ping-pong RDMA receive layout for `world_size` ranks.
#[inline]
pub fn peer_slot_layout(
    recv_mr_len: usize,
    peer_mr_len: usize,
    world_size: usize,
) -> (usize, usize) {
    let half_cap = recv_mr_len.min(peer_mr_len) / 2;
    let slot_cap = if world_size <= 2 {
        half_cap
    } else {
        (half_cap / world_size.max(1)) & !1usize
    };
    (half_cap, slot_cap)
}

/// Non-overlapping receive-buffer byte offset for `(rank_idx, slot ∈ {0, 1})`.
#[inline]
pub fn peer_slot_offset(rank_idx: usize, slot: usize, slot_cap: usize) -> usize {
    (rank_idx * 2 + (slot & 1)) * slot_cap
}

#[inline]
pub fn f32_to_bf16_bits_fast(v: f32) -> u16 {
    let bits = v.to_bits();
    // Branchless select: preserve NaN payload with quiet bit forced; match IEEE-754 RNE for
    // finite/inf/subnormal values. Keeping the NaN check out of a branch lets the pack/add loops
    // auto-vectorize.
    let is_nan = (bits & 0x7FFF_FFFF) > 0x7F80_0000;
    let nan_bits = ((bits >> 16) as u16) | 0x0040;
    let rounding_bias = 0x7FFFu32.wrapping_add((bits >> 16) & 1);
    let rounded_bits = (bits.wrapping_add(rounding_bias) >> 16) as u16;
    let mask = 0u16.wrapping_sub(is_nan as u16);
    (nan_bits & mask) | (rounded_bits & !mask)
}

#[inline]
pub fn bf16_bits_to_f32_fast(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Sum zero or more peer BF16 byte slices in F32 precision and pack the result into `out` as BF16.
pub fn sum_bf16_slices_to_bf16(slices: &[&[u8]], out: &mut [u8]) {
    if out.is_empty() || slices.is_empty() {
        out.fill(0);
        return;
    }
    if slices.len() == 1 {
        let copy_len = out.len().min(slices[0].len());
        out[..copy_len].copy_from_slice(&slices[0][..copy_len]);
        return;
    }
    if slices.len() == 2 {
        let n_bytes = out.len().min(slices[0].len()).min(slices[1].len());
        for ((dst, a), b) in out[..n_bytes]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(slices[0][..n_bytes].as_chunks::<2>().0.iter())
            .zip(slices[1][..n_bytes].as_chunks::<2>().0.iter())
        {
            let va = bf16_bits_to_f32_fast(u16::from_le_bytes(*a));
            let vb = bf16_bits_to_f32_fast(u16::from_le_bytes(*b));
            *dst = f32_to_bf16_bits_fast(va + vb).to_le_bytes();
        }
        return;
    }
    let n_elems = out.len() / 2;
    for s in slices {
        debug_assert_eq!(s.len(), n_elems * 2);
    }
    // Accumulate each output element across peer slices in place: no scratch allocation,
    // same per-element summation order as a slice-major loop.
    for (idx, dst) in out[..n_elems * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut sum = 0.0f32;
        for s in slices {
            if let Some(c) = s.as_chunks::<2>().0.get(idx) {
                sum += bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
            }
        }
        *dst = f32_to_bf16_bits_fast(sum).to_le_bytes();
    }
}

/// Encode `[f32]` into wire bytes (`F32` or `BF16` little-endian) and simultaneously write
/// wire-rounded `[f32]` into `rounded_dst` in a single pass.
#[inline]
pub fn pack_and_round_wire_floats(
    src: &[f32],
    wire: WireDType,
    wire_dst: &mut [u8],
    rounded_dst: &mut [f32],
) {
    debug_assert_eq!(src.len(), rounded_dst.len());
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(wire_dst.len(), src.len() * 4);
            for ((c, &v), r) in wire_dst
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(src.iter())
                .zip(rounded_dst.iter_mut())
            {
                *c = v.to_le_bytes();
                *r = v;
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(wire_dst.len(), src.len() * 2);
            for ((c, &v), r) in wire_dst
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(src.iter())
                .zip(rounded_dst.iter_mut())
            {
                let b = f32_to_bf16_bits_fast(v);
                *c = b.to_le_bytes();
                *r = bf16_bits_to_f32_fast(b);
            }
        }
    }
}

/// Encode `[f32]` into wire bytes (`F32` or `BF16` little-endian) and overwrite the input with
/// the wire-rounded `f32` values in one pass (avoids a second pass over the in-flight send MR).
#[inline]
pub fn pack_and_round_wire_floats_in_place(data: &mut [f32], wire: WireDType, wire_dst: &mut [u8]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(wire_dst.len(), data.len() * 4);
            for (&v, c) in data.iter().zip(wire_dst.as_chunks_mut::<4>().0.iter_mut()) {
                *c = v.to_le_bytes();
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(wire_dst.len(), data.len() * 2);
            for (v, c) in data
                .iter_mut()
                .zip(wire_dst.as_chunks_mut::<2>().0.iter_mut())
            {
                let b = f32_to_bf16_bits_fast(*v);
                *c = b.to_le_bytes();
                *v = bf16_bits_to_f32_fast(b);
            }
        }
    }
}

/// Encode `[f32]` into wire bytes (`F32` or `BF16` little-endian).
#[inline]
pub fn pack_wire_floats(src: &[f32], wire: WireDType, dst: &mut [u8]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(dst.len(), src.len() * 4);
            for (c, &v) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
                *c = v.to_le_bytes();
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(dst.len(), src.len() * 2);
            for (c, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                *c = f32_to_bf16_bits_fast(v).to_le_bytes();
            }
        }
    }
}

/// Add decoded wire bytes into `dst`.
#[inline]
pub fn add_wire_floats(src: &[u8], wire: WireDType, dst: &mut [f32]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(src.len(), dst.len() * 4);
            for (c, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out += f32::from_le_bytes(*c);
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(src.len(), dst.len() * 2);
            for (c, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out += bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
            }
        }
    }
}

/// Decode wire bytes into `dst` (overwrite).
#[inline]
pub fn unpack_wire_floats(src: &[u8], wire: WireDType, dst: &mut [f32]) {
    match wire {
        WireDType::F32 => {
            debug_assert_eq!(src.len(), dst.len() * 4);
            for (c, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
                *out = f32::from_le_bytes(*c);
            }
        }
        WireDType::Bf16 => {
            debug_assert_eq!(src.len(), dst.len() * 2);
            for (c, out) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
                *out = bf16_bits_to_f32_fast(u16::from_le_bytes(*c));
            }
        }
    }
}

#[inline]
pub const fn wire_elem_bytes(wire: WireDType) -> usize {
    match wire {
        WireDType::F32 => 4,
        WireDType::Bf16 => 2,
    }
}

/// Pack `data` (`f32`) according to `comm.wire_dtype()` and send point-to-point to `dst_rank`.
pub fn send_activations_f32(
    comm: &dyn CommBackend,
    dst_rank: usize,
    tag: u64,
    data: &[f32],
) -> Result<()> {
    let wire = comm.wire_dtype();
    let mut packed = vec![0u8; data.len() * wire_elem_bytes(wire)];
    pack_wire_floats(data, wire, &mut packed);
    comm.send_bytes(dst_rank, tag, &packed)
}

/// Receive `n_elems` floats over `comm.wire_dtype()` point-to-point from `src_rank` and unpack to `f32`.
pub fn recv_activations_f32(
    comm: &dyn CommBackend,
    src_rank: usize,
    tag: u64,
    n_elems: usize,
) -> Result<Vec<f32>> {
    let wire = comm.wire_dtype();
    let mut raw = vec![0u8; n_elems * wire_elem_bytes(wire)];
    comm.recv_bytes(src_rank, tag, &mut raw)?;
    let mut out = vec![0.0f32; n_elems];
    unpack_wire_floats(&raw, wire, &mut out);
    Ok(out)
}

/// Initialize a `CommBackend` from a `DistConfig`.
pub fn init_comm(cfg: &DistConfig) -> Result<Option<Arc<dyn CommBackend>>> {
    init_comm_with_capability(cfg, None)
}

/// Initialize a `CommBackend` from a `DistConfig`, advertising `local_cap` to all cluster ranks.
pub fn init_comm_with_capability(
    cfg: &DistConfig,
    local_cap: Option<NodeCapability>,
) -> Result<Option<Arc<dyn CommBackend>>> {
    if cfg.world_size <= 1 || cfg.mode == ParallelMode::None {
        return Ok(None);
    }
    if cfg.rank >= cfg.world_size {
        return Err(DistError::InvalidArg(format!(
            "rank {} must be < world_size {}",
            cfg.rank, cfg.world_size
        )));
    }
    match cfg.transport {
        TransportKind::Auto => {
            #[cfg(target_os = "windows")]
            if nd2::probe_nd2().available
                && let Ok(comm) = nd2::Nd2Comm::connect_with_capability(
                    cfg.rank,
                    cfg.world_size,
                    &cfg.bootstrap_addr,
                    cfg.usb4_addr.as_deref(),
                    cfg.wire_dtype,
                    local_cap.clone(),
                )
            {
                return Ok(Some(Arc::new(comm)));
            }
            let comm = hybrid::HybridComm::connect_with_usb4_addr(
                cfg.rank,
                cfg.world_size,
                cfg.usb4_socket.as_deref(),
                cfg.usb4_addr.as_deref(),
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::WindowsNd2 => {
            let comm = nd2::Nd2Comm::connect_with_capability(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.usb4_addr.as_deref(),
                cfg.wire_dtype,
                local_cap,
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Tcp => {
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: false,
                    require_usb4_ip: false,
                    explicit_usb4_addr: None,
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4Ip => {
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: true,
                    require_usb4_ip: true,
                    explicit_usb4_addr: cfg.usb4_addr.clone(),
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4 => {
            #[cfg(target_os = "windows")]
            if nd2::probe_nd2().available {
                let comm = nd2::Nd2Comm::connect_with_capability(
                    cfg.rank,
                    cfg.world_size,
                    &cfg.bootstrap_addr,
                    cfg.usb4_addr.as_deref(),
                    cfg.wire_dtype,
                    local_cap,
                )?;
                return Ok(Some(Arc::new(comm)));
            }
            #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
            {
                let sock = cfg
                    .usb4_socket
                    .clone()
                    .or_else(|| std::env::var("USB4_RDMA_SOCKET").ok())
                    .or_else(|| std::env::var("DUBU_USB4_SOCKET").ok())
                    .filter(|p| !p.is_empty() && std::path::Path::new(p).exists());
                if let Some(sock) = sock {
                    let comm = usb4::Usb4Comm::connect_with_capability(
                        cfg.rank,
                        cfg.world_size,
                        &sock,
                        &cfg.bootstrap_addr,
                        cfg.wire_dtype,
                        local_cap,
                    )?;
                    return Ok(Some(Arc::new(comm)));
                }
            }
            let comm = tcp::TcpComm::connect_with_options(
                cfg.rank,
                cfg.world_size,
                &cfg.bootstrap_addr,
                cfg.wire_dtype,
                local_cap,
                tcp::TcpConnectOptions {
                    allow_usb4_upgrade: true,
                    require_usb4_ip: true,
                    explicit_usb4_addr: cfg.usb4_addr.clone(),
                },
            )?;
            Ok(Some(Arc::new(comm)))
        }
        TransportKind::Usb4Rdma => {
            #[cfg(all(target_os = "linux", feature = "usb4-rdma"))]
            {
                let sock = cfg
                    .usb4_socket
                    .clone()
                    .or_else(|| std::env::var("USB4_RDMA_SOCKET").ok())
                    .ok_or_else(|| {
                        DistError::InvalidArg(
                            "usb4-rdma transport requires --usb4-socket or USB4_RDMA_SOCKET".into(),
                        )
                    })?;
                let comm = usb4::Usb4Comm::connect_with_capability(
                    cfg.rank,
                    cfg.world_size,
                    &sock,
                    &cfg.bootstrap_addr,
                    cfg.wire_dtype,
                    local_cap,
                )?;
                Ok(Some(Arc::new(comm)))
            }
            #[cfg(not(all(target_os = "linux", feature = "usb4-rdma")))]
            {
                Err(DistError::Unsupported(
                    "usb4-rdma transport requires Linux build with --features usb4-rdma (use --transport usb4 or --transport usb4-ip on Windows/macOS)".into(),
                ))
            }
        }
        TransportKind::InProcess => Err(DistError::Unsupported(
            "InProcess transport must be created with inproc::create_inproc_world".into(),
        )),
    }
}
