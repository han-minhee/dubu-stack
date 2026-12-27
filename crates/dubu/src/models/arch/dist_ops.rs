use super::*;

use crate::dist::{CommBackend, WireDType};
use crate::kernels::{Device, GpuBuffer, quant};
use crate::models::config::{ModelError, Result};
use crate::models::scratch::ExecutionScratch;

#[inline]
pub(crate) fn select_bf16_comm_buffers(
    dev: &Device,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> (GpuBuffer, GpuBuffer) {
    if len == scratch.comm_b1_len {
        (
            scratch.comm_b1_bf16_tx.clone(),
            scratch.comm_b1_bf16_rx.clone(),
        )
    } else {
        scratch.ensure_mm_comm_buf(dev, len);
        (
            scratch.mm_comm_bf16_tx.clone(),
            scratch.mm_comm_bf16_rx.clone(),
        )
    }
}

#[inline]
pub(crate) fn select_f32_comm_buffer(
    dev: &Device,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> GpuBuffer {
    if len == scratch.comm_b1_len {
        scratch.comm_b1_f32.clone()
    } else {
        scratch.ensure_mm_comm_buf(dev, len);
        scratch.mm_comm_buf.clone()
    }
}

/// Pack `buf[..len]` into BF16, exchange across peers using the caller's staging buffers, and
/// write the summed peer BF16 payload into `rx_buf`. Returns `Ok(true)` if peer data was received.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dist_exchange_gpu_bf16_peer_into(
    dev: &Device,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    tx_buf: &GpuBuffer,
    rx_buf: &GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<bool> {
    if len == 0
        || comm.world_size() < 2
        || !matches!(comm.wire_dtype(), WireDType::Bf16)
        || !len.is_multiple_of(2)
    {
        return Ok(false);
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if comm.world_size() == 2 {
        match crate::kernels::hiprtc::try_dist_exchange_bf16_hip_dyn(
            dev, comm, buf, tx_buf, rx_buf, len, false,
        ) {
            Ok(Some(true)) => return Ok(true),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
    }
    quant::pack_f32_to_bf16_u32(dev, buf, tx_buf, len);
    let n_bytes = len * 2;
    let needed_u32 = len.div_ceil(2);
    let mut active = tx_buf.clone();
    if tx_buf.byte_len() > n_bytes {
        active.handle = active
            .handle
            .offset_end((tx_buf.byte_len() - n_bytes) as u64);
        active.len = needed_u32;
    }
    let mut received = false;
    if comm.world_size() == 2 {
        match comm.exchange_peer_bytes_direct(
            n_bytes,
            &mut |smr| {
                dev.read_bytes_into_slice(&active, smr)
                    .map_err(|e| crate::dist::DistError::Protocol(e.to_string()))
            },
            &mut |rmr| {
                dev.write_bytes_after_sync(rx_buf, rmr);
                received = true;
            },
        ) {
            Ok(()) => return Ok(received),
            Err(crate::dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    dev.read_bytes_into(&active, n_bytes, tx_host)?;
    match comm.exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
        dev.write_bytes(rx_buf, rmr);
        received = true;
    }) {
        Ok(()) => Ok(received),
        Err(crate::dist::DistError::Unsupported(_)) => Ok(false),
        Err(e) => Err(ModelError::Unsupported(e.to_string())),
    }
}

/// Pack `buf[..len]` into BF16, exchange across peers, write summed peer BF16 into a GPU buffer,
/// and return that `GpuBuffer` (`comm_b1_bf16_rx` on `b=1` or `mm_comm_bf16_rx` otherwise).
pub fn dist_exchange_gpu_bf16_peer(
    dev: &Device,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    let (tx_buf, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
    if dist_exchange_gpu_bf16_peer_into(
        dev,
        comm,
        buf,
        &tx_buf,
        &rx_buf,
        &mut scratch.mm_comm_bf16_tx_host,
        len,
    )? {
        Ok(Some(rx_buf))
    } else {
        Ok(None)
    }
}

/// Zero-allocation in-place GPU Tensor Parallel AllReduce (`buf += peer_sums`) over `WireDType`.
/// Uses compact fixed `h`-sized staging buffers on `b=1` decode so prefill does not bloat readbacks.
pub fn dist_tp_allreduce_gpu_inplace(
    dev: &Device,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 || comm.world_size() < 2 {
        return Ok(());
    }
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if comm.world_size() == 2
        && matches!(comm.wire_dtype(), WireDType::Bf16)
        && len.is_multiple_of(2)
    {
        let (tx_buf, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
        match crate::kernels::hiprtc::try_dist_exchange_bf16_hip_dyn(
            dev, comm, buf, &tx_buf, &rx_buf, len, true,
        ) {
            Ok(Some(true)) => return Ok(()),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
    }
    if let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, comm, buf, scratch, len)? {
        quant::add_f32_with_bf16_u32(dev, buf, &rx_buf, buf, len);
        return Ok(());
    }

    let f32_buf = select_f32_comm_buffer(dev, scratch, len);
    copy_slice(dev, buf, &f32_buf, 0, 0, len);
    let vals = dev.read_f32(&f32_buf)?;
    scratch.mm_comm_host.clear();
    scratch.mm_comm_host.extend_from_slice(&vals[..len]);
    comm.all_reduce_sum_f32(&mut scratch.mm_comm_host)
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    dev.write_bytes(&f32_buf, bytemuck::cast_slice(&scratch.mm_comm_host[..len]));
    copy_slice(dev, &f32_buf, buf, 0, 0, len);
    Ok(())
}

/// Zero-allocation Pipeline Parallel activation send from `residual[..len]` to `dst_rank`.
pub fn dist_pp_send_residual(
    dev: &Device,
    comm: &dyn CommBackend,
    dst_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if matches!(comm.wire_dtype(), WireDType::Bf16) && len.is_multiple_of(2) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        match crate::kernels::hiprtc::try_dist_pp_send_bf16_hip_dyn(
            dev, comm, dst_rank, tag, residual, len,
        ) {
            Ok(Some(true)) => return Ok(()),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
        let (tx_buf, _) = select_bf16_comm_buffers(dev, scratch, len);
        quant::pack_f32_to_bf16_u32(dev, residual, &tx_buf, len);
        let n_bytes = len * 2;
        let needed_u32 = len.div_ceil(2);
        let mut active = tx_buf.clone();
        if tx_buf.byte_len() > n_bytes {
            active.handle = active
                .handle
                .offset_end((tx_buf.byte_len() - n_bytes) as u64);
            active.len = needed_u32;
        }
        dev.read_bytes_into(&active, n_bytes, &mut scratch.mm_comm_bf16_tx_host)?;
        comm.send_bytes(dst_rank, tag, &scratch.mm_comm_bf16_tx_host[..n_bytes])
            .map_err(|e| ModelError::Unsupported(e.to_string()))
    } else {
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        copy_slice(dev, residual, &f32_buf, 0, 0, len);
        let vals = dev.read_f32(&f32_buf)?;
        crate::dist::send_activations_f32(comm, dst_rank, tag, &vals[..len])
            .map_err(|e| ModelError::Unsupported(e.to_string()))
    }
}

/// Zero-allocation Pipeline Parallel activation receive into `residual[..len]` from `src_rank`.
pub fn dist_pp_recv_residual(
    dev: &Device,
    comm: &dyn CommBackend,
    src_rank: usize,
    tag: u64,
    residual: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 {
        return Ok(());
    }
    if matches!(comm.wire_dtype(), WireDType::Bf16) && len.is_multiple_of(2) {
        #[cfg(all(feature = "hip", target_os = "linux"))]
        match crate::kernels::hiprtc::try_dist_pp_recv_bf16_hip_dyn(
            dev, comm, src_rank, tag, residual, len,
        ) {
            Ok(Some(true)) => return Ok(()),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
        let (_, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
        let n_bytes = len * 2;
        if scratch.mm_comm_bf16_rx_host.len() < n_bytes {
            scratch.mm_comm_bf16_rx_host.resize(n_bytes, 0);
        }
        comm.recv_bytes(src_rank, tag, &mut scratch.mm_comm_bf16_rx_host[..n_bytes])
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        dev.write_bytes(&rx_buf, &scratch.mm_comm_bf16_rx_host[..n_bytes]);
        quant::unpack_bf16_u32_to_f32(dev, &rx_buf, residual, len);
        Ok(())
    } else {
        let vals = crate::dist::recv_activations_f32(comm, src_rank, tag, len)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        dev.write_bytes(&f32_buf, bytemuck::cast_slice(&vals[..len]));
        copy_slice(dev, &f32_buf, residual, 0, 0, len);
        Ok(())
    }
}

pub(crate) fn tp_allreduce_f32_inplace(
    dev: &Device,
    tp_dist: Option<&crate::models::dist::DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if let Some(d) = tp_dist
        && len > 0
        && d.world_size() == 2
        && d.comm.wire_dtype() == WireDType::Bf16
        && len.is_multiple_of(2)
    {
        let needed_u32 = len.div_ceil(2);
        if tx_buf.len < needed_u32 {
            *tx_buf = dev.empty_u32(needed_u32.next_power_of_two());
            *rx_buf = dev.empty_u32(needed_u32.next_power_of_two());
        }
        match crate::kernels::hiprtc::try_dist_exchange_bf16_hip(
            dev, &d.comm, buf, tx_buf, rx_buf, len, true,
        ) {
            Ok(Some(true)) => return Ok(()),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
    }
    if let Some(peer) = tp_exchange_f32(dev, tp_dist, buf, tx_buf, rx_buf, tx_host, len)? {
        quant::add_f32_with_bf16_u32(dev, buf, peer, buf, len);
    }
    Ok(())
}

/// A returned buffer holds the BF16 peer contribution for the next kernel.
/// Otherwise the local buffer already contains the complete result.
pub(crate) fn tp_exchange_f32<'a>(
    dev: &Device,
    tp_dist: Option<&crate::models::dist::DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &'a mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<Option<&'a GpuBuffer>> {
    let Some(d) = tp_dist else {
        return Ok(None);
    };
    if len == 0 {
        return Ok(None);
    }
    if d.world_size() >= 2 && d.comm.wire_dtype() == WireDType::Bf16 && len.is_multiple_of(2) {
        let needed_u32 = len.div_ceil(2);
        if tx_buf.len < needed_u32 {
            *tx_buf = dev.empty_u32(needed_u32.next_power_of_two());
            *rx_buf = dev.empty_u32(needed_u32.next_power_of_two());
        }
        #[cfg(all(feature = "hip", target_os = "linux"))]
        if d.world_size() == 2 {
            match crate::kernels::hiprtc::try_dist_exchange_bf16_hip(
                dev, &d.comm, buf, tx_buf, rx_buf, len, false,
            ) {
                Ok(Some(true)) => return Ok(Some(rx_buf)),
                Ok(Some(false)) | Ok(None) => {}
                Err(e) => return Err(ModelError::Unsupported(e)),
            }
        }
        if dist_exchange_gpu_bf16_peer_into(dev, &*d.comm, buf, tx_buf, rx_buf, tx_host, len)? {
            return Ok(Some(rx_buf));
        }
    }
    let n_bytes = len * 4;
    dev.read_bytes_into(buf, n_bytes, tx_host)?;
    let mut host = vec![0.0f32; len];
    unsafe {
        std::ptr::copy_nonoverlapping(tx_host.as_ptr(), host.as_mut_ptr().cast::<u8>(), n_bytes);
    }
    d.comm
        .all_reduce_sum_f32(&mut host)
        .map_err(|e| ModelError::Unsupported(e.to_string()))?;
    let bytes = unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), n_bytes) };
    dev.write_bytes(buf, bytes);
    Ok(None)
}
