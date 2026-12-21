#[allow(unused_imports)]
use super::*;

#[allow(unused_imports)]
use crate::config::{FfnActivation, ModelConfig, ModelError, Result};
#[allow(unused_imports)]
use crate::scratch::{ExecutionScratch, WeightMatrix};
#[allow(unused_imports)]
use crate::weights::{
    ExpertWeights, LoadOptions, prepare_raw_slice, read_f32_vector, upload_matrix,
};
#[allow(unused_imports)]
use cubecl::prelude::*;
#[allow(unused_imports)]
use dubu_core::DType;
#[allow(unused_imports)]
use dubu_dist::{CommBackend, WireDType};
#[allow(unused_imports)]
use dubu_gguf::GgufFile;
#[allow(unused_imports)]
use dubu_kernels::{GpuBuffer, UmaDevice, activation, moe, sampling, uma_quant_kernels};
#[allow(unused_imports)]
use half::{bf16, f16};
#[allow(unused_imports)]
use rayon::prelude::*;

#[inline]
pub(crate) fn select_bf16_comm_buffers(
    dev: &UmaDevice,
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
    dev: &UmaDevice,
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

/// Pack `buf[..len]` into BF16, exchange across peers, write summed peer BF16 into a GPU buffer,
/// and return that `GpuBuffer` (`comm_b1_bf16_rx` on `b=1` or `mm_comm_bf16_rx` otherwise).
pub fn dist_exchange_gpu_bf16_peer(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<Option<GpuBuffer>> {
    if len == 0
        || comm.world_size() < 2
        || !matches!(comm.wire_dtype(), WireDType::Bf16)
        || !len.is_multiple_of(2)
    {
        return Ok(None);
    }
    let (tx_buf, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
    uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, &tx_buf, len);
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
    let mut direct_err: Option<dubu_dist::DistError> = None;
    if comm.world_size() == 2 {
        match comm.exchange_peer_bytes_direct(
            n_bytes,
            &mut |smr| {
                dev.read_bytes_into_slice(&active, smr)
                    .map_err(|e| dubu_dist::DistError::Protocol(e.to_string()))
            },
            &mut |rmr| {
                dev.write_bytes_after_sync(&rx_buf, rmr);
                received = true;
            },
        ) {
            Ok(()) if received => return Ok(Some(rx_buf)),
            Ok(()) => return Ok(None),
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => direct_err = Some(e),
        }
        if let Some(e) = direct_err {
            return Err(ModelError::Unsupported(e.to_string()));
        }
    }
    dev.read_bytes_into(&active, n_bytes, &mut scratch.mm_comm_bf16_tx_host)?;
    match comm.exchange_all_peers_bf16_sum_in_place(
        &scratch.mm_comm_bf16_tx_host[..n_bytes],
        &mut |rmr| {
            dev.write_bytes(&rx_buf, rmr);
            received = true;
        },
    ) {
        Ok(()) if received => Ok(Some(rx_buf)),
        Ok(()) => Ok(None),
        Err(dubu_dist::DistError::Unsupported(_)) => Ok(None),
        Err(e) => Err(ModelError::Unsupported(e.to_string())),
    }
}

/// Zero-allocation in-place GPU Tensor Parallel AllReduce (`buf += peer_sums`) over `WireDType`.
/// Uses compact fixed `h`-sized staging buffers on `b=1` decode so prefill does not bloat readbacks.
pub fn dist_tp_allreduce_gpu_inplace(
    dev: &UmaDevice,
    comm: &dyn CommBackend,
    buf: &GpuBuffer,
    scratch: &mut ExecutionScratch,
    len: usize,
) -> Result<()> {
    if len == 0 || comm.world_size() < 2 {
        return Ok(());
    }
    if let Some(rx_buf) = dist_exchange_gpu_bf16_peer(dev, comm, buf, scratch, len)? {
        uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, &rx_buf, buf, len);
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
    dev: &UmaDevice,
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
        let (tx_buf, _) = select_bf16_comm_buffers(dev, scratch, len);
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, residual, &tx_buf, len);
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
        dubu_dist::send_activations_f32(comm, dst_rank, tag, &vals[..len])
            .map_err(|e| ModelError::Unsupported(e.to_string()))
    }
}

/// Zero-allocation Pipeline Parallel activation receive into `residual[..len]` from `src_rank`.
pub fn dist_pp_recv_residual(
    dev: &UmaDevice,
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
        let (_, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
        let n_bytes = len * 2;
        if scratch.mm_comm_bf16_rx_host.len() < n_bytes {
            scratch.mm_comm_bf16_rx_host.resize(n_bytes, 0);
        }
        comm.recv_bytes(src_rank, tag, &mut scratch.mm_comm_bf16_rx_host[..n_bytes])
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        dev.write_bytes(&rx_buf, &scratch.mm_comm_bf16_rx_host[..n_bytes]);
        uma_quant_kernels::unpack_bf16_u32_to_f32(dev, &rx_buf, residual, len);
        Ok(())
    } else {
        let vals = dubu_dist::recv_activations_f32(comm, src_rank, tag, len)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        dev.write_bytes(&f32_buf, bytemuck::cast_slice(&vals[..len]));
        copy_slice(dev, &f32_buf, residual, 0, 0, len);
        Ok(())
    }
}

pub(crate) fn tp_allreduce_f32_inplace(
    dev: &UmaDevice,
    tp_dist: Option<&crate::dist::DistContext>,
    buf: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    len: usize,
) -> Result<()> {
    if let Some(peer) = tp_exchange_f32(dev, tp_dist, buf, tx_buf, rx_buf, tx_host, len)? {
        uma_quant_kernels::add_f32_with_bf16_u32(dev, buf, peer, buf, len);
    }
    Ok(())
}

/// A returned buffer holds the BF16 peer contribution for the next kernel.
/// Otherwise the local buffer already contains the complete result.
pub(crate) fn tp_exchange_f32<'a>(
    dev: &UmaDevice,
    tp_dist: Option<&crate::dist::DistContext>,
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
        uma_quant_kernels::pack_f32_to_bf16_u32(dev, buf, tx_buf, len);
        let n_bytes = len * 2;
        // Scratch is sized for prefill. During decode read only the active BF16 rows.
        let mut active = tx_buf.clone();
        active.handle = active
            .handle
            .offset_end((tx_buf.byte_len() - n_bytes) as u64);
        active.len = needed_u32;
        let mut received = false;
        if d.world_size() == 2 {
            match d.comm.exchange_peer_bytes_direct(
                n_bytes,
                &mut |smr| {
                    dev.read_bytes_into_slice(&active, smr)
                        .map_err(|e| dubu_dist::DistError::Protocol(e.to_string()))
                },
                &mut |rmr| {
                    dev.write_bytes_after_sync(rx_buf, rmr);
                    received = true;
                },
            ) {
                Ok(()) if received => return Ok(Some(rx_buf)),
                Ok(()) => return Ok(None),
                Err(dubu_dist::DistError::Unsupported(_)) => {}
                Err(e) => return Err(ModelError::Unsupported(e.to_string())),
            }
        }
        dev.read_bytes_into(&active, n_bytes, tx_host)?;
        match d
            .comm
            .exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
                dev.write_bytes(rx_buf, rmr);
                received = true;
            }) {
            Ok(()) if received => {
                return Ok(Some(rx_buf));
            }
            Ok(()) => {}
            Err(dubu_dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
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
