use super::*;

use crate::models::config::{ModelError, Result};
use crate::models::scratch::ExecutionScratch;
use dubu_dist::dist::{CommBackend, WireDType};
use dubu_kernels::kernels::{Device, GpuBuffer, quant};

#[inline]
pub fn select_bf16_comm_buffers(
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
pub fn select_f32_comm_buffer(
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
pub fn dist_exchange_gpu_bf16_peer_into(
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
        match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_hip_dyn(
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
                    .map_err(|e| dubu_dist::dist::DistError::Protocol(e.to_string()))
            },
            &mut |rmr| {
                dev.write_bytes_after_sync(rx_buf, rmr);
                received = true;
            },
        ) {
            Ok(()) => return Ok(received),
            Err(dubu_dist::dist::DistError::Unsupported(_)) => {}
            Err(e) => return Err(ModelError::Unsupported(e.to_string())),
        }
    }
    dev.read_bytes_into(&active, n_bytes, tx_host)?;
    match comm.exchange_all_peers_bf16_sum_in_place(&tx_host[..n_bytes], &mut |rmr| {
        dev.write_bytes(rx_buf, rmr);
        received = true;
    }) {
        Ok(()) => Ok(received),
        Err(dubu_dist::dist::DistError::Unsupported(_)) => Ok(false),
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
#[cfg(all(feature = "hip", target_os = "linux"))]
#[inline]
fn dist_tile_tp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DUBU_DIST_TILE_TP").ok().as_deref() == Some("1"))
}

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
        if len >= 64 * 32 && len.is_multiple_of(32) {
            let qmode = dubu_dist::dist::hiprtc::dist_prefill_quant_mode();
            if qmode != dubu_dist::dist::hiprtc::DistPrefillQuantMode::Off {
                match dubu_dist::dist::hiprtc::try_dist_exchange_quant_prefill_hip(
                    dev, comm, buf, len, qmode,
                ) {
                    Ok(Some(true)) => return Ok(()),
                    Ok(Some(false)) | Ok(None) => {}
                    Err(e) => return Err(ModelError::Unsupported(e)),
                }
            } else if dist_tile_tp_enabled() {
                match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_tiled_hip(dev, comm, buf, len)
                {
                    Ok(Some(true)) => return Ok(()),
                    Ok(Some(false)) | Ok(None) => {}
                    Err(e) => return Err(ModelError::Unsupported(e)),
                }
            }
        }
        let (tx_buf, rx_buf) = select_bf16_comm_buffers(dev, scratch, len);
        match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_hip_dyn(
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
        match dubu_dist::dist::hiprtc::try_dist_pp_send_bf16_hip_dyn(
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
        dubu_dist::dist::send_activations_f32(comm, dst_rank, tag, &vals[..len])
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
        match dubu_dist::dist::hiprtc::try_dist_pp_recv_bf16_hip_dyn(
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
        let vals = dubu_dist::dist::recv_activations_f32(comm, src_rank, tag, len)
            .map_err(|e| ModelError::Unsupported(e.to_string()))?;
        let f32_buf = select_f32_comm_buffer(dev, scratch, len);
        dev.write_bytes(&f32_buf, bytemuck::cast_slice(&vals[..len]));
        copy_slice(dev, &f32_buf, residual, 0, 0, len);
        Ok(())
    }
}

pub fn tp_allreduce_f32_inplace(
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
        if len >= 64 * 32 && len.is_multiple_of(32) {
            let qmode = dubu_dist::dist::hiprtc::dist_prefill_quant_mode();
            if qmode != dubu_dist::dist::hiprtc::DistPrefillQuantMode::Off {
                match dubu_dist::dist::hiprtc::try_dist_exchange_quant_prefill_hip(
                    dev, &*d.comm, buf, len, qmode,
                ) {
                    Ok(Some(true)) => return Ok(()),
                    Ok(Some(false)) | Ok(None) => {}
                    Err(e) => return Err(ModelError::Unsupported(e)),
                }
            } else if dist_tile_tp_enabled() {
                match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_tiled_hip(
                    dev, &*d.comm, buf, len,
                ) {
                    Ok(Some(true)) => return Ok(()),
                    Ok(Some(false)) | Ok(None) => {}
                    Err(e) => return Err(ModelError::Unsupported(e)),
                }
            }
        }
        match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_hip(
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

/// Fused Tensor Parallel AllReduce + Residual Add + RMSNorm:
/// `residual += delta + peer; normed = rms_norm(residual, weight, eps)`.
///
/// On HIP TP2 BF16, uses zero-copy `try_dist_exchange_bf16_add_rms_norm_hip` (mode 1) directly
/// from `recv_mr` with automatic FWHT-INT8 prefill quantization for `rows >= 64`. On single-node
/// (`tp_dist.is_none()`), fuses `residual += delta` and `rms_norm` into `norm::fused_add_rms_norm`.
#[allow(dead_code, clippy::too_many_arguments)]
pub fn tp_allreduce_add_rms_norm_inplace(
    dev: &Device,
    tp_dist: Option<&crate::models::dist::DistContext>,
    residual: &GpuBuffer,
    delta: &GpuBuffer,
    weight: &GpuBuffer,
    normed: &GpuBuffer,
    tx_buf: &mut GpuBuffer,
    rx_buf: &mut GpuBuffer,
    tx_host: &mut Vec<u8>,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<()> {
    let len = rows * cols;
    if len == 0 {
        return Ok(());
    }
    let Some(d) = tp_dist else {
        dubu_kernels::kernels::norm::fused_add_rms_norm(
            dev, residual, delta, weight, normed, rows, cols, eps,
        );
        return Ok(());
    };
    #[cfg(all(feature = "hip", target_os = "linux"))]
    if d.world_size() == 2 && d.comm.wire_dtype() == WireDType::Bf16 && len.is_multiple_of(2) {
        match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_add_rms_norm_hip(
            dev,
            &d.comm,
            Some(residual),
            delta,
            weight,
            Some(normed),
            rows,
            cols,
            eps,
            1,
        ) {
            Ok(Some(true)) => return Ok(()),
            Ok(Some(false)) | Ok(None) => {}
            Err(e) => return Err(ModelError::Unsupported(e)),
        }
    }
    if let Some(peer) = tp_exchange_f32(dev, Some(d), delta, tx_buf, rx_buf, tx_host, len)? {
        dubu_kernels::kernels::norm::fused_add_comm_bf16_rms_norm(
            dev, residual, delta, peer, weight, normed, rows, cols, eps,
        );
    } else {
        dubu_kernels::kernels::norm::fused_add_rms_norm(
            dev, residual, delta, weight, normed, rows, cols, eps,
        );
    }
    Ok(())
}

/// A returned buffer holds the BF16 peer contribution for the next kernel.
/// Otherwise the local buffer already contains the complete result.
pub fn tp_exchange_f32<'a>(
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
            match dubu_dist::dist::hiprtc::try_dist_exchange_bf16_hip(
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

#[cfg(test)]
mod tests {
    use half::f16;

    const DIST_QUANT_MAGIC: u32 = 0x4451_5731;
    const DIST_QUANT_FMT_BF16: u32 = 0;
    const DIST_QUANT_FMT_FWHT_I8: u32 = 1;
    const DIST_QUANT_FMT_FWHT_I4: u32 = 2;

    fn fwht32(v: &mut [f32; 32]) {
        let mut step = 1;
        while step < 32 {
            let mut i = 0;
            while i < 32 {
                for j in 0..step {
                    let a = v[i + j];
                    let b = v[i + j + step];
                    v[i + j] = a + b;
                    v[i + j + step] = a - b;
                }
                i += step * 2;
            }
            step *= 2;
        }
        let inv = 0.176_776_7f32;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }

    fn quant_roundtrip_rel_err(x: &[f32], qmax: f32) -> (usize, f32) {
        assert_eq!(x.len() % 32, 0);
        let n_blk = x.len() / 32;
        let mut err_sq = 0.0f64;
        let mut x_sq = 0.0f64;
        for b in 0..n_blk {
            let mut w = [0.0f32; 32];
            w.copy_from_slice(&x[b * 32..(b + 1) * 32]);
            fwht32(&mut w);
            let mut amax = 0.0f32;
            for &v in &w {
                amax = amax.max(v.abs());
                x_sq += (v as f64) * (v as f64);
            }
            let scale_eff = f16::from_f32(amax / qmax).to_f32();
            let inv_s = if scale_eff > 0.0 {
                1.0 / scale_eff
            } else {
                0.0
            };
            let mut w_deq = [0.0f32; 32];
            for i in 0..32 {
                let q = (w[i] * inv_s).round().clamp(-qmax, qmax);
                w_deq[i] = q * scale_eff;
                let d = (w[i] - w_deq[i]) as f64;
                err_sq += d * d;
            }
            // Verify Parseval equivalence against inverse FWHT-32 in original domain.
            fwht32(&mut w_deq);
            let mut inv_err_sq = 0.0f64;
            for i in 0..32 {
                let d = (x[b * 32 + i] - w_deq[i]) as f64;
                inv_err_sq += d * d;
            }
            let block_err_sq: f64 = {
                let mut e = 0.0f64;
                let mut w_orig = [0.0f32; 32];
                w_orig.copy_from_slice(&x[b * 32..(b + 1) * 32]);
                fwht32(&mut w_orig);
                for &v in &w_orig {
                    let q = (v * inv_s).round().clamp(-qmax, qmax);
                    let d = (v - q * scale_eff) as f64;
                    e += d * d;
                }
                e
            };
            assert!(
                (inv_err_sq - block_err_sq).abs() <= 1e-4 * (1.0 + block_err_sq),
                "Parseval mismatch: {inv_err_sq} vs {block_err_sq}"
            );
        }
        let qs_bytes = if qmax == 7.0 { n_blk * 16 } else { n_blk * 32 };
        let sc_padded = (n_blk * 2 + 3) & !3;
        let rel = if x_sq == 0.0 {
            0.0
        } else {
            (err_sq / x_sq).sqrt() as f32
        };
        (16 + qs_bytes + sc_padded, rel)
    }

    #[test]
    fn fwht32_is_orthonormal_involution() {
        let mut x = [0.0f32; 32];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.37).sin() + if i == 5 { 10.0 } else { 0.0 };
        }
        let orig = x;
        let norm_orig: f64 = orig.iter().map(|&v| (v as f64) * (v as f64)).sum();
        fwht32(&mut x);
        let norm_fwht: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
        assert!((norm_orig - norm_fwht).abs() < 1e-3);
        fwht32(&mut x);
        for i in 0..32 {
            assert!((x[i] - orig[i]).abs() < 1e-4, "mismatch at {i}");
        }
    }

    #[test]
    fn prefill_quant_wire_sizes_and_2pct_fallback() {
        let n = 64 * 5376;
        let mut normal = vec![0.0f32; n];
        for (i, v) in normal.iter_mut().enumerate() {
            let t = i as f32;
            *v = (t * 0.13).sin() * 0.5 + (t * 0.71).cos() * 0.3;
        }
        // Inject a realistic single-channel outlier spike; FWHT-32 spreads it across 32 lanes.
        normal[17] = 15.0;

        let bf16_wire = 16 + n * 2;
        let (i8_wire, i8_err) = quant_roundtrip_rel_err(&normal, 127.0);
        let (i4_wire, i4_err) = quant_roundtrip_rel_err(&normal, 7.0);
        assert!(i8_err < 0.02, "expected i8 rel err < 2%, got {i8_err}");
        assert!(i8_wire * 100 / bf16_wire < 55);
        assert!(i4_wire * 100 / bf16_wire < 30);
        // Header format tag constants remain distinct and stable.
        assert_eq!(DIST_QUANT_MAGIC, u32::from_be_bytes(*b"DQW1"));
        assert_ne!(DIST_QUANT_FMT_BF16, DIST_QUANT_FMT_FWHT_I8);
        assert_ne!(DIST_QUANT_FMT_FWHT_I8, DIST_QUANT_FMT_FWHT_I4);
        assert!(i4_err > i8_err);
        // Pure zero tensor compresses cleanly with zero error.
        let zeros = vec![0.0f32; 64];
        let (_, z_err) = quant_roundtrip_rel_err(&zeros, 127.0);
        assert_eq!(z_err, 0.0);
    }
}
