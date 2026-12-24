use std::path::{Path, PathBuf};

use crate::dist::CommBackend;
use crate::models::{LoraDtype, LoraExecMode};
use half::{bf16, f16};

use crate::engine::types::{EngineError, Result};

pub(crate) const PP_TAG_STREAM_TOK0: u64 = 0x5050_5330;
pub(crate) const PP_TAG_STREAM_TOK1: u64 = 0x5050_5331;
pub(crate) const HERETIC_IO_TAG: u64 = 0x4845_5201;
pub(crate) const HERETIC_DEQUANT_TAG: u64 = 0x4845_5202;
const HERETIC_CHUNK_BYTES: usize = 16 * 1024 * 1024;

pub(crate) fn resolve_model_path(path: &Path, rank: usize, world_size: usize) -> PathBuf {
    crate::core::resolve_shard_path(path, rank, world_size)
}

pub(crate) fn collect_slot_seqs_mut<'a>(
    seqs: &'a mut [crate::kv::SequenceKv],
    slots: &[usize],
) -> Result<Vec<&'a mut crate::kv::SequenceKv>> {
    let mut out = Vec::with_capacity(slots.len());
    let mut rem = seqs;
    let mut offset = 0usize;
    for &slot in slots {
        if slot < offset || slot - offset >= rem.len() {
            return Err(EngineError::Kernel(
                crate::kernels::KernelError::InvalidArg(format!(
                    "batch slot {slot} out of bounds or unsorted (offset={offset}, rem={})",
                    rem.len()
                )),
            ));
        }
        let rel = slot - offset;
        let (_, tail) = rem.split_at_mut(rel);
        let (first, rest) = tail.split_first_mut().ok_or_else(|| {
            EngineError::Kernel(crate::kernels::KernelError::InvalidArg(format!(
                "missing batch slot {slot}"
            )))
        })?;
        out.push(first);
        offset = slot + 1;
        rem = rest;
    }
    Ok(out)
}

pub(crate) fn broadcast_u32_slice(
    comm: &dyn CommBackend,
    root: usize,
    vals: &mut [u32],
) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    if comm.rank() == root {
        for (dst, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
            *dst = v.to_le_bytes();
        }
    }
    comm.broadcast_bytes(root, &mut raw)?;
    for (&src, dst) in raw.as_chunks::<4>().0.iter().zip(vals.iter_mut()) {
        *dst = u32::from_le_bytes(src);
    }
    Ok(())
}

pub(crate) fn cluster_min_batch(comm: &dyn CommBackend, local_max_batch: usize) -> Result<usize> {
    let mut all = vec![0.0f32; comm.world_size()];
    comm.all_gather_f32(&[local_max_batch as f32], &mut all)?;
    Ok(all
        .into_iter()
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .min()
        .unwrap_or(local_max_batch)
        .max(1))
}

pub(crate) fn send_u32_slice(
    comm: &dyn CommBackend,
    dst: usize,
    tag: u64,
    vals: &[u32],
) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    for (out, &v) in raw.as_chunks_mut::<4>().0.iter_mut().zip(vals.iter()) {
        *out = v.to_le_bytes();
    }
    comm.send_bytes(dst, tag, &raw)?;
    Ok(())
}

pub(crate) fn recv_u32_slice(
    comm: &dyn CommBackend,
    src: usize,
    tag: u64,
    vals: &mut [u32],
) -> Result<()> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0u8; vals.len() * 4];
    comm.recv_bytes(src, tag, &mut raw)?;
    for (&chunk, out) in raw.as_chunks::<4>().0.iter().zip(vals.iter_mut()) {
        *out = u32::from_le_bytes(chunk);
    }
    Ok(())
}

pub(crate) fn send_chunked_bytes(
    comm: &dyn CommBackend,
    dst: usize,
    tag: u64,
    data: &[u8],
) -> Result<()> {
    let mut off = 0usize;
    while off < data.len() {
        let end = (off + HERETIC_CHUNK_BYTES).min(data.len());
        comm.send_bytes(dst, tag, &data[off..end])?;
        off = end;
    }
    Ok(())
}

pub(crate) fn recv_chunked_bytes(
    comm: &dyn CommBackend,
    src: usize,
    tag: u64,
    buf: &mut [u8],
) -> Result<()> {
    let mut off = 0usize;
    while off < buf.len() {
        let end = (off + HERETIC_CHUNK_BYTES).min(buf.len());
        comm.recv_bytes(src, tag, &mut buf[off..end])?;
        off = end;
    }
    Ok(())
}

pub(crate) fn send_len_prefixed_bytes(
    comm: &dyn CommBackend,
    dst: usize,
    tag: u64,
    data: &[u8],
) -> Result<()> {
    let len_buf = (data.len() as u64).to_le_bytes();
    comm.send_bytes(dst, tag, &len_buf)?;
    send_chunked_bytes(comm, dst, tag, data)
}

pub(crate) fn recv_len_prefixed_bytes(
    comm: &dyn CommBackend,
    src: usize,
    tag: u64,
) -> Result<Vec<u8>> {
    let mut len_buf = [0u8; 8];
    comm.recv_bytes(src, tag, &mut len_buf)?;
    let len = usize::try_from(u64::from_le_bytes(len_buf)).map_err(|_| {
        EngineError::Dist(crate::dist::DistError::Protocol(
            "heretic frame length overflow".into(),
        ))
    })?;
    let mut buf = vec![0u8; len];
    recv_chunked_bytes(comm, src, tag, &mut buf)?;
    Ok(buf)
}

pub(crate) fn lora_dtype_to_u8(dt: LoraDtype) -> u8 {
    match dt {
        LoraDtype::F32 => 0,
        LoraDtype::F16 => 1,
        LoraDtype::Bf16 => 2,
    }
}

pub(crate) fn lora_dtype_from_u8(raw: u8) -> Result<LoraDtype> {
    match raw {
        0 => Ok(LoraDtype::F32),
        1 => Ok(LoraDtype::F16),
        2 => Ok(LoraDtype::Bf16),
        other => Err(EngineError::Dist(crate::dist::DistError::Protocol(
            format!("unknown LoRA dtype tag {other}"),
        ))),
    }
}

pub(crate) fn lora_exec_mode_to_u8(mode: LoraExecMode) -> u8 {
    match mode {
        LoraExecMode::Auto => 0,
        LoraExecMode::Naive => 1,
        LoraExecMode::ScaleFolded => 2,
        LoraExecMode::FusedWave32 => 3,
        LoraExecMode::PackedMultiTarget => 4,
        LoraExecMode::MultiLoraBgmv => 5,
        LoraExecMode::MoeLoraFused => 6,
        LoraExecMode::MergedQ8 => 7,
        LoraExecMode::MergedBf16 => 8,
    }
}

pub(crate) fn lora_exec_mode_from_u8(raw: u8) -> Result<LoraExecMode> {
    match raw {
        0 => Ok(LoraExecMode::Auto),
        1 => Ok(LoraExecMode::Naive),
        2 => Ok(LoraExecMode::ScaleFolded),
        3 => Ok(LoraExecMode::FusedWave32),
        4 => Ok(LoraExecMode::PackedMultiTarget),
        5 => Ok(LoraExecMode::MultiLoraBgmv),
        6 => Ok(LoraExecMode::MoeLoraFused),
        7 => Ok(LoraExecMode::MergedQ8),
        8 => Ok(LoraExecMode::MergedBf16),
        other => Err(EngineError::Dist(crate::dist::DistError::Protocol(
            format!("unknown LoRA exec mode tag {other}"),
        ))),
    }
}

pub(crate) fn encode_f32_to_dtype_bytes(vals: &[f32], dtype: LoraDtype) -> Vec<u8> {
    match dtype {
        LoraDtype::F32 => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        LoraDtype::F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        LoraDtype::Bf16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
    }
}

pub(crate) fn decode_dtype_bytes_to_f32(raw: &[u8], dtype: LoraDtype) -> Result<Vec<f32>> {
    match dtype {
        LoraDtype::F32 => {
            if !raw.len().is_multiple_of(4) {
                return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                    "invalid F32 LoRA byte length".into(),
                )));
            }
            Ok(raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        }
        LoraDtype::F16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                    "invalid F16 LoRA byte length".into(),
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16::from_le_bytes(*c).to_f32())
                .collect())
        }
        LoraDtype::Bf16 => {
            if !raw.len().is_multiple_of(2) {
                return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                    "invalid BF16 LoRA byte length".into(),
                )));
            }
            Ok(raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| bf16::from_le_bytes(*c).to_f32())
                .collect())
        }
    }
}

pub(crate) fn pack_heretic_io_frame(entries: &[(&str, &[f32], &[f32])]) -> Vec<u8> {
    let mut cap = 4usize;
    for &(name, x, y) in entries {
        cap += 12 + name.len() + (x.len() + y.len()) * 4;
    }
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for &(name, x, y) in entries {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&(x.len() as u32).to_le_bytes());
        for &v in x {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&(y.len() as u32).to_le_bytes());
        for &v in y {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub(crate) type HereticIoEntry = (String, Vec<f32>, Vec<f32>);

pub(crate) fn unpack_heretic_io_frame(raw: &[u8]) -> Result<Vec<HereticIoEntry>> {
    if raw.len() < 4 {
        return Err(EngineError::Dist(crate::dist::DistError::Protocol(
            "truncated heretic IO frame".into(),
        )));
    }
    let n = u32::from_le_bytes(raw[0..4].try_into().unwrap()) as usize;
    let mut off = 4usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if raw.len() < off + 4 {
            return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                "truncated heretic IO name len".into(),
            )));
        }
        let nlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if raw.len() < off + nlen + 4 {
            return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                "truncated heretic IO name".into(),
            )));
        }
        let name = String::from_utf8(raw[off..off + nlen].to_vec()).map_err(|_| {
            EngineError::Dist(crate::dist::DistError::Protocol(
                "invalid UTF-8 in heretic IO name".into(),
            ))
        })?;
        off += nlen;
        let xlen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let xbytes = xlen.checked_mul(4).ok_or_else(|| {
            EngineError::Dist(crate::dist::DistError::Protocol(
                "heretic IO x overflow".into(),
            ))
        })?;
        if raw.len() < off + xbytes + 4 {
            return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                "truncated heretic IO x".into(),
            )));
        }
        let x: Vec<f32> = raw[off..off + xbytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        off += xbytes;
        let ylen = u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let ybytes = ylen.checked_mul(4).ok_or_else(|| {
            EngineError::Dist(crate::dist::DistError::Protocol(
                "heretic IO y overflow".into(),
            ))
        })?;
        if raw.len() < off + ybytes {
            return Err(EngineError::Dist(crate::dist::DistError::Protocol(
                "truncated heretic IO y".into(),
            )));
        }
        let y: Vec<f32> = raw[off..off + ybytes]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        off += ybytes;
        out.push((name, x, y));
    }
    if off != raw.len() {
        return Err(EngineError::Dist(crate::dist::DistError::Protocol(
            "heretic IO frame trailing bytes".into(),
        )));
    }
    Ok(out)
}
