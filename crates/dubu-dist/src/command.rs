#[allow(unused_imports)]
use super::bench::*;
#[allow(unused_imports)]
use super::types::*;
#[allow(unused_imports)]
use super::wire::*;
#[allow(unused_imports)]
use crate::*;

pub(super) const MAX_BROADCAST_BYTES: usize = 256 * 1024 * 1024;

pub(crate) const MAX_CMD_FRAME_BYTES: usize = 64 * 1024 * 1024;

pub(crate) fn decode_cmd_frame_len(len_buf: [u8; 8]) -> Result<usize> {
    let len_u64 = u64::from_le_bytes(len_buf);
    let len = usize::try_from(len_u64).map_err(|_| {
        DistError::Protocol(format!("command frame length {len_u64} overflows usize"))
    })?;
    if len > MAX_CMD_FRAME_BYTES {
        return Err(DistError::Protocol(format!(
            "command frame too large: {len}"
        )));
    }
    Ok(len)
}

#[inline]
pub(crate) fn encode_argmax_pair(val: f32, idx: u32) -> [u8; 8] {
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&val.to_le_bytes());
    buf[4..8].copy_from_slice(&idx.to_le_bytes());
    buf
}

#[inline]
pub(crate) fn reduce_argmax_pair(bytes: &[u8], best_v: &mut f32, best_i: &mut u32) {
    let pv = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let pi = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if argmax_better(pv, pi, *best_v, *best_i) {
        *best_v = pv;
        *best_i = pi;
    }
}

pub(crate) fn validate_argmax_batch(
    vals: &[f32],
    idxs: &[u32],
    out: &[(f32, u32)],
) -> Result<usize> {
    if vals.len() != idxs.len() || vals.len() != out.len() {
        return Err(DistError::InvalidArg(
            "all_reduce_argmax_batch slice length mismatch".into(),
        ));
    }
    Ok(vals.len())
}

pub(crate) fn pack_argmax_batch(
    vals: &[f32],
    idxs: &[u32],
    out: &mut [(f32, u32)],
    buf: &mut [u8],
) {
    for i in 0..vals.len() {
        buf[i * 8..i * 8 + 8].copy_from_slice(&encode_argmax_pair(vals[i], idxs[i]));
        out[i] = (vals[i], idxs[i]);
    }
}

pub(crate) fn reduce_argmax_batch(bytes: &[u8], out: &mut [(f32, u32)]) {
    for (i, slot) in out.iter_mut().enumerate() {
        reduce_argmax_pair(&bytes[i * 8..i * 8 + 8], &mut slot.0, &mut slot.1);
    }
}

/// Deterministic NaN-safe argmax comparison shared across all collective backends.
#[inline]
pub fn argmax_better(cand_v: f32, cand_i: u32, best_v: f32, best_i: u32) -> bool {
    match (cand_v.is_nan(), best_v.is_nan()) {
        (true, true) => cand_i < best_i,
        (true, false) => false,
        (false, true) => true,
        (false, false) => cand_v > best_v || (cand_v == best_v && cand_i < best_i),
    }
}

/// Control-plane message broadcast by rank 0 to lockstep worker processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorkerCommand {
    Forward {
        tokens: Vec<u32>,
        start_pos: usize,
        need_logits: bool,
        need_argmax: bool,
    },
    ProfileDecode {
        token: u32,
        start_pos: usize,
    },
    ProfilePrefill {
        tokens: Vec<u32>,
        start_pos: usize,
    },
    ResetKv,
    Shutdown,
    ForwardVerify {
        tokens: Vec<u32>,
        start_pos: usize,
        k_return: usize,
        need_logits: bool,
    },
    ForwardDraft {
        tokens: Vec<u32>,
        start_pos: usize,
        need_logits: bool,
        need_argmax: bool,
    },
    RollbackKv {
        target_len: usize,
    },
    MatchPrefix {
        hashes: Vec<u64>,
    },
    CommitPrefix {
        tokens: Vec<u32>,
    },
    CopyMtpHidden {
        tok_idx: usize,
    },
    ForwardMtp {
        prev_token: u32,
        mtp_pos: usize,
    },
    ForwardScoped {
        tokens: Vec<u32>,
        layer_indices: Option<Vec<usize>>,
        run_embed: bool,
        run_lm_head: bool,
    },
    CompactKv {
        sink_tokens: usize,
        recent_tokens: usize,
        budget_tokens: usize,
        policy: u8,
    },
    BatchInit {
        n_slots: usize,
    },
    BatchPrefillSlot {
        slot: usize,
        tokens: Vec<u32>,
        start_pos: usize,
        is_last: bool,
        need_argmax: bool,
    },
    BatchDecodeStep {
        active_slots: Vec<usize>,
        tokens: Vec<u32>,
    },
    BatchDecodePpMicro {
        micro0_slots: Vec<usize>,
        micro0_tokens: Vec<u32>,
        micro1_slots: Vec<usize>,
        micro1_tokens: Vec<u32>,
    },
    BatchFree,
    BatchPrefillPpPipeline {
        prompts: Vec<Vec<u32>>,
        need_argmax: bool,
    },
    BatchDecodePpStream {
        micro0_slots: Vec<usize>,
        micro0_tokens: Vec<u32>,
        micro1_slots: Vec<usize>,
        micro1_tokens: Vec<u32>,
        max_steps: usize,
    },
}

#[inline]
pub(super) fn encode_usize_as_u32_vec(out: &mut Vec<u8>, vals: &[usize]) {
    out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&(v as u32).to_le_bytes());
    }
}

#[inline]
pub(super) fn encode_u32_vec(out: &mut Vec<u8>, vals: &[u32]) {
    out.extend_from_slice(&(vals.len() as u32).to_le_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub(super) fn decode_u32_slice(bytes: &[u8], off: &mut usize, what: &str) -> Result<Vec<u32>> {
    if bytes.len() < *off + 4 {
        return Err(DistError::Protocol(format!("truncated {what} count")));
    }
    let cnt = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    let byte_len = cnt
        .checked_mul(4)
        .ok_or_else(|| DistError::Protocol(format!("{what} length overflow")))?;
    let end = off
        .checked_add(byte_len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    if bytes.len() < end {
        return Err(DistError::Protocol(format!("{what} slice truncated")));
    }
    let mut out = Vec::with_capacity(cnt);
    for c in bytes[*off..end].as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*c));
    }
    *off = end;
    Ok(out)
}

pub(super) fn decode_usize_slice(bytes: &[u8], off: &mut usize, what: &str) -> Result<Vec<usize>> {
    let raw = decode_u32_slice(bytes, off, what)?;
    Ok(raw.into_iter().map(|v| v as usize).collect())
}

impl WorkerCommand {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        match self {
            Self::Forward {
                tokens,
                start_pos,
                need_logits,
                need_argmax,
            } => {
                out.push(1);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ProfileDecode { token, start_pos } => {
                out.push(2);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&token.to_le_bytes());
            }
            Self::ProfilePrefill { tokens, start_pos } => {
                out.push(3);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ResetKv => out.push(4),
            Self::Shutdown => out.push(5),
            Self::ForwardVerify {
                tokens,
                start_pos,
                k_return,
                need_logits,
            } => {
                out.push(6);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.extend_from_slice(&(*k_return as u32).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::ForwardDraft {
                tokens,
                start_pos,
                need_logits,
                need_argmax,
            } => {
                out.push(7);
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*need_logits));
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::RollbackKv { target_len } => {
                out.push(8);
                out.extend_from_slice(&(*target_len as u64).to_le_bytes());
            }
            Self::MatchPrefix { hashes } => {
                out.push(9);
                out.extend_from_slice(&(hashes.len() as u32).to_le_bytes());
                for &h in hashes {
                    out.extend_from_slice(&h.to_le_bytes());
                }
            }
            Self::CommitPrefix { tokens } => {
                out.push(10);
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
            }
            Self::CopyMtpHidden { tok_idx } => {
                out.push(11);
                out.extend_from_slice(&(*tok_idx as u64).to_le_bytes());
            }
            Self::ForwardMtp {
                prev_token,
                mtp_pos,
            } => {
                out.push(12);
                out.extend_from_slice(&prev_token.to_le_bytes());
                out.extend_from_slice(&(*mtp_pos as u64).to_le_bytes());
            }
            Self::ForwardScoped {
                tokens,
                layer_indices,
                run_embed,
                run_lm_head,
            } => {
                out.push(13);
                out.push(u8::from(*run_embed));
                out.push(u8::from(*run_lm_head));
                out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for &t in tokens {
                    out.extend_from_slice(&t.to_le_bytes());
                }
                match layer_indices {
                    None => out.extend_from_slice(&u32::MAX.to_le_bytes()),
                    Some(layers) => {
                        out.extend_from_slice(&(layers.len() as u32).to_le_bytes());
                        for &l in layers {
                            out.extend_from_slice(&(l as u32).to_le_bytes());
                        }
                    }
                }
            }
            Self::CompactKv {
                sink_tokens,
                recent_tokens,
                budget_tokens,
                policy,
            } => {
                out.push(14);
                out.push(*policy);
                out.extend_from_slice(&(*sink_tokens as u64).to_le_bytes());
                out.extend_from_slice(&(*recent_tokens as u64).to_le_bytes());
                out.extend_from_slice(&(*budget_tokens as u64).to_le_bytes());
            }
            Self::BatchInit { n_slots } => {
                out.push(15);
                out.extend_from_slice(&(*n_slots as u32).to_le_bytes());
            }
            Self::BatchPrefillSlot {
                slot,
                tokens,
                start_pos,
                is_last,
                need_argmax,
            } => {
                out.push(16);
                out.extend_from_slice(&(*slot as u32).to_le_bytes());
                out.extend_from_slice(&(*start_pos as u64).to_le_bytes());
                out.push(u8::from(*is_last));
                out.push(u8::from(*need_argmax));
                encode_u32_vec(&mut out, tokens);
            }
            Self::BatchDecodeStep {
                active_slots,
                tokens,
            } => {
                out.push(17);
                encode_usize_as_u32_vec(&mut out, active_slots);
                encode_u32_vec(&mut out, tokens);
            }
            Self::BatchDecodePpMicro {
                micro0_slots,
                micro0_tokens,
                micro1_slots,
                micro1_tokens,
            } => {
                out.push(18);
                encode_usize_as_u32_vec(&mut out, micro0_slots);
                encode_u32_vec(&mut out, micro0_tokens);
                encode_usize_as_u32_vec(&mut out, micro1_slots);
                encode_u32_vec(&mut out, micro1_tokens);
            }
            Self::BatchFree => out.push(19),
            Self::BatchPrefillPpPipeline {
                prompts,
                need_argmax,
            } => {
                out.push(20);
                out.push(u8::from(*need_argmax));
                out.extend_from_slice(&(prompts.len() as u32).to_le_bytes());
                for p in prompts {
                    encode_u32_vec(&mut out, p);
                }
            }
            Self::BatchDecodePpStream {
                micro0_slots,
                micro0_tokens,
                micro1_slots,
                micro1_tokens,
                max_steps,
            } => {
                out.push(21);
                out.extend_from_slice(&(*max_steps as u32).to_le_bytes());
                encode_usize_as_u32_vec(&mut out, micro0_slots);
                encode_u32_vec(&mut out, micro0_tokens);
                encode_usize_as_u32_vec(&mut out, micro1_slots);
                encode_u32_vec(&mut out, micro1_tokens);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let Some(&tag) = bytes.first() else {
            return Err(DistError::Protocol("empty worker command".into()));
        };
        match tag {
            1 | 7 => {
                if bytes.len() < 15 {
                    return Err(DistError::Protocol("truncated Forward command".into()));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let need_logits = bytes[9] != 0;
                let need_argmax = bytes[10] != 0;
                let n_tok = u32::from_le_bytes(bytes[11..15].try_into().unwrap()) as usize;
                if bytes.len() != 15 + n_tok * 4 {
                    return Err(DistError::Protocol("Forward token length mismatch".into()));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[15..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                if tag == 1 {
                    Ok(Self::Forward {
                        tokens,
                        start_pos,
                        need_logits,
                        need_argmax,
                    })
                } else {
                    Ok(Self::ForwardDraft {
                        tokens,
                        start_pos,
                        need_logits,
                        need_argmax,
                    })
                }
            }
            2 => {
                if bytes.len() != 13 {
                    return Err(DistError::Protocol("invalid ProfileDecode command".into()));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let token = u32::from_le_bytes(bytes[9..13].try_into().unwrap());
                Ok(Self::ProfileDecode { token, start_pos })
            }
            3 => {
                if bytes.len() < 13 {
                    return Err(DistError::Protocol(
                        "truncated ProfilePrefill command".into(),
                    ));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let n_tok = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 13usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("ProfilePrefill length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "ProfilePrefill token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[13..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::ProfilePrefill { tokens, start_pos })
            }
            4 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid ResetKv command".into()));
                }
                Ok(Self::ResetKv)
            }
            5 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid Shutdown command".into()));
                }
                Ok(Self::Shutdown)
            }
            6 => {
                if bytes.len() < 18 {
                    return Err(DistError::Protocol(
                        "truncated ForwardVerify command".into(),
                    ));
                }
                let start_pos = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                let k_return = u32::from_le_bytes(bytes[9..13].try_into().unwrap()) as usize;
                let need_logits = bytes[13] != 0;
                let n_tok = u32::from_le_bytes(bytes[14..18].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 18usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("ForwardVerify length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "ForwardVerify token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[18..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::ForwardVerify {
                    tokens,
                    start_pos,
                    k_return,
                    need_logits,
                })
            }
            8 => {
                if bytes.len() != 9 {
                    return Err(DistError::Protocol("invalid RollbackKv command".into()));
                }
                let target_len = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                Ok(Self::RollbackKv { target_len })
            }
            9 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol("truncated MatchPrefix command".into()));
                }
                let n_hashes = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let expected = n_hashes
                    .checked_mul(8)
                    .and_then(|v| 5usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("MatchPrefix length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "MatchPrefix hash length mismatch".into(),
                    ));
                }
                let mut hashes = Vec::with_capacity(n_hashes);
                for c in bytes[5..].as_chunks::<8>().0 {
                    hashes.push(u64::from_le_bytes(*c));
                }
                Ok(Self::MatchPrefix { hashes })
            }
            10 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol("truncated CommitPrefix command".into()));
                }
                let n_tok = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let expected = n_tok
                    .checked_mul(4)
                    .and_then(|v| 5usize.checked_add(v))
                    .ok_or_else(|| DistError::Protocol("CommitPrefix length overflow".into()))?;
                if bytes.len() != expected {
                    return Err(DistError::Protocol(
                        "CommitPrefix token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[5..].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                Ok(Self::CommitPrefix { tokens })
            }
            11 => {
                if bytes.len() != 9 {
                    return Err(DistError::Protocol("invalid CopyMtpHidden command".into()));
                }
                let tok_idx = u64::from_le_bytes(bytes[1..9].try_into().unwrap()) as usize;
                Ok(Self::CopyMtpHidden { tok_idx })
            }
            12 => {
                if bytes.len() != 13 {
                    return Err(DistError::Protocol("invalid ForwardMtp command".into()));
                }
                let prev_token = u32::from_le_bytes(bytes[1..5].try_into().unwrap());
                let mtp_pos = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
                Ok(Self::ForwardMtp {
                    prev_token,
                    mtp_pos,
                })
            }
            13 => {
                if bytes.len() < 11 {
                    return Err(DistError::Protocol(
                        "truncated ForwardScoped command".into(),
                    ));
                }
                let run_embed = bytes[1] != 0;
                let run_lm_head = bytes[2] != 0;
                let n_tok = u32::from_le_bytes(bytes[3..7].try_into().unwrap()) as usize;
                let layer_hdr_off = 7 + n_tok * 4;
                if bytes.len() < layer_hdr_off + 4 {
                    return Err(DistError::Protocol(
                        "ForwardScoped token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[7..layer_hdr_off].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                let layer_cnt =
                    u32::from_le_bytes(bytes[layer_hdr_off..layer_hdr_off + 4].try_into().unwrap());
                let rest = &bytes[layer_hdr_off + 4..];
                let layer_indices = if layer_cnt == u32::MAX {
                    if !rest.is_empty() {
                        return Err(DistError::Protocol(
                            "ForwardScoped trailing bytes mismatch".into(),
                        ));
                    }
                    None
                } else {
                    let cnt = layer_cnt as usize;
                    if rest.len() != cnt * 4 {
                        return Err(DistError::Protocol(
                            "ForwardScoped layer list mismatch".into(),
                        ));
                    }
                    let mut layers = Vec::with_capacity(cnt);
                    for c in rest.as_chunks::<4>().0 {
                        layers.push(u32::from_le_bytes(*c) as usize);
                    }
                    Some(layers)
                };
                Ok(Self::ForwardScoped {
                    tokens,
                    layer_indices,
                    run_embed,
                    run_lm_head,
                })
            }
            14 => {
                if bytes.len() != 26 {
                    return Err(DistError::Protocol("invalid CompactKv command".into()));
                }
                let policy = bytes[1];
                let sink_tokens = u64::from_le_bytes(bytes[2..10].try_into().unwrap()) as usize;
                let recent_tokens = u64::from_le_bytes(bytes[10..18].try_into().unwrap()) as usize;
                let budget_tokens = u64::from_le_bytes(bytes[18..26].try_into().unwrap()) as usize;
                Ok(Self::CompactKv {
                    sink_tokens,
                    recent_tokens,
                    budget_tokens,
                    policy,
                })
            }
            15 => {
                if bytes.len() != 5 {
                    return Err(DistError::Protocol("invalid BatchInit command".into()));
                }
                let n_slots = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                Ok(Self::BatchInit { n_slots })
            }
            16 => {
                if bytes.len() < 19 {
                    return Err(DistError::Protocol(
                        "truncated BatchPrefillSlot command".into(),
                    ));
                }
                let slot = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let start_pos = u64::from_le_bytes(bytes[5..13].try_into().unwrap()) as usize;
                let is_last = bytes[13] != 0;
                let need_argmax = bytes[14] != 0;
                let mut off = 15usize;
                let tokens = decode_u32_slice(bytes, &mut off, "BatchPrefillSlot tokens")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchPrefillSlot trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchPrefillSlot {
                    slot,
                    tokens,
                    start_pos,
                    is_last,
                    need_argmax,
                })
            }
            17 => {
                let mut off = 1usize;
                let active_slots = decode_usize_slice(bytes, &mut off, "BatchDecodeStep slots")?;
                let tokens = decode_u32_slice(bytes, &mut off, "BatchDecodeStep tokens")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol("BatchDecodeStep trailing bytes".into()));
                }
                Ok(Self::BatchDecodeStep {
                    active_slots,
                    tokens,
                })
            }
            18 => {
                let mut off = 1usize;
                let micro0_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpMicro m0_slots")?;
                let micro0_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpMicro m0_toks")?;
                let micro1_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpMicro m1_slots")?;
                let micro1_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpMicro m1_toks")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchDecodePpMicro trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchDecodePpMicro {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                })
            }
            19 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol("invalid BatchFree command".into()));
                }
                Ok(Self::BatchFree)
            }
            20 => {
                if bytes.len() < 6 {
                    return Err(DistError::Protocol(
                        "truncated BatchPrefillPpPipeline command".into(),
                    ));
                }
                let need_argmax = bytes[1] != 0;
                let n_prompts = u32::from_le_bytes(bytes[2..6].try_into().unwrap()) as usize;
                let mut off = 6usize;
                let mut prompts = Vec::with_capacity(n_prompts.min(1024));
                for _ in 0..n_prompts {
                    prompts.push(decode_u32_slice(
                        bytes,
                        &mut off,
                        "BatchPrefillPpPipeline prompt",
                    )?);
                }
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchPrefillPpPipeline trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchPrefillPpPipeline {
                    prompts,
                    need_argmax,
                })
            }
            21 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol(
                        "truncated BatchDecodePpStream command".into(),
                    ));
                }
                let max_steps = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
                let mut off = 5usize;
                let micro0_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpStream m0_slots")?;
                let micro0_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpStream m0_toks")?;
                let micro1_slots =
                    decode_usize_slice(bytes, &mut off, "BatchDecodePpStream m1_slots")?;
                let micro1_tokens =
                    decode_u32_slice(bytes, &mut off, "BatchDecodePpStream m1_toks")?;
                if micro0_slots.len() != micro0_tokens.len()
                    || micro1_slots.len() != micro1_tokens.len()
                {
                    return Err(DistError::Protocol(
                        "BatchDecodePpStream slot/token length mismatch".into(),
                    ));
                }
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "BatchDecodePpStream trailing bytes".into(),
                    ));
                }
                Ok(Self::BatchDecodePpStream {
                    micro0_slots,
                    micro0_tokens,
                    micro1_slots,
                    micro1_tokens,
                    max_steps,
                })
            }
            other => Err(DistError::Protocol(format!(
                "unknown worker command tag {other}"
            ))),
        }
    }
}
