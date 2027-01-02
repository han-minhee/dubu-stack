use super::types::*;

#[inline]
fn read_slice<'a>(buf: &'a [u8], off: usize, len: usize, what: &str) -> Result<&'a [u8]> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    buf.get(off..end)
        .ok_or_else(|| DistError::Protocol(format!("truncated {what}")))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize, what: &str) -> Result<u32> {
    let bytes = read_slice(buf, off, 4, what)?;
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| DistError::Protocol(format!("truncated {what}")))?;
    Ok(u32::from_le_bytes(arr))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize, what: &str) -> Result<u64> {
    let bytes = read_slice(buf, off, 8, what)?;
    let arr: [u8; 8] = bytes
        .try_into()
        .map_err(|_| DistError::Protocol(format!("truncated {what}")))?;
    Ok(u64::from_le_bytes(arr))
}

#[inline]
fn read_f32_le(buf: &[u8], off: usize, what: &str) -> Result<f32> {
    Ok(f32::from_bits(read_u32_le(buf, off, what)?))
}

pub(super) const MAX_BROADCAST_BYTES: usize = 256 * 1024 * 1024;

pub const MAX_CMD_FRAME_BYTES: usize = 64 * 1024 * 1024;

pub fn decode_cmd_frame_len(len_buf: [u8; 8]) -> Result<usize> {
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
pub fn encode_argmax_pair(val: f32, idx: u32) -> [u8; 8] {
    let mut buf = [0u8; 8];
    buf[0..4].copy_from_slice(&val.to_le_bytes());
    buf[4..8].copy_from_slice(&idx.to_le_bytes());
    buf
}

#[inline]
pub fn reduce_argmax_pair(bytes: &[u8], best_v: &mut f32, best_i: &mut u32) {
    let (Ok(pv), Ok(pi)) = (
        read_f32_le(bytes, 0, "argmax value"),
        read_u32_le(bytes, 4, "argmax index"),
    ) else {
        return;
    };
    if argmax_better(pv, pi, *best_v, *best_i) {
        *best_v = pv;
        *best_i = pi;
    }
}

pub fn validate_argmax_batch(vals: &[f32], idxs: &[u32], out: &[(f32, u32)]) -> Result<usize> {
    if vals.len() != idxs.len() || vals.len() != out.len() {
        return Err(DistError::InvalidArg(
            "all_reduce_argmax_batch slice length mismatch".into(),
        ));
    }
    Ok(vals.len())
}

pub fn pack_argmax_batch(vals: &[f32], idxs: &[u32], out: &mut [(f32, u32)], buf: &mut [u8]) {
    for i in 0..vals.len() {
        buf[i * 8..i * 8 + 8].copy_from_slice(&encode_argmax_pair(vals[i], idxs[i]));
        out[i] = (vals[i], idxs[i]);
    }
}

pub fn reduce_argmax_batch(bytes: &[u8], out: &mut [(f32, u32)]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let Some(off) = i.checked_mul(8) else {
            break;
        };
        let Ok(pair) = read_slice(bytes, off, 8, "argmax batch pair") else {
            break;
        };
        reduce_argmax_pair(pair, &mut slot.0, &mut slot.1);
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
    CaptureHereticIo {
        tokens: Vec<u32>,
        capture_residuals: bool,
        capture_module_io: bool,
    },
    DequantizeHereticTarget {
        tensor_name: String,
    },
    ClearInMemoryLora,
    HereticLoraBegin {
        dtype: u8,
        exec_mode: u8,
        user_scale_bits: u32,
        n_pairs: usize,
    },
    HereticLoraPair {
        target: String,
        r: usize,
        in_dim: usize,
        out_dim: usize,
        alpha_bits: u32,
        use_rslora: bool,
        a_bytes: Vec<u8>,
        b_bytes: Vec<u8>,
    },
    HereticLoraCommit,
}

#[inline]
pub(super) fn encode_bytes_vec(out: &mut Vec<u8>, data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
}

fn checked_frame_end(base: usize, count: usize, elem_bytes: usize, what: &str) -> Result<usize> {
    count
        .checked_mul(elem_bytes)
        .and_then(|n| base.checked_add(n))
        .ok_or_else(|| DistError::Protocol(format!("{what} length overflow")))
}

pub(super) fn decode_bytes_vec(bytes: &[u8], off: &mut usize, what: &str) -> Result<Vec<u8>> {
    let start = *off;
    let header_end = start
        .checked_add(4)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    if bytes.len() < header_end {
        return Err(DistError::Protocol(format!("truncated {what} length")));
    }
    let len = read_u32_le(bytes, start, &format!("{what} length"))? as usize;
    *off = header_end;
    let out = read_slice(bytes, header_end, len, &format!("{what} bytes"))?.to_vec();
    *off = header_end
        .checked_add(len)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    Ok(out)
}

#[inline]
pub(super) fn encode_string(out: &mut Vec<u8>, s: &str) {
    encode_bytes_vec(out, s.as_bytes());
}

pub(super) fn decode_string(bytes: &[u8], off: &mut usize, what: &str) -> Result<String> {
    let raw = decode_bytes_vec(bytes, off, what)?;
    String::from_utf8(raw).map_err(|_| DistError::Protocol(format!("invalid UTF-8 in {what}")))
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
    let start = *off;
    let header_end = start
        .checked_add(4)
        .ok_or_else(|| DistError::Protocol(format!("{what} offset overflow")))?;
    if bytes.len() < header_end {
        return Err(DistError::Protocol(format!("truncated {what} count")));
    }
    let cnt = read_u32_le(bytes, start, &format!("{what} count"))? as usize;
    *off = header_end;
    let end = checked_frame_end(header_end, cnt, 4, what)?;
    let raw = read_slice(
        bytes,
        header_end,
        end - header_end,
        &format!("{what} slice"),
    )?;
    let mut out = Vec::with_capacity(cnt);
    for c in raw.as_chunks::<4>().0 {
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
            Self::CaptureHereticIo {
                tokens,
                capture_residuals,
                capture_module_io,
            } => {
                out.push(22);
                out.push(u8::from(*capture_residuals));
                out.push(u8::from(*capture_module_io));
                encode_u32_vec(&mut out, tokens);
            }
            Self::DequantizeHereticTarget { tensor_name } => {
                out.push(23);
                encode_string(&mut out, tensor_name);
            }
            Self::ClearInMemoryLora => out.push(24),
            Self::HereticLoraBegin {
                dtype,
                exec_mode,
                user_scale_bits,
                n_pairs,
            } => {
                out.push(25);
                out.push(*dtype);
                out.push(*exec_mode);
                out.extend_from_slice(&user_scale_bits.to_le_bytes());
                out.extend_from_slice(&(*n_pairs as u32).to_le_bytes());
            }
            Self::HereticLoraPair {
                target,
                r,
                in_dim,
                out_dim,
                alpha_bits,
                use_rslora,
                a_bytes,
                b_bytes,
            } => {
                out.push(26);
                encode_string(&mut out, target);
                out.extend_from_slice(&(*r as u32).to_le_bytes());
                out.extend_from_slice(&(*in_dim as u32).to_le_bytes());
                out.extend_from_slice(&(*out_dim as u32).to_le_bytes());
                out.extend_from_slice(&alpha_bits.to_le_bytes());
                out.push(u8::from(*use_rslora));
                encode_bytes_vec(&mut out, a_bytes);
                encode_bytes_vec(&mut out, b_bytes);
            }
            Self::HereticLoraCommit => out.push(27),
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
                let start_pos = read_u64_le(bytes, 1, "Forward start_pos")? as usize;
                let need_logits = bytes[9] != 0;
                let need_argmax = bytes[10] != 0;
                let n_tok = read_u32_le(bytes, 11, "Forward n_tok")? as usize;
                if bytes.len() != checked_frame_end(15, n_tok, 4, "Forward token")? {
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
                let start_pos = read_u64_le(bytes, 1, "ProfileDecode start_pos")? as usize;
                let token = read_u32_le(bytes, 9, "ProfileDecode token")?;
                Ok(Self::ProfileDecode { token, start_pos })
            }
            3 => {
                if bytes.len() < 13 {
                    return Err(DistError::Protocol(
                        "truncated ProfilePrefill command".into(),
                    ));
                }
                let start_pos = read_u64_le(bytes, 1, "ProfilePrefill start_pos")? as usize;
                let n_tok = read_u32_le(bytes, 9, "ProfilePrefill n_tok")? as usize;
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
                let start_pos = read_u64_le(bytes, 1, "ForwardVerify start_pos")? as usize;
                let k_return = read_u32_le(bytes, 9, "ForwardVerify k_return")? as usize;
                let need_logits = bytes[13] != 0;
                let n_tok = read_u32_le(bytes, 14, "ForwardVerify n_tok")? as usize;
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
                let target_len = read_u64_le(bytes, 1, "RollbackKv target_len")? as usize;
                Ok(Self::RollbackKv { target_len })
            }
            9 => {
                if bytes.len() < 5 {
                    return Err(DistError::Protocol("truncated MatchPrefix command".into()));
                }
                let n_hashes = read_u32_le(bytes, 1, "MatchPrefix n_hashes")? as usize;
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
                let n_tok = read_u32_le(bytes, 1, "CommitPrefix n_tok")? as usize;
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
                let tok_idx = read_u64_le(bytes, 1, "CopyMtpHidden tok_idx")? as usize;
                Ok(Self::CopyMtpHidden { tok_idx })
            }
            12 => {
                if bytes.len() != 13 {
                    return Err(DistError::Protocol("invalid ForwardMtp command".into()));
                }
                let prev_token = read_u32_le(bytes, 1, "ForwardMtp prev_token")?;
                let mtp_pos = read_u64_le(bytes, 5, "ForwardMtp mtp_pos")? as usize;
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
                let n_tok = read_u32_le(bytes, 3, "ForwardScoped n_tok")? as usize;
                let layer_hdr_off = checked_frame_end(7, n_tok, 4, "ForwardScoped token")?;
                let layer_list_off = layer_hdr_off
                    .checked_add(4)
                    .ok_or_else(|| DistError::Protocol("ForwardScoped offset overflow".into()))?;
                if bytes.len() < layer_list_off {
                    return Err(DistError::Protocol(
                        "ForwardScoped token length mismatch".into(),
                    ));
                }
                let mut tokens = Vec::with_capacity(n_tok);
                for c in bytes[7..layer_hdr_off].as_chunks::<4>().0 {
                    tokens.push(u32::from_le_bytes(*c));
                }
                let layer_cnt = read_u32_le(bytes, layer_hdr_off, "ForwardScoped layer count")?;
                let rest = &bytes[layer_list_off..];
                let layer_indices = if layer_cnt == u32::MAX {
                    if !rest.is_empty() {
                        return Err(DistError::Protocol(
                            "ForwardScoped trailing bytes mismatch".into(),
                        ));
                    }
                    None
                } else {
                    let cnt = layer_cnt as usize;
                    if rest.len() != checked_frame_end(0, cnt, 4, "ForwardScoped layer")? {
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
                let sink_tokens = read_u64_le(bytes, 2, "CompactKv sink_tokens")? as usize;
                let recent_tokens = read_u64_le(bytes, 10, "CompactKv recent_tokens")? as usize;
                let budget_tokens = read_u64_le(bytes, 18, "CompactKv budget_tokens")? as usize;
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
                let n_slots = read_u32_le(bytes, 1, "BatchInit n_slots")? as usize;
                Ok(Self::BatchInit { n_slots })
            }
            16 => {
                if bytes.len() < 19 {
                    return Err(DistError::Protocol(
                        "truncated BatchPrefillSlot command".into(),
                    ));
                }
                let slot = read_u32_le(bytes, 1, "BatchPrefillSlot slot")? as usize;
                let start_pos = read_u64_le(bytes, 5, "BatchPrefillSlot start_pos")? as usize;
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
                let n_prompts = read_u32_le(bytes, 2, "BatchPrefillPpPipeline n_prompts")? as usize;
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
                let max_steps = read_u32_le(bytes, 1, "BatchDecodePpStream max_steps")? as usize;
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
            22 => {
                if bytes.len() < 7 {
                    return Err(DistError::Protocol(
                        "truncated CaptureHereticIo command".into(),
                    ));
                }
                let capture_residuals = bytes[1] != 0;
                let capture_module_io = bytes[2] != 0;
                let mut off = 3usize;
                let tokens = decode_u32_slice(bytes, &mut off, "CaptureHereticIo tokens")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "CaptureHereticIo trailing bytes".into(),
                    ));
                }
                Ok(Self::CaptureHereticIo {
                    tokens,
                    capture_residuals,
                    capture_module_io,
                })
            }
            23 => {
                let mut off = 1usize;
                let tensor_name =
                    decode_string(bytes, &mut off, "DequantizeHereticTarget tensor_name")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol(
                        "DequantizeHereticTarget trailing bytes".into(),
                    ));
                }
                Ok(Self::DequantizeHereticTarget { tensor_name })
            }
            24 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol(
                        "invalid ClearInMemoryLora command".into(),
                    ));
                }
                Ok(Self::ClearInMemoryLora)
            }
            25 => {
                if bytes.len() != 11 {
                    return Err(DistError::Protocol(
                        "invalid HereticLoraBegin command".into(),
                    ));
                }
                let dtype = bytes[1];
                let exec_mode = bytes[2];
                let user_scale_bits = read_u32_le(bytes, 3, "HereticLoraBegin user_scale_bits")?;
                let n_pairs = read_u32_le(bytes, 7, "HereticLoraBegin n_pairs")? as usize;
                Ok(Self::HereticLoraBegin {
                    dtype,
                    exec_mode,
                    user_scale_bits,
                    n_pairs,
                })
            }
            26 => {
                let mut off = 1usize;
                let target = decode_string(bytes, &mut off, "HereticLoraPair target")?;
                let header_end = off
                    .checked_add(17)
                    .ok_or_else(|| DistError::Protocol("HereticLoraPair offset overflow".into()))?;
                if bytes.len() < header_end {
                    return Err(DistError::Protocol(
                        "truncated HereticLoraPair header".into(),
                    ));
                }
                let r = read_u32_le(bytes, off, "HereticLoraPair r")? as usize;
                let in_dim = read_u32_le(bytes, off + 4, "HereticLoraPair in_dim")? as usize;
                let out_dim = read_u32_le(bytes, off + 8, "HereticLoraPair out_dim")? as usize;
                let alpha_bits = read_u32_le(bytes, off + 12, "HereticLoraPair alpha_bits")?;
                let use_rslora = bytes[off + 16] != 0;
                off += 17;
                let a_bytes = decode_bytes_vec(bytes, &mut off, "HereticLoraPair a_bytes")?;
                let b_bytes = decode_bytes_vec(bytes, &mut off, "HereticLoraPair b_bytes")?;
                if off != bytes.len() {
                    return Err(DistError::Protocol("HereticLoraPair trailing bytes".into()));
                }
                Ok(Self::HereticLoraPair {
                    target,
                    r,
                    in_dim,
                    out_dim,
                    alpha_bits,
                    use_rslora,
                    a_bytes,
                    b_bytes,
                })
            }
            27 => {
                if bytes.len() != 1 {
                    return Err(DistError::Protocol(
                        "invalid HereticLoraCommit command".into(),
                    ));
                }
                Ok(Self::HereticLoraCommit)
            }
            other => Err(DistError::Protocol(format!(
                "unknown worker command tag {other}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heretic_worker_command_roundtrip() {
        let cmds = vec![
            WorkerCommand::CaptureHereticIo {
                tokens: vec![1, 2, 3, 4],
                capture_residuals: true,
                capture_module_io: true,
            },
            WorkerCommand::DequantizeHereticTarget {
                tensor_name: "blk.0.attn_output.weight".into(),
            },
            WorkerCommand::ClearInMemoryLora,
            WorkerCommand::HereticLoraBegin {
                dtype: 1,
                exec_mode: 3,
                user_scale_bits: 1.0f32.to_bits(),
                n_pairs: 12,
            },
            WorkerCommand::HereticLoraPair {
                target: "blk.2.ffn_down_shexp.weight".into(),
                r: 8,
                in_dim: 64,
                out_dim: 32,
                alpha_bits: 8.0f32.to_bits(),
                use_rslora: true,
                a_bytes: vec![1, 2, 3, 4, 5, 6],
                b_bytes: vec![9, 8, 7, 6],
            },
            WorkerCommand::HereticLoraCommit,
        ];
        for cmd in cmds {
            let encoded = cmd.encode();
            let decoded = WorkerCommand::decode(&encoded).unwrap();
            assert_eq!(decoded, cmd);
        }
    }

    #[test]
    fn decode_checked_offsets_reject_overflow_and_legacy_paths() {
        let mut off = usize::MAX;
        assert!(decode_bytes_vec(&[0u8; 8], &mut off, "test").is_err());
        let mut off = usize::MAX;
        assert!(decode_u32_slice(&[0u8; 8], &mut off, "test").is_err());

        // Huge token count in ForwardScoped must fail with a protocol error, not panic.
        let mut bad = vec![0u8; 11];
        bad[0] = 13;
        bad[3..7].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            WorkerCommand::decode(&bad),
            Err(DistError::Protocol(_))
        ));
    }

    #[test]
    fn decode_rejects_truncated_wire_buffers_and_short_argmax_slices() {
        assert!(matches!(
            WorkerCommand::decode(&[]),
            Err(DistError::Protocol(_))
        ));
        for (tag, min_len) in [
            (1u8, 15usize),
            (2, 13),
            (3, 13),
            (6, 18),
            (7, 15),
            (8, 9),
            (9, 5),
            (10, 5),
            (11, 9),
            (12, 13),
            (13, 11),
            (14, 26),
            (15, 5),
            (16, 19),
            (20, 6),
            (21, 5),
            (22, 7),
            (25, 11),
        ] {
            let mut buf = vec![0u8; min_len - 1];
            buf[0] = tag;
            assert!(
                matches!(WorkerCommand::decode(&buf), Err(DistError::Protocol(_))),
                "tag {tag} with len {} should fail cleanly",
                buf.len()
            );
        }

        // Truncated HereticLoraPair header after valid target string.
        let mut lora_bad = vec![26u8];
        encode_string(&mut lora_bad, "w");
        lora_bad.extend_from_slice(&[0u8; 8]);
        assert!(matches!(
            WorkerCommand::decode(&lora_bad),
            Err(DistError::Protocol(_))
        ));

        // Short argmax buffers must be ignored cleanly without panicking.
        let mut best_v = 1.5f32;
        let mut best_i = 7u32;
        reduce_argmax_pair(&[0u8; 3], &mut best_v, &mut best_i);
        assert_eq!((best_v, best_i), (1.5, 7));

        let mut out = [(1.0f32, 0u32), (2.0f32, 1u32)];
        let encoded = encode_argmax_pair(5.0, 9);
        reduce_argmax_batch(&encoded, &mut out);
        assert_eq!(out, [(5.0, 9), (2.0, 1)]);
    }
}
